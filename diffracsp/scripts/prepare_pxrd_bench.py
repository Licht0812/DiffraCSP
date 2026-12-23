"""Prepare PXRD-Bench structures and powder diffraction profiles.

Primitive tolerance and pseudo-Voigt profiles follow
https://github.com/dongyeop3813/PXRD-Bench/blob/main/src/pxrd_bench_setup/serialization.py
"""
from __future__ import annotations

import argparse
import bz2
import csv
import gzip
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Lattice, Structure

from ..src.geometry import encode_lattice
from ..src.diffraction import broaden

from ..utils import PROJECT_ROOT

WORK = PROJECT_ROOT / "output/pxrd_bench_prepare"


def index_registry(root):
    database = sqlite3.connect(root / "pxrd_bench/structures.sqlite", timeout=600)
    database.execute("PRAGMA journal_mode=WAL")
    database.execute("CREATE TABLE IF NOT EXISTS selected (split TEXT, row_index INTEGER, "
                     "material_id TEXT, source TEXT, source_id TEXT, resource TEXT, "
                     "num_sites INTEGER, payload TEXT, PRIMARY KEY(source, source_id)) WITHOUT ROWID")
    database.execute("CREATE INDEX IF NOT EXISTS split_rows ON selected(split, row_index)")
    database.execute("CREATE INDEX IF NOT EXISTS source_resources ON selected(source, resource)")
    registry = root / "pxrd_bench/registry"
    manifest = json.loads((registry / "manifest.json").read_text())
    for split, spec in manifest["splits"].items():
        position = 0
        for item in spec["files"]:
            with gzip.open(registry / item["file"], "rt", newline="") as stream:
                reader = csv.DictReader(stream)
                while rows := list(itertools.islice(reader, 50000)):
                    database.executemany("INSERT OR IGNORE INTO selected VALUES (?,?,?,?,?,?,?,NULL)",
                        ((split, position + index, row["material_id"], row["source"],
                          row["source_id"], row["source_resource"], int(row["num_sites"]))
                         for index, row in enumerate(rows)))
                    position += len(rows)
                    database.commit()
        print(f"registry split={split} records={position}", flush=True)
    return database, manifest


def thin_structure(structure):
    return {"lattice": structure["lattice"]["matrix"],
            "species": [site["species"][0]["element"] for site in structure["sites"]],
            "frac": [site["abc"] for site in structure["sites"]]}


def read_source(task):
    source, path, selected = task
    if source == "alexandria":
        with bz2.open(path, "rt") as stream:
            records = json.load(stream)["entries"]
        return [(json.dumps(thin_structure(record["structure"]), separators=(",", ":")),
                 source, record["data"]["mat_id"])
                for record in records if record["data"]["mat_id"] in selected]
    records = json.loads(path.read_text()).values()
    return [(json.dumps({"geometry": record["geometry"],
                         "species": [symbol for symbol, count in zip(record["species"], record["composition"])
                                     for _ in range(int(round(count)))],
                         "frac": record["positions_fractional"]}, separators=(",", ":")),
             source, record["auid"]) for record in records if record["auid"] in selected]


def import_sources(root, database, sources, workers):
    directory = root / "pxrd_bench/sources"
    if "materials_project" in sources:
        needed = {row[0] for row in database.execute(
            "SELECT source_id FROM selected WHERE source='materials_project' AND payload IS NULL")}
        for path in sorted((directory / "materials_project").glob("batch_*.json")):
            records = json.loads(path.read_text())["data"]
            database.executemany("UPDATE selected SET payload=? WHERE source=? AND source_id=?",
                ((json.dumps(thin_structure(record["structure"]), separators=(",", ":")),
                  "materials_project", record["material_id"])
                 for record in records if record["material_id"] in needed))
        database.commit()
        print("source=materials_project indexed", flush=True)
    tasks = []
    if "alexandria" in sources:
        for path in sorted((directory / "alexandria").glob("*.json.bz2")):
            selected = {row[0] for row in database.execute(
                "SELECT source_id FROM selected WHERE source='alexandria' AND resource=? AND payload IS NULL",
                (path.name,))}
            if selected:
                tasks.append(("alexandria", path, selected))
    if "aflow" in sources:
        for path in sorted((directory / "aflow").glob("prefix_*.json")):
            selected = {row[0] for row in database.execute(
                "SELECT source_id FROM selected WHERE source='aflow' AND source_id GLOB ? AND payload IS NULL",
                ("aflow:" + path.stem[-2:] + "*",))}
            if selected:
                tasks.append(("aflow", path, selected))
    with ProcessPoolExecutor(max_workers=min(workers, 8), mp_context=mp.get_context("spawn")) as pool:
        for task, rows in zip(tasks, pool.map(read_source, tasks)):
            database.executemany("UPDATE selected SET payload=? WHERE source=? AND source_id=?", rows)
            database.commit()
            print(f"source={task[0]} file={task[1].name} indexed={len(rows)}", flush=True)
    print("source records", database.execute(
        "SELECT source, COUNT(*), COUNT(payload) FROM selected GROUP BY source").fetchall(), flush=True)


def import_oqmd(root):
    WORK.mkdir(parents=True, exist_ok=True)
    directory = root / "pxrd_bench/sources/oqmd/mysql-data"
    directory.mkdir(exist_ok=True)
    (directory / "temporary").mkdir(exist_ok=True)
    socket = WORK / "oqmd.sock"
    if not (directory / "mysql").exists():
        subprocess.run(["mariadb-install-db", "--no-defaults", "--datadir=" + str(directory),
            "--auth-root-authentication-method=normal", "--skip-test-db"], check=True)
    server = subprocess.Popen(["mariadbd", "--no-defaults",
        "--datadir=" + str(directory), "--socket=" + str(socket),
        "--pid-file=" + str(WORK / "oqmd.pid"), "--tmpdir=" + str(directory / "temporary"),
        "--skip-networking", "--skip-name-resolve", "--innodb-buffer-pool-size=32G",
        "--innodb-log-file-size=1G", "--max-allowed-packet=1G"])
    subprocess.run(["mariadb-admin", "--no-defaults", "--user=root",
                    "--socket=" + str(socket), "--wait=60", "ping"], check=True)
    command = ["mariadb", "--no-defaults", "--user=root", "--socket=" + str(socket)]
    subprocess.run(command + ["-e", "CREATE DATABASE IF NOT EXISTS qmdb_migrate"], check=True)
    importer = subprocess.Popen(command + ["--binary-mode", "--max-allowed-packet=1G", "qmdb_migrate"],
                                stdin=subprocess.PIPE)
    # These five tables supply the official formation-energy -> relaxed-structure join.
    selected = {"atoms", "calculations", "entries", "formation_energies", "structures"}
    active = True
    dump = root / "pxrd_bench/sources/oqmd/qmdb__v1_5__102021.sql.gz"
    with gzip.open(dump, "rb") as stream:
        for line in stream:
            if line.startswith(b"DROP TABLE IF EXISTS "):
                table = line.split(b"`")[1].decode()
                active = table in selected
                if active:
                    print(f"oqmd importing table={table}", flush=True)
            if active:
                importer.stdin.write(line)
    importer.stdin.close()
    result = importer.wait()
    if result:
        raise subprocess.CalledProcessError(result, importer.args)
    print(f"oqmd SQL import complete server_pid={server.pid}", flush=True)


def load_oqmd(database):
    command = ["mariadb", "--no-defaults", "--user=root",
               "--socket=" + str(WORK / "oqmd.sock"), "--batch", "--raw", "--quick",
               "--skip-column-names", "qmdb_migrate"]
    pending = database.execute("SELECT source_id FROM selected WHERE source='oqmd' AND payload IS NULL")
    identifiers = list(itertools.islice(pending, 10000))
    if not identifiers:
        return
    query = """SELECT fe.id,s.x1,s.x2,s.x3,s.y1,s.y2,s.y3,s.z1,s.z2,s.z3,
        a.id,a.site_id,a.element_id,a.x,a.y,a.z,a.occupancy
        FROM bench_selected_fe b JOIN formation_energies fe ON fe.id=b.id
        JOIN entries e ON e.id=fe.entry_id JOIN calculations c ON c.id=fe.calculation_id
        JOIN structures s ON s.id=c.output_id JOIN atoms a ON a.structure_id=s.id
        WHERE fe.fit_id='standard' AND e.id=e.duplicate_of_id
        ORDER BY fe.id,COALESCE(a.site_id,a.id),a.id"""
    # Spool the MariaDB result before the slower CIF conversions and SQLite writes.
    with TemporaryFile(mode="w+", dir=WORK, encoding="utf-8") as table:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=table, text=True) as client:
            client.stdin.write("CREATE TEMPORARY TABLE bench_selected_fe (id INT PRIMARY KEY);\n")
            while identifiers:
                values = ",".join(f"({int(row[0].removeprefix('oqmd-fe-'))})" for row in identifiers)
                client.stdin.write(f"INSERT INTO bench_selected_fe VALUES {values};\n")
                identifiers = list(itertools.islice(pending, 10000))
            client.stdin.write(query + ";\n")
            client.stdin.close()
            if client.wait():
                raise subprocess.CalledProcessError(client.returncode, command)
        table.seek(0)
        updates = []
        count = 0
        for identifier, group in itertools.groupby(csv.reader(table, delimiter="\t"), key=lambda row: row[0]):
            rows = list(group)
            lattice = np.asarray(rows[0][1:10], dtype=float).reshape(3, 3)
            sites = {}
            for row in rows:
                key = row[11] if row[11] != "NULL" else row[10]
                species, _ = sites.setdefault(key, ({}, [float(value) for value in row[13:16]]))
                species[row[12]] = species.get(row[12], 0.0) + float(row[16])
            # OQMD's published source path serializes and reparses CIF before primitive reduction.
            structure = Structure(lattice, [value[0] for value in sites.values()],
                                  [value[1] for value in sites.values()])
            structure = Structure.from_str(structure.to(fmt="cif"), fmt="cif")
            updates.append((json.dumps({"lattice": structure.lattice.matrix.tolist(),
                "species": [site.specie.symbol for site in structure], "frac": structure.frac_coords.tolist()},
                separators=(",", ":")), "oqmd", "oqmd-fe-" + identifier))
            count += 1
            if len(updates) == 1000:
                database.executemany("UPDATE selected SET payload=? WHERE source=? AND source_id=?", updates)
                database.commit()
                updates.clear()
                print(f"source=oqmd indexed={count}", flush=True)
    database.executemany("UPDATE selected SET payload=? WHERE source=? AND source_id=?", updates)
    database.commit()
    print(f"source=oqmd indexed={count} complete", flush=True)


def init_worker(spec):
    global SPEC, CALCULATOR
    torch.set_num_threads(1)
    SPEC = spec
    CALCULATOR = XRDCalculator(wavelength=spec["wavelength"])


def build_target(task):
    _, source, payload = task
    record = json.loads(payload)
    lattice = Lattice.from_parameters(*record["geometry"]) if source == "aflow" else record["lattice"]
    structure = Structure(lattice, record["species"], record["frac"], to_unit_cell=True)
    primitive = structure.get_primitive_structure(tolerance=0.01)
    pattern = CALCULATOR.get_pattern(primitive, two_theta_range=(SPEC["two_theta_min"], SPEC["two_theta_max"]))
    pxrd = broaden(pattern.x, pattern.y, SPEC)
    reduced = primitive.get_reduced_structure(reduction_algo="niggli")
    count = len(reduced)
    species = np.zeros(52, dtype=np.uint8)
    frac = np.zeros((52, 3), dtype=np.float32)
    species[:count] = reduced.atomic_numbers
    frac[:count] = reduced.frac_coords % 1
    lattice = torch.from_numpy(reduced.lattice.matrix.copy()).double()
    cell = encode_lattice(lattice, torch.tensor(float(count), dtype=torch.float64)).float().numpy()
    return species, frac, cell, count, pxrd


def build_dataset(root, database, reference, workers, shard_size):
    spec = reference["pxrd"]
    destination = root / "pxrd_bench" / "processed"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as staging, ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"), initializer=init_worker, initargs=(spec,)
    ) as pool:
        temporary = Path(staging)
        moments = np.zeros((2, 6), dtype=np.float64)
        counts = {}
        for split, split_spec in reference["splits"].items():
            output = destination / split
            for name in ("structures", "pxrd"):
                (output / name).mkdir(parents=True, exist_ok=True)
            tasks = iter(database.execute("SELECT material_id,source,payload FROM selected "
                                         "WHERE split=? ORDER BY row_index", (split,)))
            shards = []
            count = 0
            with (temporary / "structures.jsonl").open("w") as catalog:
                while rows := list(itertools.islice(tasks, shard_size)):
                    name = f"shard-{len(shards):06d}"
                    target = output / "pxrd" / (name + ".npy")
                    structure_file = output / "structures" / (name + ".npz")
                    if target.exists() and len(np.load(target, mmap_mode="r")) != len(rows):
                        raise ValueError(f"{target} has a different shard size from the current build")
                    if not target.exists() or not structure_file.exists():
                        values = list(pool.map(build_target, rows, chunksize=8))
                        species, frac, cell, atoms, pxrd = zip(*values)
                        np.savez(temporary / structure_file.name, species=np.stack(species), frac=np.stack(frac),
                                 cell=np.stack(cell), num_atoms=np.asarray(atoms, dtype=np.uint8))
                        np.save(temporary / target.name, np.stack(pxrd))
                        (temporary / structure_file.name).replace(structure_file)
                        (temporary / target.name).replace(target)
                    if split == "train":
                        with np.load(structure_file) as arrays:
                            cells = arrays["cell"].astype(np.float64)
                        moments[0] += cells.sum(0)
                        moments[1] += np.square(cells).sum(0)
                    for index, row in enumerate(rows):
                        catalog.write(json.dumps({"entry_id": count + index + 1,
                            "material_id": row[0], "source": row[1]}, separators=(",", ":")) + "\n")
                    shards.append({"file": "pxrd/" + name + ".npy", "start": count, "samples": len(rows)})
                    count += len(rows)
                    print(f"build dataset=pxrd_bench split={split} records={count}", flush=True)
            if count != split_spec["rows"]:
                raise ValueError(f"{split} has {count} indexed rows, registry specifies {split_spec['rows']}")
            manifest = {"format": "diffracsp-xrd-shards", "dataset": "pxrd_bench", "split": split,
                "samples": count, "simulations_per_entry": 1, "structure_catalog": "structures.jsonl",
                "num_points": spec["bins"], "min_angle": spec["two_theta_min"],
                "max_angle": spec["two_theta_min"] + (spec["bins"] - 1) * spec["bin_width"],
                "intensity_scale": 1.0, "shards": shards}
            (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            (temporary / "structures.jsonl").replace(output / "structures.jsonl")
            (temporary / "manifest.json").replace(output / "manifest.json")
            counts[split] = count
        mean = moments[0] / counts["train"]
        std = np.sqrt(moments[1] / counts["train"] - mean**2)
        summary = {"dataset": "pxrd_bench", "splits": counts, "pxrd": reference["pxrd"],
                   "cell_mean": mean.tolist(), "cell_std": std.tolist()}
        (temporary / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        (temporary / "manifest.json").replace(destination / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--stage", choices=("index", "sql", "oqmd", "build"), required=True)
    parser.add_argument("--sources", nargs="+", default=["materials_project", "alexandria", "aflow"])
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--shard-size", type=int, default=2048)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "sql":
        import_oqmd(args.root)
    else:
        if args.stage == "index":
            database, reference = index_registry(args.root)
        else:
            database = sqlite3.connect(args.root / "pxrd_bench/structures.sqlite", timeout=600)
            reference = json.loads((args.root / "pxrd_bench/registry/manifest.json").read_text())
        if args.stage == "index":
            import_sources(args.root, database, args.sources, args.workers)
        elif args.stage == "oqmd":
            load_oqmd(database)
        else:
            build_dataset(args.root, database, reference, args.workers, args.shard_size)
        database.close()


if __name__ == "__main__":
    main()
