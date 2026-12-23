from __future__ import annotations

import math
import warnings
from types import MethodType
from typing import Any

import numpy as np
import torch
from pymatgen.analysis.phase_diagram import PhaseDiagramError
from pymatgen.entries.compatibility import CompatibilityError


class _ContiguousCellState:
    """Proxy a torch-sim state while materializing row-vector cells contiguously."""

    def __init__(self, state) -> None:
        object.__setattr__(self, "_state", state)

    def __getattr__(self, name: str):
        if name == "row_vector_cell":
            return self._state.row_vector_cell.contiguous()
        return getattr(self._state, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._state, name, value)


def _use_contiguous_cells(calculator):
    """Wrap NequIP TorchSim forward so model cell input is contiguous.

    TorchSim exposes ``row_vector_cell`` as a transpose view of ``state.cell``.
    Some downstream Warp-backed paths reject the resulting non-contiguous
    ``(batch, 3, 3)`` tensor when stress/cell-filter code is active.
    """

    original_forward = calculator.forward

    def _patched_forward(self, state):
        finite = torch.isfinite(state.cell).all(dim=(1, 2))
        if not finite.all():
            raise RelaxationError("relax_non_finite", torch.where(~finite)[0].tolist())
        proxy_state = _ContiguousCellState(state)
        return original_forward(proxy_state)

    calculator.forward = MethodType(_patched_forward, calculator)
    return calculator


def _periodic_neighbors(data, r_max):
    from nequip.data import AtomicDataDict as keys
    from nvalchemiops.neighborlist import batch_cell_list
    from nvalchemiops.neighborlist.neighbor_utils import NeighborOverflowError, get_neighbor_list_from_neighbor_matrix

    positions = data[keys.POSITIONS_KEY]
    cell = data[keys.CELL_KEY].contiguous()
    inputs = dict(positions=positions, cutoff=r_max, cell=cell, pbc=data[keys.PBC_KEY],
                  batch_idx=data[keys.BATCH_KEY].to(torch.int32))
    matrix, counts, shifts = batch_cell_list(**inputs, return_neighbor_list=False)
    try:
        edges, _, offsets = get_neighbor_list_from_neighbor_matrix(matrix, counts, shifts, fill_value=len(positions))
    except NeighborOverflowError:
        edges, _, offsets = batch_cell_list(**inputs, max_neighbors=int(counts.max()), return_neighbor_list=True)
    data[keys.EDGE_INDEX_KEY] = edges.long()
    data[keys.EDGE_CELL_SHIFT_KEY] = offsets.to(cell.dtype)
    return data


def make_nequip_batch_calculator(compiled_model: str, stability_device: str):
    import openequivariance  # Registers operators used by the compiled H20 model.
    from nequip.data import register_neighborlist_backend
    from nequip.integrations.torchsim import NequIPTorchSimCalc

    register_neighborlist_backend("diffracsp_periodic", _periodic_neighbors, supports_cuda=True, overwrite=True)
    prev_default_dtype = torch.get_default_dtype()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Trying to use model type names")
            calc = NequIPTorchSimCalc.from_compiled_model(
                compile_path=compiled_model,
                device=stability_device,
                neighborlist_backend="diffracsp_periodic",
            )
            calc = _use_contiguous_cells(calc)
    finally:
        # NequIP compiled model loading mutates torch global default dtype.
        torch.set_default_dtype(prev_default_dtype)
    return calc


class RelaxationError(FloatingPointError):
    def __init__(self, reason, indices=()):
        super().__init__(reason, indices)
        self.reason = reason
        self.indices = indices


class NequIPBatchRelaxer:
    def __init__(self, compile_path, device):
        self.calculator = make_nequip_batch_calculator(compile_path, device)
        self.max_force_abort = 1e6

    def relax_many(
        self,
        structs,
        steps: int = 200,
    ) -> list[dict[str, Any]]:
        structures = list(structs)
        if not structures:
            return []

        import torch_sim as ts

        state = ts.io.structures_to_state(
            structures,
            device=self.calculator.device,
            dtype=self.calculator.dtype,
        )

        optim_state = ts.fire_init(
            state=state,
            model=self.calculator,
            cell_filter=ts.CellFilter.frechet,
            fire_flavor="ase_fire",
        )
        for _ in range(int(steps)):
            optim_state = ts.fire_step(
                state=optim_state,
                model=self.calculator,
                fire_flavor="ase_fire",
            )
            if not (torch.isfinite(optim_state.energy).all() & torch.isfinite(optim_state.forces).all()):
                raise RelaxationError("relax_non_finite")
            divergent = torch.linalg.vector_norm(optim_state.forces, dim=1) > self.max_force_abort
            offenders = optim_state.system_idx[divergent].unique().tolist()
            if offenders:
                raise RelaxationError("relax_divergence", offenders)
        final_structures = ts.io.state_to_structures(optim_state)
        energies = optim_state.energy.detach().cpu().numpy()

        return [
            {
                "final_structure": final_structure,
                "energy": float(total_energy),
                "nsteps": steps,
            }
            for final_structure, total_energy in zip(final_structures, energies, strict=True)
        ]


def _pauling_electronegativity(element: Any) -> float:
    value = element._data.get("X")
    return float(value) if value is not None and math.isfinite(value) else -math.inf


def _build_mp2020_parameters(composition: Any, mp2020_compat: Any) -> dict[str, Any]:
    """Build synthetic metadata expected by MP2020 compatibility corrections."""
    sorted_elements = sorted(
        (el for el in composition.elements if composition[el] > 0),
        key=_pauling_electronegativity,
    )
    most_electroneg = sorted_elements[-1].symbol if sorted_elements else None
    u_settings = mp2020_compat.u_settings.get(most_electroneg, {})
    hubbards = {
        el.symbol: float(u_settings.get(el.symbol, 0.0))
        for el in composition.elements
        if float(u_settings.get(el.symbol, 0.0)) != 0.0
    }
    run_type = "GGA+U" if hubbards else "GGA"
    return {"run_type": run_type, "hubbards": hubbards, "software": "vasp"}


def compute_e_above_hull_mp2020_like(
    ppd,
    structure,
    e_total: float,
    *,
    mp2020_compat: Any | None = None,
    entry_id: str | None = None,
) -> tuple[float | None, str | None]:
    """MP2020-like parity: apply MP2020 correction to an ML entry, then compute hull distance."""
    if not np.isfinite(e_total):
        return None, "nan_eabove"

    from pymatgen.entries.computed_entries import ComputedStructureEntry

    if mp2020_compat is None:
        from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
        mp2020_compat = MaterialsProject2020Compatibility(check_potcar=False)

    try:
        mp2020_params = _build_mp2020_parameters(
            composition=structure.composition,
            mp2020_compat=mp2020_compat,
        )
        raw_entry = ComputedStructureEntry(
            composition=structure.composition,
            energy=float(e_total),
            structure=structure,
            entry_id=entry_id,
            parameters=mp2020_params,
        )
        corrected = mp2020_compat.process_entry(raw_entry, on_error="raise")
        if corrected is None:
            return None, "mp2020_removed"
        e_above = float(ppd.get_e_above_hull(corrected, allow_negative=True))
    except (CompatibilityError, PhaseDiagramError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return None, f"mp2020_exception:{type(exc).__name__}"

    if not np.isfinite(e_above):
        return None, "nan_eabove"
    return float(e_above), None
