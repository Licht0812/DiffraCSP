from __future__ import annotations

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
        proxy_state = _ContiguousCellState(state)
        return original_forward(proxy_state)

    calculator.forward = MethodType(_patched_forward, calculator)
    return calculator


def make_nequip_batch_calculator(compiled_model: str, stability_device: str):
    import openequivariance  # Registers operators used by the compiled H20 model.
    from nequip.integrations.torchsim import NequIPTorchSimCalc

    prev_default_dtype = torch.get_default_dtype()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Trying to use model type names")
            calc = NequIPTorchSimCalc.from_compiled_model(
                compile_path=compiled_model,
                device=stability_device,
            )
            calc = _use_contiguous_cells(calc)
    finally:
        # NequIP compiled model loading mutates torch global default dtype.
        torch.set_default_dtype(prev_default_dtype)
    return calc


def torch_system_max_forces(forces: torch.Tensor, system_idx: torch.Tensor) -> list[float]:
    norms = torch.linalg.vector_norm(forces, dim=1)
    n_systems = int(system_idx.max().item()) + 1 if norms.numel() else 0
    values: list[float] = []
    for sys_idx in range(n_systems):
        mask = system_idx == sys_idx
        if not torch.any(mask):
            values.append(float("nan"))
            continue
        values.append(float(norms[mask].max().detach().cpu().item()))
    return values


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
            if not torch.isfinite(optim_state.energy).all():
                raise RelaxationError("relax_non_finite")
            if not torch.isfinite(optim_state.forces).all():
                raise RelaxationError("relax_non_finite")
            max_forces = torch_system_max_forces(
                optim_state.forces,
                optim_state.system_idx,
            )
            offenders = [
                idx for idx, force in enumerate(max_forces) if force > self.max_force_abort
            ]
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


def _build_mp2020_parameters(composition: Any, mp2020_compat: Any) -> dict[str, Any]:
    """Build synthetic metadata expected by MP2020 compatibility corrections."""
    sorted_elements = sorted(
        (el for el in composition.elements if composition[el] > 0),
        key=lambda el: el.X,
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
        corrected = mp2020_compat.process_entry(raw_entry.copy(), on_error="raise")
        if corrected is None:
            return None, "mp2020_removed"
        e_above = float(ppd.get_e_above_hull(corrected, allow_negative=True))
    except (CompatibilityError, PhaseDiagramError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return None, f"mp2020_exception:{type(exc).__name__}"

    if not np.isfinite(e_above):
        return None, "nan_eabove"
    return float(e_above), None
