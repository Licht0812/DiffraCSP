"""VE-EDM with Train-Sample-Consistent Asynchronous Mobius Schedule, Nearest-Prototype Decoding, and 50-NFE Heun Sampler."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..src.flow import sampling_groups

LOSS_NAMES = ("loss", "coord_loss", "type_loss", "lattice_loss")


def wrap_centered(u: torch.Tensor) -> torch.Tensor:
    return u - torch.floor(u + 0.5)


def mobius_warp(u: torch.Tensor, gamma: float) -> torch.Tensor:
    """Monotone Mobius diffeomorphism u_q = (gamma * u) / (1 + (gamma - 1) * u) on [0, 1]."""
    g = float(gamma)
    if abs(g - 1.0) < 1e-8:
        return u
    return (g * u) / (1.0 + (g - 1.0) * u).clamp_min(1e-8)


def karras_progress_from_sigma(sigma: torch.Tensor, sigma_min: float = 0.002, sigma_max: float = 80.0, rho: float = 7.0) -> torch.Tensor:
    inv_rho = 1.0 / float(rho)
    s_max_r = float(sigma_max) ** inv_rho
    s_min_r = float(sigma_min) ** inv_rho
    return ((sigma.float().clamp(float(sigma_min), float(sigma_max)) ** inv_rho - s_max_r) / (s_min_r - s_max_r)).clamp(0.0, 1.0)


def sigma_from_karras_progress(u: torch.Tensor, sigma_min: float = 0.002, sigma_max: float = 80.0, rho: float = 7.0) -> torch.Tensor:
    inv_rho = 1.0 / float(rho)
    s_max_r = float(sigma_max) ** inv_rho
    s_min_r = float(sigma_min) ** inv_rho
    return (s_max_r + u.float().clamp(0.0, 1.0) * (s_min_r - s_max_r)) ** float(rho)


def mobius_sigmas_from_progress(
    u: torch.Tensor,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    gamma_lattice: float = 1.15,
    gamma_coord: float = 1.00,
    gamma_type: float = 1.45,
) -> torch.Tensor:
    """Map master Karras progress u in [0, 1] to (sigma_lat, sigma_coord, sigma_type) of shape (..., 3)."""
    sig_lat = sigma_from_karras_progress(mobius_warp(u, gamma_lattice), sigma_min, sigma_max, rho)
    sig_coord = sigma_from_karras_progress(mobius_warp(u, gamma_coord), sigma_min, sigma_max, rho)
    sig_type = sigma_from_karras_progress(mobius_warp(u, gamma_type), sigma_min, sigma_max, rho)
    return torch.stack((sig_lat, sig_coord, sig_type), dim=-1)


def sample_mobius_sigmas(
    bsz: int,
    device: torch.device,
    p_mean: float = -1.2,
    p_std: float = 1.2,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    gamma_lattice: float = 1.15,
    gamma_coord: float = 1.00,
    gamma_type: float = 1.45,
    training: bool = True,
) -> torch.Tensor:
    """Sample master log-normal sigma_base and map onto the asynchronous Mobius curve (B, 3)."""
    if training:
        u_q = ((torch.randperm(bsz, device=device).float() + torch.rand(bsz, device=device)) / float(bsz)).clamp(1e-6, 1.0 - 1e-6)
    else:
        u_q = ((torch.arange(bsz, device=device, dtype=torch.float32) + 0.5) / float(bsz)).clamp(1e-6, 1.0 - 1e-6)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * u_q - 1.0)
    sigma_base = (float(p_mean) + float(p_std) * z).exp().clamp(float(sigma_min), float(sigma_max))
    u_master = karras_progress_from_sigma(sigma_base, sigma_min=sigma_min, sigma_max=sigma_max, rho=rho)
    return mobius_sigmas_from_progress(
        u_master,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        rho=rho,
        gamma_lattice=gamma_lattice,
        gamma_coord=gamma_coord,
        gamma_type=gamma_type,
    )


def build_aa_scales(
    t_main_3: torch.Tensor,
    sigma_min: float,
    sigma_max: float,
    mobius_gamma_lattice: float = 1.15,
    mobius_gamma_coord: float = 1.00,
    mobius_gamma_type: float = 1.45,
    aa_rho_types: float = 0.0,
    aa_rho_coords: float = 0.0,
    aa_rho_lattice: float = 0.0,
    aa_frac_max_scale: float = 0.0,
) -> dict[str, torch.Tensor]:
    num_nodes = int(t_main_3.shape[0])
    u_grid = torch.linspace(0.0, 1.0, num_nodes, device=t_main_3.device, dtype=torch.float32)
    unit_scale = torch.ones_like(u_grid[:-1])
    scales: dict[str, torch.Tensor] = {}
    specs = (
        (0, "lattice", float(aa_rho_lattice), float(mobius_gamma_lattice)),
        (1, "coords", float(aa_rho_coords), float(mobius_gamma_coord)),
        (2, "types", float(aa_rho_types), float(mobius_gamma_type)),
    )
    for ch_idx, target, rho_q, gamma_q in specs:
        if rho_q <= 0.0:
            scales[target] = unit_scale
            continue
        aa_main = sigma_from_karras_progress(mobius_warp(u_grid, gamma_q), sigma_min=sigma_min, sigma_max=sigma_max, rho=rho_q)
        delta_base = (t_main_3[1:, ch_idx] - t_main_3[:-1, ch_idx]).abs().clamp_min(1e-12)
        scale_steps = ((aa_main[1:] - aa_main[:-1]).abs() / delta_base).clamp_min(1.0)
        if target == "coords" and float(aa_frac_max_scale) > 0.0:
            scale_steps = scale_steps.clamp(max=float(aa_frac_max_scale))
        scales[target] = scale_steps
    return scales


@torch.no_grad()
def decode_chemistry(model, elements: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=elements.device.type, enabled=False):
        pred_idx = F.linear(elements.float(), model.codebook[1:].float()).argmax(dim=-1)
    pred_z = model.element_types[pred_idx]
    return torch.where(valid, pred_z, torch.zeros_like(pred_z))


def _dng_loss_epilogue(
    model,
    lat_noisy: torch.Tensor,
    frac_c_noisy: torch.Tensor,
    elem_noisy: torch.Tensor,
    sigma_3: torch.Tensor,
    r_cell: torch.Tensor,
    r_coord: torch.Tensor,
    r_elem: torch.Tensor,
    lat_clean: torch.Tensor,
    frac_c_clean: torch.Tensor,
    elem_clean: torch.Tensor,
    valid: torch.Tensor,
    w_type: float,
    w_coord: float,
    w_lat: float,
):
    sig_lat, sig_coord, sig_type = sigma_3.float().unbind(-1)
    valid_f = valid.float()
    mask = valid_f[..., None]

    d_lat, d_frac_c, d_elem = model.precondition_outputs(
        lat_noisy, frac_c_noisy, elem_noisy, sigma_3, r_cell, r_coord, r_elem, valid)
    sd_y, sd_f, sd_t = model.sigma_data_lattice, model.sigma_data_coord, model.sigma_data_type

    st_a = sig_type[:, None, None]
    sf_a = sig_coord[:, None, None]
    sy_l = sig_lat[:, None]
    wt = (st_a.square() + sd_t * sd_t) / (st_a * sd_t).square()
    wf = (sf_a.square() + sd_f * sd_f) / (sf_a * sd_f).square()
    wy = (sy_l.square() + sd_y * sd_y) / (sy_l * sd_y).square()

    denom = valid_f.sum().clamp_min(1.0)
    type_loss = (wt * (d_elem - elem_clean).square() * mask).sum() / denom
    coord_loss = (wf * wrap_centered(d_frac_c - frac_c_clean).square() * mask).sum() / denom
    lattice_loss = (wy * (d_lat - lat_clean).square()).mean()
    total = w_type * type_loss + w_coord * coord_loss + w_lat * lattice_loss
    return total, coord_loss, type_loss, lattice_loss


_compiled_dng_loss_epilogue = torch.compile(_dng_loss_epilogue, fullgraph=True, dynamic=False)


def compute_loss(model, forward, batch, cfg, training: bool = False):
    species_raw = batch["species"]
    frac_raw = batch["frac"].float()
    count, slots = species_raw.shape
    device = species_raw.device

    if training:
        perm_noise = torch.rand(count, slots, device=device)
        perm = torch.where(species_raw.ne(0), perm_noise, perm_noise + 2.0).argsort(dim=1)
        species_in = species_raw.gather(1, perm)
        frac_clean = (frac_raw.gather(1, perm[..., None].expand(-1, -1, 3)) + torch.rand(count, 1, 3, device=device)).remainder(1.0)
    else:
        species_in = species_raw
        frac_clean = frac_raw.remainder(1.0)

    valid = species_in.ne(0)
    valid_col = valid.float()[..., None]
    frac_clean = frac_clean * valid_col

    sigma_3 = sample_mobius_sigmas(
        bsz=count,
        device=device,
        p_mean=float(getattr(cfg, "edm_p_mean", -1.2)),
        p_std=float(getattr(cfg, "edm_p_std", 1.2)),
        sigma_min=float(getattr(cfg, "sigma_min", 0.002)),
        sigma_max=float(getattr(cfg, "sigma_max", 80.0)),
        rho=float(getattr(cfg, "edm_rho", 7.0)),
        gamma_lattice=float(getattr(cfg, "mobius_gamma_lattice", 1.15)),
        gamma_coord=float(getattr(cfg, "mobius_gamma_coord", 1.00)),
        gamma_type=float(getattr(cfg, "mobius_gamma_type", 1.45)),
        training=training,
    )
    sig_lat, sig_coord, sig_type = sigma_3.unbind(-1)

    elem_clean = model.encode_elements(species_in, valid).float()
    frac_c_clean = (frac_clean - 0.5) * valid_col
    lat_clean = float(model.sigma_data_lattice) * batch["cell"].float()

    elem_noisy = (elem_clean + sig_type[:, None, None] * torch.randn_like(elem_clean)) * valid_col
    frac_c_noisy = (frac_c_clean + sig_coord[:, None, None] * torch.randn_like(frac_c_clean)) * valid_col
    lat_noisy = lat_clean + sig_lat[:, None] * torch.randn_like(lat_clean)
    frac_in = (frac_c_noisy + 0.5).remainder(1.0) * valid_col

    condition = model.build_condition(valid)
    condition["elements"] = elem_noisy
    if training and "site_index" in batch:
        condition["site_index"] = batch["site_index"]

    geometry = model.geometry(lat_noisy, frac_in, condition)
    r_cell, r_coord, r_elem = forward(lat_noisy, frac_in, sigma_3, condition, geometry=geometry)

    with torch.autocast(device_type=device.type, enabled=False):
        epilogue = _compiled_dng_loss_epilogue if device.type == "cuda" else _dng_loss_epilogue
        total, coord_loss, type_loss, lattice_loss = epilogue(
            model, lat_noisy, frac_c_noisy, elem_noisy, sigma_3, r_cell, r_coord, r_elem,
            lat_clean, frac_c_clean, elem_clean, valid, float(getattr(cfg, "type_loss_weight", 1.0)),
            float(getattr(cfg, "coord_loss_weight", 50.0)), float(getattr(cfg, "lattice_loss_weight", 5.0)),
        )

    return {
        "loss": total,
        "coord_loss": coord_loss.detach(),
        "type_loss": type_loss.detach(),
        "lattice_loss": lattice_loss.detach(),
    }


def initial_states(model, samples: int, generator: torch.Generator):
    slots = model.max_atoms
    weights = model.count_probabilities.detach().cpu().clone()
    weights[0] = 0.0
    counts = torch.multinomial(weights / weights.sum(), samples, replacement=True, generator=generator)
    valid_col = (torch.arange(slots)[None, :] < counts[:, None]).float()[..., None]

    lat_z = torch.randn(samples, 6, generator=generator, dtype=torch.float32)
    frac_z = torch.randn(samples, slots, 3, generator=generator, dtype=torch.float32) * valid_col
    elem_z = torch.randn(samples, slots, model.element_width, generator=generator, dtype=torch.float32) * valid_col
    return counts.tolist(), (lat_z, frac_z, elem_z)


def _denoise_edm(
    model,
    lat_noisy: torch.Tensor,
    frac_c_noisy: torch.Tensor,
    elem_noisy: torch.Tensor,
    sigma_vec3: torch.Tensor,
    condition: dict,
):
    valid = condition["valid"]
    valid_col = valid.float()[..., None]
    sigma_3 = sigma_vec3[None, :].expand(lat_noisy.shape[0], 3).contiguous()
    frac_in = (frac_c_noisy + 0.5).remainder(1.0) * valid_col

    cond = dict(condition)
    cond["elements"] = elem_noisy * valid_col
    r_cell, r_coord, r_elem = model.sampling_velocity(lat_noisy, frac_in, sigma_3, cond)

    return model.precondition_outputs(lat_noisy, frac_c_noisy, elem_noisy, sigma_3, r_cell, r_coord, r_elem, valid)


@torch.no_grad()
def sample(
    model,
    condition: dict,
    steps: int,
    initial: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    edm_rho: float = 7.0,
    mobius_gamma_lattice: float = 1.15,
    mobius_gamma_coord: float = 1.00,
    mobius_gamma_type: float = 1.45,
    s_churn: float = 10.0,
    s_min: float = 0.0,
    s_max: float = 999.0,
    s_noise: float = 1.003,
    aa_rho_types: float = 0.0,
    aa_rho_coords: float = 0.0,
    aa_rho_lattice: float = 0.0,
    aa_frac_max_scale: float = 0.0,
    generator: torch.Generator | None = None,
):
    lat_z, frac_z, elem_z = initial
    device = lat_z.device
    valid = condition["valid"]
    valid_col = valid.float()[..., None]
    if steps < 1:
        raise ValueError("sampling_steps must be positive")
    u_nodes = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
    base_nodes = sigma_from_karras_progress(u_nodes, sigma_min=sigma_min, sigma_max=sigma_max, rho=edm_rho)
    t_nodes_3 = mobius_sigmas_from_progress(
        u_nodes,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        rho=edm_rho,
        gamma_lattice=mobius_gamma_lattice,
        gamma_coord=mobius_gamma_coord,
        gamma_type=mobius_gamma_type,
    )
    aa_scales = build_aa_scales(
        t_nodes_3,
        sigma_min,
        sigma_max,
        mobius_gamma_lattice=mobius_gamma_lattice,
        mobius_gamma_coord=mobius_gamma_coord,
        mobius_gamma_type=mobius_gamma_type,
        aa_rho_types=aa_rho_types,
        aa_rho_coords=aa_rho_coords,
        aa_rho_lattice=aa_rho_lattice,
        aa_frac_max_scale=aa_frac_max_scale,
    )
    t0_lat, t0_coord, t0_type = t_nodes_3[0].unbind()
    lat_cur = lat_z.float() * t0_lat
    frac_c_cur = wrap_centered(frac_z.float() * t0_coord) * valid_col
    elem_cur = (elem_z.float() * t0_type) * valid_col

    base = base_nodes[:-1]
    current = t_nodes_3[:-1]
    hats = current
    if s_churn > 0:
        gamma = min(s_churn / steps, math.sqrt(2.0) - 1.0)
        active = (base >= s_min) & (base <= s_max) & (base < sigma_max)
        u_hat = karras_progress_from_sigma((base * (1 + gamma)).clamp_max(sigma_max), sigma_min, sigma_max, edm_rho)
        warped = mobius_sigmas_from_progress(u_hat, sigma_min, sigma_max, edm_rho, mobius_gamma_lattice,
                                          mobius_gamma_coord, mobius_gamma_type)
        hats = torch.where(active[:, None], torch.maximum(current, warped), current)
    inject = (hats > current).any(-1, keepdim=True)
    noise = (hats.square() - current.square()).clamp_min(0).sqrt() * s_noise
    scales = torch.stack([aa_scales[name] for name in ("lattice", "coords", "types")], -1)
    # One small host transfer covers all solver branches and coefficients for this batch.
    schedule = torch.cat((hats, t_nodes_3[1:], noise, scales, inject), -1).tolist()
    for i, (th_lat, th_coord, th_type, tn_lat, tn_coord, tn_type, sy, sf, se,
            alpha_y, alpha_f, alpha_t, churn) in enumerate(schedule):
        t_hat_3, t_next_3 = hats[i], t_nodes_3[i + 1]
        if churn:
            lat_hat = lat_cur + sy * torch.randn(lat_cur.shape, dtype=lat_cur.dtype, device=device, generator=generator)
            frac_c_hat = (
                frac_c_cur + sf * torch.randn(frac_c_cur.shape, dtype=frac_c_cur.dtype, device=device, generator=generator)
            ) * valid_col
            elem_hat = (
                elem_cur + se * torch.randn(elem_cur.shape, dtype=elem_cur.dtype, device=device, generator=generator)
            ) * valid_col
        else:
            lat_hat, frac_c_hat, elem_hat = lat_cur, frac_c_cur, elem_cur

        d_lat_1, d_frac_1, d_elem_1 = _denoise_edm(
            model, lat_hat, frac_c_hat, elem_hat, t_hat_3, condition
        )

        dx_lat_1 = alpha_y * ((lat_hat - d_lat_1) / th_lat)
        dx_frac_1 = alpha_f * (wrap_centered(frac_c_hat - d_frac_1) / th_coord)
        dx_elem_1 = alpha_t * ((elem_hat - d_elem_1) / th_type)

        dt_lat, dt_coord, dt_type = tn_lat - th_lat, tn_coord - th_coord, tn_type - th_type
        lat_pred = lat_hat + dt_lat * dx_lat_1
        frac_c_pred = wrap_centered(frac_c_hat + dt_coord * dx_frac_1) * valid_col
        elem_pred = (elem_hat + dt_type * dx_elem_1) * valid_col

        d_lat_2, d_frac_2, d_elem_2 = _denoise_edm(
            model, lat_pred, frac_c_pred, elem_pred, t_next_3, condition
        )
        raw_dx_lat_2 = (lat_pred - d_lat_2) / tn_lat
        raw_dx_frac_2 = wrap_centered(frac_c_pred - d_frac_2) / tn_coord
        raw_dx_elem_2 = (elem_pred - d_elem_2) / tn_type

        lat_cur = lat_hat + dt_lat * 0.5 * (dx_lat_1 + alpha_y * raw_dx_lat_2)
        frac_c_cur = wrap_centered(frac_c_hat + dt_coord * 0.5 * (dx_frac_1 + alpha_f * raw_dx_frac_2)) * valid_col
        elem_cur = (elem_hat + dt_type * 0.5 * (dx_elem_1 + alpha_t * raw_dx_elem_2)) * valid_col

    lat_cur = lat_cur - tn_lat * raw_dx_lat_2
    frac_c_cur = wrap_centered(frac_c_cur - tn_coord * raw_dx_frac_2) * valid_col
    elem_cur = (elem_cur - tn_type * raw_dx_elem_2) * valid_col

    final_frac = (frac_c_cur + 0.5).remainder(1.0) * valid_col
    final_sp = decode_chemistry(model, elem_cur, valid)
    final_lat = model.decode_lattice(model.sanitize_cell_from_latent(lat_cur), valid.sum(1), model.geometry_dtype)
    return final_lat, final_frac, final_sp


@torch.no_grad()
def generate(model, cfg, counts, initial, device, *, generator: torch.Generator | None = None):
    total = len(counts)
    lat_all, frac_all, elem_all = initial
    max_slots = model.max_atoms
    species_out = torch.zeros(total, max_slots, dtype=torch.long, device=device)
    frac_out = torch.zeros(total, max_slots, 3, dtype=torch.float32, device=device)
    lattice_out = torch.zeros(total, 3, 3, dtype=torch.float32, device=device)
    if generator is None:
        dist_rank = (
            torch.distributed.get_rank()
            if (torch.distributed.is_available() and torch.distributed.is_initialized())
            else 0
        )
        churn_seed = (int(getattr(cfg, "seed", 0)) + 1_000_003 * int(dist_rank)) & 0x7FFF_FFFF_FFFF_FFFF
        generator = torch.Generator(device=device).manual_seed(churn_seed)

    for _, _, atoms, rows in sampling_groups(counts, cfg, candidates=1):
        slots = min(max_slots, atoms)
        row_idx = torch.tensor(rows, dtype=torch.long)
        sub_counts = torch.tensor([counts[r] for r in rows], device=device, dtype=torch.long)
        valid = torch.arange(slots, device=device)[None, :] < sub_counts[:, None]
        condition = model.build_condition(valid)
        sub_init = (lat_all[row_idx].to(device), frac_all[row_idx, :slots].to(device), elem_all[row_idx, :slots].to(device))

        lat, fr, sp = sample(
            model,
            condition,
            int(cfg.sampling_steps),
            sub_init,
            sigma_min=float(getattr(cfg, "sigma_min", 0.002)),
            sigma_max=float(getattr(cfg, "sigma_max", 80.0)),
            edm_rho=float(getattr(cfg, "edm_rho", 7.0)),
            mobius_gamma_lattice=float(getattr(cfg, "mobius_gamma_lattice", 1.15)),
            mobius_gamma_coord=float(getattr(cfg, "mobius_gamma_coord", 1.00)),
            mobius_gamma_type=float(getattr(cfg, "mobius_gamma_type", 1.45)),
            s_churn=float(getattr(cfg, "s_churn", 10.0)),
            s_min=float(getattr(cfg, "s_min", 0.0)),
            s_max=float(getattr(cfg, "s_max", 999.0)),
            s_noise=float(getattr(cfg, "s_noise", 1.003)),
            aa_rho_types=float(getattr(cfg, "aa_rho_types", 0.0)),
            aa_rho_coords=float(getattr(cfg, "aa_rho_coords", 0.0)),
            aa_rho_lattice=float(getattr(cfg, "aa_rho_lattice", 0.0)),
            aa_frac_max_scale=float(getattr(cfg, "aa_frac_max_scale", 0.0)),
            generator=generator,
        )

        dev_rows = row_idx.to(device)
        lattice_out[dev_rows] = lat.float()
        frac_out[dev_rows, :slots] = fr.float()
        species_out[dev_rows, :slots] = sp.long()

    return frac_out, lattice_out, species_out
