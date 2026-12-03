"""Exact-stoichiometry PXRD conditioning for the MP-20 Möbius/GS Mirage backbone."""
from functools import partial

import torch
import torch.nn.functional as F

from ..dng import flow, model as backbone


LOSS_NAMES = ("loss", "lattice", "coordinates")


class MirageCSP(backbone.MirageCrystalFlow):
    def __init__(self, cfg):
        spectrum = cfg.encoder_config
        super().__init__(cfg.width, cfg.depth, cfg.heads, cfg.cutoff, cfg.geometry_width, cfg.radial_basis_count,
                         spectrum["encoder_width"], cfg.coarse_tokens, cfg.atom_width, cfg.atom_heads,
                         cfg.atom_mlp_ratio, {"pair_width": cfg.pair_width, "atom_spectrum_layers": cfg.atom_spectrum_layers},
                         element_types=cfg.element_types, max_atoms=cfg.max_atoms, element_width=cfg.element_width,
                         coarse_mlp_ratio=cfg.coarse_mlp_ratio, coord_fourier_freqs=cfg.coord_fourier_freqs,
                         gaussian_splat_channels=cfg.gaussian_splat_channels)
        del self.element_head
        self.cfg = cfg

    def build_condition(self, hidden, species):
        valid = species.ne(0)
        norm, projection = self.spectrum
        tokens = projection(F.rms_norm(hidden, norm.normalized_shape, norm.weight.to(hidden.dtype), norm.eps))
        memory = self.spectrum_kv(tokens).reshape(len(species), tokens.shape[1], 2, self.heads, -1)
        memory = memory.permute(0, 2, 3, 1, 4).contiguous()
        spectrum = tokens.mean(1)
        return dict(valid=valid, elements=self.encode_elements(species, valid), memory=memory,
                    spectrum=spectrum)

    def _ghost_tail(self, crystal, atoms, modulation, valid):
        shift, scale = self.final_modulation(modulation).chunk(2, -1)
        crystal = self.norm(crystal.float()) * (1 + scale.float()[:, None]) + shift.float()[:, None]
        shift, scale = self.atom_final_modulation(modulation).chunk(2, -1)
        atoms = self.atom_norm(atoms.float()) * (1 + scale.float()[:, None]) + shift.float()[:, None]
        return self.cell_head(crystal[:, -1]).float(), self.coordinate_head(atoms).float() * valid[..., None]

    def estimate(self, forward, lat, coord, sigmas, condition):
        valid = condition["valid"][..., None]
        # Elements are observed. Their noise level is zero in both training and sampling.
        sigma3 = F.pad(sigmas, (0, 1))
        r_lat, r_coord = forward(lat, (coord + 0.5).remainder(1) * valid, sigma3, condition)
        skip, out, _ = backbone.edm_coefficients(sigmas[:, 0:1], self.sigma_data_lattice)
        lat_out = skip * lat + out * r_lat
        skip, out, _ = backbone.edm_coefficients(sigmas[:, 1:, None], self.sigma_data_coord)
        return lat_out, (skip * coord + out * r_coord) * valid


def compute_loss(model, forward, batch, cfg, training=False):
    species, frac = batch["species"], batch["frac"]
    valid = species.ne(0)
    n = len(frac)
    if training:
        order = (torch.rand_like(frac[..., 0]) + 2 * ~valid).argsort(1)
        species = species.gather(1, order)
        frac = (frac.gather(1, order[..., None].expand(-1, -1, 3)) + torch.rand(n, 1, 3, device=frac.device)).remainder(1)
    sigmas = flow.sample_mobius_sigmas(n, frac.device, cfg.edm_p_mean, cfg.edm_p_std, cfg.sigma_min,
                                     cfg.sigma_max, cfg.edm_rho, cfg.mobius_gamma_lattice,
                                     cfg.mobius_gamma_coord, training=training)[:, :2]
    sl, sf = sigmas[:, :1], sigmas[:, 1:, None]
    lat = model.sigma_data_lattice * batch["cell"]
    coord = (frac - 0.5) * valid[..., None]
    noisy_lat = lat + sl * torch.randn_like(lat)
    noisy_coord = (coord + sf * torch.randn_like(coord)) * valid[..., None]
    condition = model.build_condition(batch["hidden"], species)
    if training and "site_index" in batch:
        condition["site_index"] = batch["site_index"]
    dlat, dcoord = model.estimate(forward, noisy_lat, noisy_coord, sigmas, condition)
    lattice = ((sl.reciprocal().square() + model.sigma_data_lattice ** -2) * (dlat - lat).square()).mean()
    coordinates = ((sf.reciprocal().square() + model.sigma_data_coord ** -2)
                   * flow.wrap_centered(dcoord - coord).square() * valid[..., None]).sum() / valid.sum()
    return {"loss": cfg.coord_loss_weight * coordinates + cfg.lattice_loss_weight * lattice,
            "coordinates": coordinates.detach(), "lattice": lattice.detach()}


@torch.no_grad()
def sample(model, condition, steps, initial):
    if steps < 1:
        raise ValueError("CSP sampling requires at least one step")
    cfg = model.cfg
    mask = condition["valid"][..., None]
    device = mask.device
    if initial is None:
        lat = torch.randn(len(mask), 6, device=device)
        coord = torch.randn(*mask.shape[:2], 3, device=device)
    else:
        lat, uniform = initial
        coord = torch.special.ndtri(uniform.clamp(torch.finfo(uniform.dtype).eps, 1 - torch.finfo(uniform.dtype).eps))
    progress = torch.linspace(0, 1, steps + 1, device=device)
    def sigmas(u):
        return flow.mobius_sigmas_from_progress(u, cfg.sigma_min, cfg.sigma_max, cfg.edm_rho,
                                        cfg.mobius_gamma_lattice, cfg.mobius_gamma_coord)
    nodes = sigmas(progress)
    base = flow.sigma_from_karras_progress(progress[:-1], cfg.sigma_min, cfg.sigma_max, cfg.edm_rho)
    gamma = min(cfg.s_churn / steps, 2 ** 0.5 - 1)
    churn = (base >= cfg.s_min) & (base <= cfg.s_max) & (base < cfg.sigma_max)
    raised = sigmas(flow.karras_progress_from_sigma(base * (1 + gamma), cfg.sigma_min, cfg.sigma_max, cfg.edm_rho))
    hats = torch.where(churn[:, None], torch.maximum(raised, nodes[:-1]), nodes[:-1])
    noise = (hats.square() - nodes[:-1].square()).clamp_min(0).sqrt() * cfg.s_noise
    scales = flow.build_aa_scales(nodes, cfg.sigma_min, cfg.sigma_max, cfg.mobius_gamma_lattice, cfg.mobius_gamma_coord,
                           aa_rho_coords=cfg.aa_rho_coords, aa_rho_lattice=cfg.aa_rho_lattice)
    lat = lat * nodes[0, 0]
    coord = flow.wrap_centered(coord * nodes[0, 1]) * mask
    schedule = torch.stack((hats[:, 0], hats[:, 1], nodes[1:, 0], nodes[1:, 1], noise[:, 0], noise[:, 1],
                            scales["lattice"], scales["coords"]), 1).tolist()
    condition = dict(condition)
    memory = condition["memory"]
    with torch.autocast("cuda", dtype=memory.dtype, enabled=memory.dtype == torch.bfloat16):
        for i, block in enumerate(model.blocks):
            if block.read_spectrum:
                condition[f"atom_memory_{i}"] = block.spectrum_memory(memory)
    replay = partial(model.sampling_velocity, refresh_condition=False)

    def estimate(velocity, l, f, node):
        return model.estimate(velocity, l, f, node[:2].expand(len(l), -1), condition)

    for i, (sl, sf, nl, nf, yl, yf, al, af) in enumerate(schedule):
        if yl or yf:
            lat = lat + yl * torch.randn_like(lat)
            coord = (coord + yf * torch.randn_like(coord)) * mask
        l1, f1 = estimate(model.sampling_velocity if i == 0 else replay, lat, coord, hats[i])
        vl, vf = (lat - l1) / sl, flow.wrap_centered(coord - f1) / sf
        lp = lat + (nl - sl) * al * vl
        fp = flow.wrap_centered(coord + (nf - sf) * af * vf) * mask
        l2, f2 = estimate(replay, lp, fp, nodes[i + 1])
        vl2, vf2 = (lp - l2) / nl, flow.wrap_centered(fp - f2) / nf
        lat = lat + (nl - sl) * 0.5 * al * (vl + vl2)
        coord = flow.wrap_centered(coord + (nf - sf) * 0.5 * af * (vf + vf2)) * mask
    lat = model.sanitize_cell_from_latent(lat - nl * vl2)
    frac = (flow.wrap_centered(coord - nf * vf2) + 0.5).remainder(1) * mask
    return lat, frac
