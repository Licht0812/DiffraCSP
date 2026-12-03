"""VE-EDM Dual-Stream MMDiT with:
- 89 elements + Ghost (90x12 Subatomic PCA codebook, unit L2-norm)
- Three lattice axes, within-crystal element co-occurrence and composition-conditioned volume
- Asynchronous Mobius 3-channel noise conditioning (sigma_lat, sigma_coord, sigma_type)
- Noise-gated soft coordination, three-body bond angles, and optional 3D Gaussian overlap
- Per-block independent AdaLN-Zero + smooth cross-attention pooling + direct linear output heads
"""
from __future__ import annotations

from itertools import product
import math

import torch
import torch.nn.functional as F
from torch import nn

from ..src.attention import geometry_attention
from ..src.chemistry import subatomic_token_table
from ..src.geometry import lattice_geometry, periodic_features, smat, svec
from ..src.model import Modality

torch._dynamo.config.recompile_limit = 1024
torch._dynamo.config.accumulated_recompile_limit = 4096

_COMPILE_OPTS = {"emulate_precision_casts": True, "max_fusion_size": 32, "online_softmax": False}
_SOFTPLUS_INV_ONE = math.log(math.expm1(1.0))


def sigma_to_c_noise(sigma: torch.Tensor) -> torch.Tensor:
    return 0.25 * sigma.float().clamp_min(1e-12).log()


def edm_coefficients(sigma: torch.Tensor, sigma_data: float):
    sd2 = float(sigma_data) ** 2
    sig2 = sigma.float().square()
    denom = (sig2 + sd2).sqrt()
    return sd2 / (sig2 + sd2), (sigma.float() * float(sigma_data)) / denom, 1.0 / denom


class NoiseEmbedding(nn.Module):
    """Sinusoidal noise-conditioning embedder for (c_noise_lat, c_noise_coord, c_noise_type)."""

    def __init__(self, width: int, freq_dim: int = 128):
        super().__init__()
        half = freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(1, half))
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(3 * freq_dim, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, c_noise_3: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        args = c_noise_3.float()[..., None] * self.freqs[None, None, :]
        feats = torch.cat((args.cos(), args.sin()), dim=-1).flatten(-2).to(dtype)
        return self.mlp(feats)


class FourierCoordEmbedder(nn.Module):
    """Deterministic multi-frequency periodic coordinate embedder."""

    def __init__(self, atom_width: int, n_freqs: int = 32):
        super().__init__()
        self.register_buffer("freqs", torch.arange(1, int(n_freqs) + 1, dtype=torch.float32), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(6 * int(n_freqs), atom_width), nn.SiLU(), nn.Linear(atom_width, atom_width))

    def forward(self, frac: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        angles = (2.0 * math.pi) * frac.float()[..., None] * self.freqs[None, None, None, :]
        return self.mlp(torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(-2).to(dtype))


class LatticeAxisEmbedding(nn.Module):
    """Lift each basis vector by a shared Cl(3,0) right product."""

    def __init__(self, width: int):
        super().__init__()
        channels = (width + 7) // 8
        self.multivector = nn.Parameter(torch.empty(channels, 8))
        self.axis_identity = nn.Parameter(torch.empty(3, width))
        nn.init.normal_(self.multivector, std=3 ** -0.5)
        nn.init.normal_(self.axis_identity, std=width ** -0.5)
        self.project = nn.Sequential(nn.Linear(8 * channels + 3, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, metric, cell_in):
        # The triangular Cholesky basis fixes the frame even for repeated metric eigenvalues.
        basis = torch.linalg.cholesky_ex(metric, check_errors=False).L.float()
        vector = basis[:, :, None, :]
        scalar, weight, dual, pseudoscalar = self.multivector.float().split((1, 3, 3, 1), dim=-1)
        # Blades are ordered as (1, e1,e2,e3, e23,e31,e12, e123).
        blades = torch.cat((
            (vector * weight).sum(-1, keepdim=True),
            scalar * vector - torch.linalg.cross(vector, dual[None, None]),
            torch.linalg.cross(vector, weight[None, None]) + pseudoscalar * vector,
            (vector * dual).sum(-1, keepdim=True),
        ), dim=-1)
        rows = torch.cat((blades.flatten(-2), smat(cell_in.float())), dim=-1)
        return self.project(rows.to(cell_in.dtype)) + self.axis_identity.to(cell_in.dtype)


class PeriodicGaussianSplatting(nn.Module):
    """Analytical O(3)-invariant periodic 3D Gaussian Splatting overlap & site-density module (on/off)."""

    def __init__(self, element_width: int, channels: int = 16, ani_channels: int = 4):
        super().__init__()
        self.channels = int(channels)
        self.ani_channels = min(int(ani_channels), self.channels // 2)
        self.iso_channels = self.channels - self.ani_channels
        total_raw = self.channels + self.ani_channels

        offsets = torch.tensor(list(product((-1.0, 0.0, 1.0), repeat=3)), dtype=torch.float32)
        not_center = torch.ones((1, 1, 1, 27), dtype=torch.bool)
        not_center[..., 13] = False
        self.register_buffer("pbc_offsets", offsets.view(1, 1, 1, 27, 3), persistent=False)
        self.register_buffer("not_center_img", not_center, persistent=False)
        init_radii = torch.linspace(0.45, 2.60, self.channels)
        init_bias = (init_radii - 0.35).clamp_min(0.05).expm1().log()
        self.base_radius_bias = nn.Parameter(init_bias)

        self.atom_gs_proj = nn.Linear(element_width, total_raw)
        self.sigma_gs_proj = nn.Linear(1, total_raw)
        self.ani_gate_alpha_raw = nn.Parameter(torch.tensor(_SOFTPLUS_INV_ONE))
        self.ani_gate_beta = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        elem_in: torch.Tensor,
        frac_in: torch.Tensor,
        metric: torch.Tensor,
        site_q2: torch.Tensor,
        c_noise_geo: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, m_slots, _ = frac_in.shape
        valid_f = valid.float()
        pair_valid = valid[:, :, None] & valid[:, None, :]

        raw = self.atom_gs_proj(elem_in.float()) + self.sigma_gs_proj(c_noise_geo.float()[:, None])[:, None, :]
        s_atom = (0.35 + F.softplus(raw[..., : self.channels] + self.base_radius_bias)).clamp_max(6.0)

        g_ani = torch.sigmoid(-F.softplus(self.ani_gate_alpha_raw) * c_noise_geo.float() + self.ani_gate_beta)
        eta_atom = g_ani[:, None, None] * F.softplus(raw[..., self.channels :]).clamp_max(4.0)

        df = frac_in.float()[:, :, None, :] - frac_in.float()[:, None, :, :]
        df = df - torch.round(df)
        g_f = metric.float()
        du = df[..., None, :] + self.pbc_offsets
        du_g = torch.bmm(du.reshape(bsz, -1, 3), g_f).reshape_as(du)
        r2 = (du * du_g).sum(dim=-1).clamp_min(0.0)

        off_diag = ~torch.eye(m_slots, device=frac_in.device, dtype=torch.bool)[None, :, :, None]
        valid_img = (pair_valid[..., None] & (off_diag | self.not_center_img)).float()

        si_iso = s_atom[:, :, None, : self.iso_channels]
        sj_iso = s_atom[:, None, :, : self.iso_channels]
        var_iso = si_iso.square() + sj_iso.square()
        norm_iso = ((2.0 * si_iso * sj_iso) / var_iso).pow(1.5)
        ov_iso = norm_iso * (torch.exp(-0.5 * r2[..., None] / var_iso[..., None, :]) * valid_img[..., None]).sum(dim=-2)

        q_frac = smat(site_q2.float())
        tr = (q_frac * g_f[:, None, :, :]).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        q_norm = q_frac / tr

        u_hat_g = du_g * torch.rsqrt(r2 + 0.25)[..., None]
        ug_flat_i = u_hat_g.reshape(bsz, m_slots, m_slots * 27, 3)
        proj_i = (torch.matmul(ug_flat_i, q_norm) * ug_flat_i).sum(dim=-1).reshape(bsz, m_slots, m_slots, 27).clamp_min(0.0)
        # Reversing a pair and its image negates u, leaving the quadratic form uᵀ Q u unchanged.
        proj_j = proj_i.transpose(1, 2).flip((-1,))

        si_a = s_atom[:, :, None, None, self.iso_channels :]
        sj_a = s_atom[:, None, :, None, self.iso_channels :]
        var_ani = si_a.square() * (1.0 + eta_atom[:, :, None, None, :] * proj_i[..., None]) + sj_a.square() * (
            1.0 + eta_atom[:, None, :, None, :] * proj_j[..., None]
        )
        norm_ani = ((2.0 * si_a * sj_a) / (si_a.square() + sj_a.square())).pow(1.5)
        ov_ani = (norm_ani * torch.exp(-0.5 * r2[..., None] / var_ani) * valid_img[..., None]).sum(dim=-2)
        gs_pair = torch.cat((ov_iso, ov_ani), dim=-1)

        gs_node = (gs_pair * valid_f[:, None, :, None]).sum(dim=2).log1p()
        return gs_pair, gs_node


@torch.compile(fullgraph=True, dynamic=False, options=_COMPILE_OPTS)
def fused_ghost_stem(model, *args):
    return model._ghost_stem(*args)


def _ghost_block(block, *args, atom_memory=None, site_index=None):
    return block(*args, atom_memory=atom_memory, site_index=site_index)


compiled_block = torch.compile(_ghost_block, fullgraph=True, dynamic=False, options=_COMPILE_OPTS)
compiled_packed_block = torch.compile(_ghost_block, fullgraph=True, options=_COMPILE_OPTS)


@torch.compile(fullgraph=True, dynamic=False, options=_COMPILE_OPTS)
def fused_ghost_tail(model, *args):
    return model._ghost_tail(*args)


class GhostMMDiTBlock(nn.Module):
    """Dual-stream MMDiT block with AdaLN-Zero and noise-gated pair and site features."""

    def __init__(
        self,
        width: int,
        heads: int,
        atom_width: int,
        atom_heads: int,
        atom_mlp_ratio: int,
        pair_width: int,
        depth: int,
        pool_width: int = 64,
        read_spectrum: bool = False,
        coarse_mlp_ratio: int = 3,
        lattice_axes: bool = False,
    ):
        super().__init__()
        self.heads = int(heads)
        self.atom_heads = int(atom_heads)
        self.read_spectrum = bool(read_spectrum)
        self.lattice_axes = lattice_axes
        self.pair_width = int(pair_width)
        self.pair_scale = float(max(1, depth)) ** -0.5

        self.crystal = Modality(width, coarse_mlp_ratio)
        self.atom = Modality(atom_width, atom_mlp_ratio)

        self.crystal_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 6))
        self.atom_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, atom_width * 6))
        nn.init.zeros_(self.crystal_modulation[-1].weight)
        nn.init.zeros_(self.crystal_modulation[-1].bias)
        nn.init.zeros_(self.atom_modulation[-1].weight)
        nn.init.zeros_(self.atom_modulation[-1].bias)

        self.pool_query = nn.Linear(width, pool_width, bias=False)
        self.pool_key = nn.Linear(atom_width, pool_width, bias=False)
        self.pool_value = nn.Linear(atom_width, width, bias=False)
        self.unpool = nn.Linear(width, atom_width * 2)

        gem_channels = heads + atom_heads
        self.pair_norm = nn.LayerNorm(pair_width, eps=1e-6)
        self.pair_nodes = nn.Linear(atom_width, pair_width * 2, bias=False)
        self.pair_update = nn.Linear(pair_width, pair_width, bias=False)
        self.pair_out_norm = nn.LayerNorm(pair_width, eps=1e-6)
        self.pair_bias = nn.Linear(pair_width, gem_channels, bias=False)
        self.edge_value = nn.Linear(pair_width * atom_heads, atom_width, bias=False)
        self.site_scale = nn.Parameter(torch.full((atom_width,), self.pair_scale))

        self.gate_alpha_raw = nn.Parameter(torch.full((gem_channels,), _SOFTPLUS_INV_ONE))
        self.gate_beta = nn.Parameter(torch.zeros(gem_channels))

        if self.read_spectrum:
            self.spectrum_key = nn.Linear(width, atom_width, bias=False)
            self.spectrum_value = nn.Linear(width, atom_width, bias=False)

    def spectrum_memory(self, memory):
        keys, values = memory.unbind(1)
        batch, _, slots, _ = keys.shape
        keys = self.spectrum_key(keys.transpose(1, 2).flatten(2)).reshape(batch, slots, self.atom_heads, -1).transpose(1, 2)
        values = self.spectrum_value(values.transpose(1, 2).flatten(2)).reshape(batch, slots, self.atom_heads, -1).transpose(1, 2)
        return torch.stack((keys, values), 1)

    def noise_gates(self, c_noise_geo: torch.Tensor):
        slope = F.softplus(self.gate_alpha_raw.float())
        g_all = torch.sigmoid(-slope[None, :] * c_noise_geo.float()[:, None] + self.gate_beta.float()[None, :])
        return g_all[:, : self.heads], g_all[:, self.heads :]

    def pool(self, crystal, norm_atoms, gate, coarse_pair_bias, valid):
        query = self.pool_query(self.crystal.norm1(crystal.float()).to(norm_atoms.dtype))
        key = self.pool_key(norm_atoms)
        scores = ((query @ key.transpose(-1, -2)) * (query.shape[-1] ** -0.5)).float()
        weights = scores.masked_fill(~valid[:, None, :], -1e9).softmax(dim=-1)
        pooled = (weights @ norm_atoms.float()).to(crystal.dtype)
        crystal = crystal + gate[:, None] * self.pool_value(pooled)
        assign = weights[:, None] if self.lattice_axes else weights[:, None, :-1, :]
        coarse_bias = (assign @ coarse_pair_bias.permute(0, 3, 1, 2)) @ assign.transpose(-1, -2)
        return crystal, coarse_bias if self.lattice_axes else F.pad(coarse_bias, (0, 1, 0, 1))

    def forward(self, memory, crystal, atoms, h_pair, site_geo, pair_mask, modulation, c_noise_geo, valid,
                atom_memory=None, site_index=None):
        crystal_mod = self.crystal_modulation(modulation).chunk(6, -1)
        atom_mod = self.atom_modulation(modulation).chunk(6, -1)
        g_coarse, g_atom = self.noise_gates(c_noise_geo)
        g_bar_a = g_atom.mean(dim=-1)

        norm_atoms = self.atom.norm1(atoms.float()).to(atoms.dtype)
        p_src, p_dst = self.pair_nodes(norm_atoms).chunk(2, dim=-1)
        p_in = self.pair_norm(h_pair.float()).to(atoms.dtype)
        h_pair = h_pair + (self.pair_scale * pair_mask) * self.pair_update(F.silu(p_in + p_src[:, :, None, :] + p_dst[:, None, :, :]))
        h_pair_normed = self.pair_out_norm(h_pair.float()).to(atoms.dtype) * pair_mask

        c_pair_b, a_pair_b = self.pair_bias(h_pair_normed).float().split((self.heads, self.atom_heads), dim=-1)
        crystal, crystal_bias = self.pool(crystal, norm_atoms, crystal_mod[2], c_pair_b * g_coarse[:, None, None, :], valid)

        c_qkv, c_mod = self.crystal.prepare(crystal, crystal_mod, self.heads)
        c_q, c_k, c_v = c_qkv.unbind(0)
        spectra = memory.shape[-2]
        if spectra == 0:
            c_scores = torch.matmul(c_q, c_k.transpose(-1, -2)).float() * (c_q.shape[-1] ** -0.5) + crystal_bias
            attended_c = torch.matmul(c_scores.softmax(dim=-1).to(c_v.dtype), c_v)
        else:
            coarse_bias_perm = crystal_bias.permute(0, 2, 3, 1).contiguous()
            empty_c = memory.new_empty(len(crystal), crystal.shape[1], spectra + crystal.shape[1], 0)
            attended_c, _, _ = geometry_attention(c_q, c_k, c_v, coarse_bias_perm, empty_c, None, None, memory)
        crystal = self.crystal.finish(crystal, attended_c.transpose(1, 2).flatten(2).to(crystal.dtype), c_mod)

        a_qkv, a_mod = self.atom.prepare(atoms, atom_mod, self.atom_heads, site_index=site_index)
        a_q, a_k, a_v = a_qkv.unbind(0)
        ctx_k, ctx_v = (
            self.unpool(crystal)
            .reshape(len(crystal), crystal.shape[1], 2, self.atom_heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if self.read_spectrum and atom_memory is None:
            atom_memory = self.spectrum_memory(memory)
        if atom_memory is None:
            u_scores = torch.matmul(a_q, ctx_k.transpose(-1, -2)).float() * (a_q.shape[-1] ** -0.5)
            cross = torch.matmul(u_scores.softmax(dim=-1).to(ctx_v.dtype), ctx_v)
        else:
            zero_cross = memory.new_zeros(len(crystal), atoms.shape[1], ctx_k.shape[-2], self.atom_heads, dtype=torch.float32)
            empty_u = memory.new_empty(len(crystal), atoms.shape[1], ctx_k.shape[-2], 0)
            cross, _, _ = geometry_attention(a_q, ctx_k, ctx_v, zero_cross, empty_u, None, None, atom_memory)

        geo_bias = g_atom[:, :, None, None] * a_pair_b.permute(0, 3, 1, 2)
        logits = torch.matmul(a_q, a_k.transpose(-1, -2)).float() * (a_q.shape[-1] ** -0.5) + geo_bias
        attn = logits.masked_fill(~valid[:, None, None, :], -1e9).softmax(dim=-1)

        batch_n, m_slots = atoms.shape[:2]
        atom_att = torch.matmul(attn.to(a_v.dtype), a_v)
        attn_bm = attn.permute(0, 2, 1, 3).reshape(batch_n * m_slots, self.atom_heads, m_slots).to(h_pair_normed.dtype)
        edge_agg = torch.bmm(attn_bm, h_pair_normed.reshape(batch_n * m_slots, m_slots, self.pair_width)).reshape(
            batch_n, m_slots, self.atom_heads * self.pair_width
        )
        gated_geo = (self.edge_value(edge_agg) + site_geo * self.site_scale.to(atoms.dtype)) * g_bar_a[:, None, None].to(atoms.dtype)

        valid_mask = valid[..., None].to(atoms.dtype)
        merged = ((atom_att + cross).transpose(1, 2).flatten(2).to(atoms.dtype) + gated_geo) * valid_mask
        atoms = self.atom.finish(atoms, merged, a_mod, site_index=site_index) * valid_mask
        return crystal, atoms, h_pair


class MirageCrystalFlow(nn.Module):
    """VE-EDM Dual-Stream MMDiT with Mobius Asynchronous Schedule, Gated Soft-CN/Angles, and Optional 3DGS Switch."""

    def __init__(
        self,
        width: int,
        depth: int,
        heads: int,
        cutoff: float,
        geometry_width: int,
        radial_basis_count: int,
        spectrum_width: int,
        coarse_tokens: int | None = None,
        atom_width: int = 512,
        atom_heads: int = 8,
        atom_mlp_ratio: int = 3,
        graph: dict | None = None,
        *,
        element_types,
        max_atoms: int = 20,
        element_width: int = 12,
        subatomic_use_scalars: bool = False,
        embed_abs_coords: bool = True,
        coord_fourier_freqs: int = 32,
        use_gaussian_splatting: bool = True,
        gaussian_splat_channels: int = 16,
        coarse_mlp_ratio: int = 3,
        sigma_data_type: float = 0.30,
        sigma_data_coord: float = 0.30,
        sigma_data_lattice: float = 0.30,
        geometry_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        graph = graph or {"pair_width": 64}
        self.width = int(width)
        self.atom_width = int(atom_width)
        self.cutoff = float(cutoff)
        self.radial_basis_count = int(radial_basis_count)
        self.heads = int(heads)
        self.atom_heads = int(atom_heads)
        self.spectrum_slots = 0
        self.sampling_graphs = {}
        self.sun_evaluator = None

        self.max_atoms = int(max_atoms)
        self.element_width = int(element_width)
        self.num_elements = len(element_types)
        self.sigma_data_type = float(sigma_data_type)
        self.sigma_data_coord = float(sigma_data_coord)
        self.sigma_data_lattice = float(sigma_data_lattice)
        self.geometry_dtype = geometry_dtype

        pair_width = int(graph["pair_width"])
        gs_ch = int(gaussian_splat_channels) if use_gaussian_splatting else 0

        if spectrum_width:
            self.spectrum = nn.Sequential(nn.RMSNorm(spectrum_width, eps=1e-6), nn.Linear(spectrum_width, width))
            self.spectrum_kv = nn.Linear(width, width * 2, bias=False)
        else:
            self.spectrum = None
            self.spectrum_kv = None

        codebook = subatomic_token_table(element_types, pca_dim=self.element_width,
                                      use_scalars=bool(subatomic_use_scalars), dtype=geometry_dtype)

        self.lattice_axes = coarse_tokens is None
        if self.lattice_axes:
            self.cell = LatticeAxisEmbedding(width)
            ids = torch.arange(self.num_elements)
            row = torch.maximum(ids[:, None], ids[None, :])
            col = torch.minimum(ids[:, None], ids[None, :])
            index = row * (row + 1) // 2 + col
            self.register_buffer("cooccurrence_index", index, persistent=False)
            self.element_cooccurrence = nn.Parameter(torch.zeros(self.num_elements * (self.num_elements + 1) // 2))
        else:
            self.coarse_tokens = nn.Parameter(torch.empty(coarse_tokens, width))
            nn.init.normal_(self.coarse_tokens, std=width ** -0.5)
            self.cell = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width))
        self.time = NoiseEmbedding(width)
        self.species = nn.Sequential(nn.Linear(self.element_width, atom_width), nn.SiLU(), nn.Linear(atom_width, atom_width))
        self.coord_embed = FourierCoordEmbedder(atom_width, n_freqs=int(coord_fourier_freqs)) if embed_abs_coords else None
        self.gs_splat = PeriodicGaussianSplatting(self.element_width, channels=gs_ch) if use_gaussian_splatting else None

        self.sk_base = nn.Linear(self.element_width, pair_width * 2, bias=False)
        # Pairwise features: b0 (R) + b1 (3R) + s2 (6) + l=1 cos(theta) (R) + l=2 cos^2(theta) (1) [+ 3DGS overlap (gs_ch)]
        geo_in_dim = 5 * self.radial_basis_count + 7 + gs_ch
        self.pair_geo_mlp = nn.Sequential(nn.Linear(geo_in_dim, pair_width * 2), nn.SiLU(), nn.Linear(pair_width * 2, pair_width))

        # Site features: shell soft-CN (R) + total log-CN (1) + l=1 dipole norm (R) + l=2 quadrupole aniso (1) [+ 3DGS density (gs_ch)]
        site_in_dim = 2 * self.radial_basis_count + 2 + gs_ch
        self.site_geo_mlp = nn.Sequential(nn.Linear(site_in_dim, atom_width), nn.SiLU(), nn.Linear(atom_width, atom_width))

        atom_spec_layers = set(graph.get("atom_spectrum_layers", ()))
        self.blocks = nn.ModuleList(
            [
                GhostMMDiTBlock(
                    width=width,
                    heads=heads,
                    atom_width=atom_width,
                    atom_heads=atom_heads,
                    atom_mlp_ratio=atom_mlp_ratio,
                    pair_width=pair_width,
                    depth=max(1, depth),
                    pool_width=int(geometry_width),
                    read_spectrum=(layer + 1 in atom_spec_layers),
                    coarse_mlp_ratio=coarse_mlp_ratio,
                    lattice_axes=self.lattice_axes,
                )
                for layer in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.atom_norm = nn.LayerNorm(atom_width, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 2))
        self.atom_final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, atom_width * 2))

        self.coordinate_head = nn.Linear(atom_width, 3)
        self.cell_head = nn.Linear(width, 3 if self.lattice_axes else 6)
        self.element_head = nn.Linear(atom_width, self.element_width)
        if self.lattice_axes:
            self.log_volume_head = nn.Linear(width + self.num_elements, 1)
            nn.init.zeros_(self.log_volume_head.weight)
            nn.init.zeros_(self.log_volume_head.bias)

        for layer in (
            self.final_modulation[-1],
            self.atom_final_modulation[-1],
            self.coordinate_head,
            self.cell_head,
            self.element_head,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

        self.register_buffer("element_types", torch.tensor(element_types, dtype=torch.long))
        self.register_buffer("codebook", codebook)

        z_to_idx = torch.zeros(119, dtype=torch.long)
        z_to_idx[self.element_types] = torch.arange(1, self.num_elements + 1, dtype=torch.long)
        self.register_buffer("z_to_idx", z_to_idx)

        init_counts = torch.zeros(self.max_atoms + 1, dtype=torch.float32)
        init_counts[1:] = 1.0 / float(max(1, self.max_atoms))
        self.register_buffer("count_probabilities", init_counts)
        self.register_buffer("cell_mean", torch.zeros(6, dtype=torch.float32))
        self.register_buffer("cell_std", torch.ones(6, dtype=torch.float32))

    def set_count_prior(self, species):
        sp = torch.as_tensor(species, dtype=torch.long)
        real_counts = sp.ne(0).sum(dim=1).clamp(min=1, max=self.max_atoms).cpu()
        hist = torch.bincount(real_counts, minlength=self.max_atoms + 1)[: self.max_atoms + 1].float()
        hist[0] = 0.0
        self.count_probabilities.copy_((hist / hist.sum().clamp_min(1.0)).to(self.count_probabilities.device))

    def sanitize_cell_from_latent(self, lat_latent: torch.Tensor, clamp_bound: float = 5.0) -> torch.Tensor:
        inv_sd = 1.0 / max(self.sigma_data_lattice, 1e-6)
        return torch.nan_to_num(lat_latent.float() * inv_sd, nan=0.0, posinf=clamp_bound, neginf=-clamp_bound).clamp(
            -clamp_bound, clamp_bound
        )

    def decode_lattice(self, lat_latent: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=lat_latent.device.type, enabled=False):
            counts_l = counts.to(device=lat_latent.device, dtype=torch.long).clamp_min(1)
            cell_safe = self.sanitize_cell_from_latent(lat_latent)
            return lattice_geometry(cell_safe, counts_l, self.cell_mean, self.cell_std, self.geometry_dtype)[0]

    def encode_elements(self, species: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.codebook[self.z_to_idx[species * valid.long()]]

    def cooccurring_elements(self, elements, sigma, valid):
        with torch.autocast(device_type=elements.device.type, enabled=False):
            prototypes = self.codebook[1:].float()
            distance = (elements.float()[:, :, None] - prototypes).square().sum(-1)
            gap = distance.amin(-1, keepdim=True) - distance
            variance = sigma.float()[:, None, None].square()
            # At zero noise only nearest prototypes have nonzero likelihood.
            noiseless = variance == 0
            scores = gap / (2 * torch.where(noiseless, 1.0, variance))
            scores = scores.masked_fill(noiseless & (gap < 0), -torch.inf)
            local = scores.softmax(-1)
            mask = valid[..., None].float()
            count = mask.sum(1, keepdim=True)
            other = ((local * mask).sum(1, keepdim=True) - local) / (count - 1).clamp_min(1)
            coupling = self.element_cooccurrence[self.cooccurrence_index]
            joint = (scores + F.linear(other, coupling)).softmax(-1)
            corrected = (elements.float() + (joint - local) @ prototypes) * mask
            composition = (joint * mask).sum(1) / count[:, 0]
            return corrected, composition

    def build_condition(self, valid):
        batch_size = len(valid)
        device = valid.device
        dtype = torch.get_autocast_dtype("cuda") if device.type == "cuda" and torch.is_autocast_enabled("cuda") else torch.float32
        memory = torch.zeros(batch_size, 2, self.heads, self.spectrum_slots, self.width // self.heads,
                             device=device, dtype=dtype)
        spectrum = torch.zeros(batch_size, self.width, device=device, dtype=dtype)
        return {"valid": valid, "spectrum": spectrum, "memory": memory}

    @staticmethod
    def normalize_sigma3(sigma: torch.Tensor) -> torch.Tensor:
        """Normalize sigma into (B, 3) ordered as (sigma_lat, sigma_coord, sigma_type)."""
        if sigma.ndim == 1:
            return sigma.float()[:, None].expand(-1, 3).contiguous()
        return sigma.float()

    def geometry(self, lat_latent, frac_in, condition):
        valid = condition["valid"]
        with torch.autocast(device_type=frac_in.device.type, enabled=False):
            counts = valid.sum(dim=1).clamp_min(1)
            cell_safe = self.sanitize_cell_from_latent(lat_latent)
            lattice, metric, inverse, _, _ = lattice_geometry(cell_safe, counts, self.cell_mean, self.cell_std, self.geometry_dtype)
            features, _, _, angular = periodic_features(
                frac_in.float(),
                lattice,
                metric,
                inverse,
                valid,
                self.cutoff,
                self.radial_basis_count,
                condition["memory"].dtype,
                False,
                mirror=True,
                unit_angular=True,
                bloch_c2=True,
            )
        return features, angular, metric

    def _ghost_stem(self, lat_latent, frac_in, sigma_3, valid, elements, memory, spec_cond, features, angular, metric):
        dtype = memory.dtype
        valid_f = valid.float()
        valid_col = valid_f[..., None]

        sig_lat, sig_coord, sig_type = sigma_3.unbind(-1)
        c_noise_3 = sigma_to_c_noise(sigma_3)
        # Effective geometric noise level governing both fractional coords and unit cell metric
        c_noise_geo = 0.5 * (c_noise_3[:, 0] + c_noise_3[:, 1])

        _, _, c_in_e = edm_coefficients(sig_type, self.sigma_data_type)
        _, _, c_in_y = edm_coefficients(sig_lat, self.sigma_data_lattice)

        composition = None
        if self.lattice_axes:
            elements, composition = self.cooccurring_elements(elements, sig_type, valid)
        elem_in = (elements.float() * c_in_e[:, None, None] * valid_col).to(dtype)
        cell_in = (lat_latent.float() * c_in_y[:, None]).to(dtype)

        atom_sum = self.species(elem_in)
        if self.coord_embed is not None:
            atom_sum = atom_sum + self.coord_embed(frac_in, dtype)
        atoms = atom_sum * valid_col.to(dtype)

        # Coordination shells and O(3)-invariant three-body angles.
        b0 = features[..., : self.radial_basis_count].float()
        b1 = features[..., self.radial_basis_count :].float().unflatten(-1, (self.radial_basis_count, 3))
        s2 = angular[..., 4:10].float()

        w_k = valid_f[:, None, :]
        shell_cn = (b0 * w_k[..., None]).sum(dim=2)
        total_cn = shell_cn.sum(dim=-1)
        inv_cn = (1.0 + total_cn).reciprocal()

        g_f = metric.float()
        site_d1 = (b1 * w_k[..., None, None]).sum(dim=2) * inv_cn[:, :, None, None]
        site_d1_dual = torch.matmul(site_d1, g_f[:, None, :, :])
        node_angle_inv = (site_d1 * site_d1_dual).sum(dim=-1)
        pair_angle_cos = (b1 * (site_d1_dual[:, :, None] - site_d1_dual[:, None, :])).sum(dim=-1)

        site_q2 = (s2 * w_k[..., None]).sum(dim=2) * inv_cn[:, :, None]
        q2_dual = svec(torch.matmul(torch.matmul(g_f[:, None], smat(site_q2)), g_f[:, None]))
        q2_trace = (site_q2 * svec(g_f)[:, None, :]).sum(dim=-1, keepdim=True)
        node_q2_aniso = ((site_q2 * q2_dual).sum(dim=-1, keepdim=True) - (q2_trace.square() / 3.0)).clamp_min(0.0)
        pair_q2_cos2 = (s2 * (q2_dual[:, :, None] + q2_dual[:, None, :])).sum(dim=-1, keepdim=True)

        if self.gs_splat is not None:
            gs_pair, gs_node = self.gs_splat(elem_in, frac_in, metric, site_q2, c_noise_geo, valid)
            geo_pair_in = torch.cat((features.float(), s2, pair_angle_cos, pair_q2_cos2, gs_pair), dim=-1).to(dtype)
            site_geo_in = torch.cat((shell_cn.log1p(), total_cn.log1p()[..., None], node_angle_inv, node_q2_aniso, gs_node), dim=-1).to(dtype)
        else:
            geo_pair_in = torch.cat((features.float(), s2, pair_angle_cos, pair_q2_cos2), dim=-1).to(dtype)
            site_geo_in = torch.cat((shell_cn.log1p(), total_cn.log1p()[..., None], node_angle_inv, node_q2_aniso), dim=-1).to(dtype)

        geo_emb = self.pair_geo_mlp(geo_pair_in)
        site_geo = self.site_geo_mlp(site_geo_in) * valid_col.to(dtype)

        pair_mask = (valid[:, :, None] & valid[:, None, :])[..., None].to(dtype)
        base_l, base_r = self.sk_base(elem_in).chunk(2, dim=-1)
        h_pair = pair_mask * (base_l[:, :, None] + base_r[:, None, :] + geo_emb)

        modulation = self.time(c_noise_3, dtype)
        if self.lattice_axes:
            crystal = self.cell(metric, cell_in)
            if spec_cond is not None:
                crystal = crystal + spec_cond.to(dtype)[:, None]
        else:
            coarse = self.coarse_tokens.to(dtype)[None].expand(len(lat_latent), -1, -1)
            cell_tok = (self.cell(cell_in) + (0.0 if spec_cond is None else spec_cond.to(dtype)))[:, None, :]
            crystal = torch.cat((coarse, cell_tok), dim=1)
        return crystal, atoms, h_pair, site_geo, pair_mask, c_noise_geo, modulation, composition

    def _ghost_tail(self, crystal, atoms, modulation, valid, composition):
        shift, scale = self.final_modulation(modulation).chunk(2, -1)
        crystal_f = self.norm(crystal.float()) * (1.0 + scale.float()[:, None]) + shift.float()[:, None]
        shift_a, scale_a = self.atom_final_modulation(modulation).chunk(2, -1)
        atoms_f = self.atom_norm(atoms.float()) * (1.0 + scale_a.float()[:, None]) + shift_a.float()[:, None]

        out_dtype = crystal.dtype
        atoms_d = atoms_f.to(out_dtype)
        valid_col = valid.float()[..., None]

        if self.lattice_axes:
            rows = self.cell_head(crystal_f.to(out_dtype)).float()
            symmetric = svec((rows + rows.mT) * 0.5)
            diagonal = symmetric[:, :3]
            context = torch.cat((crystal_f.mean(1), composition), dim=-1)
            log_volume = self.log_volume_head(context.to(out_dtype)).float()
            # In physical log-metric units, half the trace equals log(V/N).
            diagonal = diagonal - diagonal.mean(-1, keepdim=True) + (2.0 / 3) * log_volume
            residual = torch.cat((diagonal, symmetric[:, 3:]), dim=-1)
            r_cell = residual * self.sigma_data_lattice / self.cell_std
        else:
            r_cell = self.cell_head(crystal_f[:, -1].to(out_dtype)).float()
        r_coord = self.coordinate_head(atoms_d).float() * valid_col
        r_elem = self.element_head(atoms_d).float() * valid_col
        return r_cell, r_coord, r_elem

    def precondition_outputs(self, lat_noisy, frac_c_noisy, elem_noisy, sigma, r_cell, r_coord, r_elem, valid: torch.Tensor):
        sigma_3 = self.normalize_sigma3(sigma)
        sig_lat, sig_coord, sig_type = sigma_3.unbind(-1)
        c_skip_y, c_out_y, _ = edm_coefficients(sig_lat, self.sigma_data_lattice)
        c_skip_f, c_out_f, _ = edm_coefficients(sig_coord, self.sigma_data_coord)
        c_skip_e, c_out_e, _ = edm_coefficients(sig_type, self.sigma_data_type)

        mask = valid.float()[..., None]
        d_lat = c_skip_y[:, None] * lat_noisy.float() + c_out_y[:, None] * r_cell.float()
        # N+9 checkpoints learned the unwrapped EDM skip. Axis-token models use the denoiser's periodic image.
        frac_skip = frac_c_noisy.float()
        if self.lattice_axes:
            frac_skip = (frac_skip + 0.5).remainder(1.0) - 0.5
        d_frac_c = (c_skip_f[:, None, None] * frac_skip + c_out_f[:, None, None] * r_coord.float()) * mask
        d_elem = (c_skip_e[:, None, None] * elem_noisy.float() + c_out_e[:, None, None] * r_elem.float()) * mask
        return d_lat, d_frac_c, d_elem

    def denoise(self, lat_latent, frac_in, sigma_3, condition, geometry):
        features, angular, metric = geometry
        memory = condition["memory"]
        valid = condition["valid"]
        use_eager = not lat_latent.is_cuda

        stem_args = (
            lat_latent,
            frac_in,
            sigma_3,
            valid,
            condition["elements"],
            memory,
            condition.get("spectrum"),
            features,
            angular,
            metric,
        )
        crystal, atoms, h_pair, site_geo, pair_mask, c_noise_geo, modulation, composition = (
            self._ghost_stem(*stem_args) if use_eager else fused_ghost_stem(self, *stem_args)
        )

        site_index = condition.get("site_index")
        run_block = _ghost_block if use_eager else compiled_block
        if site_index is not None and not use_eager:
            torch._dynamo.mark_dynamic(site_index, 0)
            run_block = compiled_packed_block
        for index, block in enumerate(self.blocks):
            blk_args = (memory, crystal, atoms, h_pair, site_geo, pair_mask, modulation, c_noise_geo, valid)
            atom_mem = condition.get(f"atom_memory_{index}")
            crystal, atoms, h_pair = run_block(block, *blk_args, atom_memory=atom_mem, site_index=site_index)

        tail_args = (crystal, atoms, modulation, valid, composition)
        return self._ghost_tail(*tail_args) if use_eager else fused_ghost_tail(self, *tail_args)

    def forward(self, lat_latent, frac_in, sigma, condition, geometry=None):
        sigma_3 = self.normalize_sigma3(sigma)
        if geometry is None:
            geometry = self.geometry(lat_latent, frac_in, condition)
        with torch.autocast(
            device_type=lat_latent.device.type,
            dtype=torch.bfloat16,
            enabled=condition["memory"].dtype == torch.bfloat16,
        ):
            return self.denoise(lat_latent, frac_in, sigma_3, condition, geometry)

    @torch.no_grad()
    def sampling_velocity(self, lat_latent, frac_in, sigma, condition):
        sigma_3 = self.normalize_sigma3(sigma)
        condition = dict(condition)
        memory = condition["memory"]
        graph_key = (*frac_in.shape[:2], memory.shape[-2], memory.dtype, torch.get_float32_matmul_precision())
        with torch.autocast("cuda", dtype=memory.dtype, enabled=memory.dtype == torch.bfloat16):
            for i, block in enumerate(self.blocks):
                if block.read_spectrum:
                    condition[f"atom_memory_{i}"] = block.spectrum_memory(memory)
        if not self.sampling_graphs:
            self.sampling_pool = torch.cuda.graph_pool_handle()
            self.sampling_capture_stream = torch.cuda.Stream(device=lat_latent.device)
        if graph_key not in self.sampling_graphs:
            state = {
                "lat": lat_latent.clone(),
                "frac": frac_in.clone(),
                "sigma_3": sigma_3.clone(),
                "condition": {name: value.clone() for name, value in condition.items()},
            }

            def predict_velocity(geometry):
                with torch.autocast(
                    "cuda",
                    dtype=condition["memory"].dtype,
                    enabled=condition["memory"].dtype == torch.bfloat16,
                    cache_enabled=False,
                ):
                    return self.denoise(state["lat"], state["frac"], state["sigma_3"], state["condition"], geometry)

            stream = self.sampling_capture_stream
            current_stream = torch.cuda.current_stream(lat_latent.device)
            stream.wait_stream(current_stream)
            with torch.cuda.stream(stream):
                for _ in range(2):
                    predict_velocity(self.geometry(state["lat"], state["frac"], state["condition"]))
            current_stream.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.sampling_pool, stream=stream, capture_error_mode="thread_local"):
                output = predict_velocity(self.geometry(state["lat"], state["frac"], state["condition"]))
            self.sampling_graphs[graph_key] = graph, state, output
        graph, state, output = self.sampling_graphs[graph_key]
        state["lat"].copy_(lat_latent)
        state["frac"].copy_(frac_in)
        state["sigma_3"].copy_(sigma_3)
        for name, value in condition.items():
            state["condition"][name].copy_(value)
        graph.replay()
        return tuple(value.clone() for value in output)
