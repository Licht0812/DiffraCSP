"""Rotation-free lattice coordinates and periodic relative geometry."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


def svec(matrix):
    return torch.stack((matrix[..., 0, 0], matrix[..., 1, 1], matrix[..., 2, 2],
                        math.sqrt(2) * matrix[..., 0, 1],
                        math.sqrt(2) * matrix[..., 0, 2],
                        math.sqrt(2) * matrix[..., 1, 2]), -1)


def smat(vector):
    a, b, c, d, e, f = vector.unbind(-1)
    d, e, f = d / math.sqrt(2), e / math.sqrt(2), f / math.sqrt(2)
    return torch.stack((a, d, e, d, b, f, e, f, c), -1).reshape(*vector.shape[:-1], 3, 3)


def encode_lattice(lattice, count):
    # Lattice vectors are rows; the metric is invariant to Cartesian rotations.
    metric = lattice @ lattice.transpose(-1, -2) / count[..., None, None].pow(2 / 3)
    values, vectors = torch.linalg.eigh(metric)
    return svec((vectors * values.log().unsqueeze(-2)) @ vectors.transpose(-1, -2))


@triton.jit
def _jacobi_rotation(a, b, c, ab, ac, bc, va, vb, vc):
    tau = (b - a) / tl.where(ab == 0, 1., 2 * ab)
    sign = tl.where(tau >= 0, 1., -1.)
    tangent = tl.where(ab == 0, 0., sign / (tl.abs(tau) + libdevice.sqrt(1 + tau * tau)))
    cosine = 1 / libdevice.sqrt(1 + tangent * tangent)
    sine = tangent * cosine
    return (a - tangent * ab, b + tangent * ab, c, tl.full((), 0., a.dtype),
            cosine * ac - sine * bc, sine * ac + cosine * bc,
            cosine * va - sine * vb, sine * va + cosine * vb, vc)


@triton.jit
def _lattice_geometry(cell, count, mean, std, lattice, metric, inverse):
    row = tl.program_id(0)
    dtype: tl.constexpr = lattice.dtype.element_ty
    a = tl.load(cell + row * 6).to(dtype) * tl.load(std).to(dtype) + tl.load(mean).to(dtype)
    b = tl.load(cell + row * 6 + 1).to(dtype) * tl.load(std + 1).to(dtype) + tl.load(mean + 1).to(dtype)
    c = tl.load(cell + row * 6 + 2).to(dtype) * tl.load(std + 2).to(dtype) + tl.load(mean + 2).to(dtype)
    ab = (tl.load(cell + row * 6 + 3).to(dtype) * tl.load(std + 3).to(dtype) + tl.load(mean + 3).to(dtype)) / math.sqrt(2)
    ac = (tl.load(cell + row * 6 + 4).to(dtype) * tl.load(std + 4).to(dtype) + tl.load(mean + 4).to(dtype)) / math.sqrt(2)
    bc = (tl.load(cell + row * 6 + 5).to(dtype) * tl.load(std + 5).to(dtype) + tl.load(mean + 5).to(dtype)) / math.sqrt(2)
    axis = tl.arange(0, 4)
    va, vb, vc = (axis == 0).to(dtype), (axis == 1).to(dtype), (axis == 2).to(dtype)
    for _ in range(8):
        a, b, c, ab, ac, bc, va, vb, vc = _jacobi_rotation(a, b, c, ab, ac, bc, va, vb, vc)
        a, c, b, ac, ab, bc, va, vc, vb = _jacobi_rotation(a, c, b, ac, ab, bc, va, vc, vb)
        b, c, a, bc, ab, ac, vb, vc, va = _jacobi_rotation(b, c, a, bc, ab, ac, vb, vc, va)
    size = libdevice.cbrt(tl.load(count + row).to(dtype))
    la, lb, lc = libdevice.exp(a / 2) * size, libdevice.exp(b / 2) * size, libdevice.exp(c / 2) * size
    aa, bb, cc = va[:, None] * va[None, :], vb[:, None] * vb[None, :], vc[:, None] * vc[None, :]
    address = row * 9 + axis[:, None] * 3 + axis[None, :]
    active = (axis[:, None] < 3) & (axis[None, :] < 3)
    frame = tl.where(axis[None, :] == 0, va[:, None] * la,
                     tl.where(axis[None, :] == 1, vb[:, None] * lb, vc[:, None] * lc))
    tl.store(lattice + address, frame, active)
    tl.store(metric + address, la * la * aa + lb * lb * bb + lc * lc * cc, active)
    tl.store(inverse + address, aa / (la * la) + bb / (lb * lb) + cc / (lc * lc), active)


def lattice_geometry(cell, count, mean, std, dtype=torch.float64):
    lattice = torch.empty(len(cell), 3, 3, device=cell.device, dtype=dtype)
    metric, inverse = torch.empty_like(lattice), torch.empty_like(lattice)
    _lattice_geometry[(len(cell),)](cell.contiguous(), count.contiguous(), mean, std, lattice, metric, inverse,
                                    num_warps=4)
    return lattice, metric, inverse


def lattice_validity(lattice):
    volume = torch.linalg.det(lattice)
    return (torch.isfinite(lattice).all(dim=(-2, -1)) & torch.isfinite(volume) & volume.ne(0))


@triton.jit
def _upper_triangle_pair(pair):
    target = ((tl.sqrt((8 * pair + 1).to(tl.float32)) - 1.) * .5).to(tl.int32)
    return pair - target * (target + 1) // 2, target


@triton.jit
def _rbf_pair_indices(valid, batch, pair, N: tl.constexpr):
    source, target = _upper_triangle_pair(pair)
    present = pair < N * (N + 1) // 2
    active = present & tl.load(valid + batch * N + source, present, False)
    active &= tl.load(valid + batch * N + target, present, False)
    return source, target, present, active


@triton.jit
def _load_xyz(ptr, mask=True):
    return (tl.load(ptr, mask, 0).to(tl.float32),
            tl.load(ptr + 1, mask, 0).to(tl.float32),
            tl.load(ptr + 2, mask, 0).to(tl.float32))


@triton.jit
def _displacement(frac, origin, destination, mask=True):
    x0, y0, z0 = _load_xyz(frac + origin, mask)
    x1, y1, z1 = _load_xyz(frac + destination, mask)
    return x1 - x0, y1 - y0, z1 - z0


@triton.jit
def _image_interval(delta, inverse_diagonal, CUTOFF: tl.constexpr):
    radius = (CUTOFF * libdevice.sqrt(tl.load(inverse_diagonal))).to(tl.float32)
    radius = tl.where(radius == radius, tl.minimum(radius, 24.), 0.)
    lo = tl.maximum(tl.ceil(-delta - radius).to(tl.int32), -24)
    hi = tl.minimum(tl.floor(-delta + radius).to(tl.int32), 24)
    return lo, hi - lo + 1


@triton.jit
def _image_grid(dx, dy, dz, inverse, CUTOFF: tl.constexpr):
    lo0, size0 = _image_interval(dx, inverse, CUTOFF)
    lo1, size1 = _image_interval(dy, inverse + 4, CUTOFF)
    lo2, size2 = _image_interval(dz, inverse + 8, CUTOFF)
    count = size0 * size1 * size2
    # Empty intervals occupy inactive lanes; pad the divisors used to enumerate images.
    size1, size2 = tl.maximum(size1, 1), tl.maximum(size2, 1)
    return lo0, lo1, lo2, size1, size2, count


@triton.jit
def _periodic_rbf(frac, lattice, inverse, valid, output, angular, N: tl.constexpr, R: tl.constexpr,
                  CUTOFF: tl.constexpr, BP: tl.constexpr, BI: tl.constexpr, BR: tl.constexpr):
    batch = tl.program_id(1)
    pair = tl.program_id(0) * BP + tl.arange(0, BP)
    source, target, present, active = _rbf_pair_indices(valid, batch, pair, N)
    origin, destination = (batch * N + source) * 3, (batch * N + target) * 3
    dx, dy, dz = _displacement(frac, origin, destination, active)
    dx, dy, dz = dx - tl.floor(dx + .5), dy - tl.floor(dy + .5), dz - tl.floor(dz + .5)
    a0, a1, a2 = _load_xyz(lattice + batch * 9)
    b0, b1, b2 = _load_xyz(lattice + batch * 9 + 3)
    c0, c1, c2 = _load_xyz(lattice + batch * 9 + 6)
    lo0, lo1, lo2, size1, size2, count = _image_grid(dx, dy, dz, inverse + batch * 9, CUTOFF)
    active &= count > 0
    s12 = size1 * size2
    radial = tl.arange(0, BR)
    width: tl.constexpr = CUTOFF / (R - 1)
    inv_width: tl.constexpr = 1.0 / width
    centers = radial * width
    scalar = tl.full((BP, BR), 0., tl.float32)
    mx = tl.full((BP, BR), 0., tl.float32)
    my = tl.full((BP, BR), 0., tl.float32)
    mz = tl.full((BP, BR), 0., tl.float32)
    m_xx = tl.full((BP,), 0., tl.float32)
    m_yy = tl.full((BP,), 0., tl.float32)
    m_zz = tl.full((BP,), 0., tl.float32)
    m_xy = tl.full((BP,), 0., tl.float32)
    m_xz = tl.full((BP,), 0., tl.float32)
    m_yz = tl.full((BP,), 0., tl.float32)
    SQRT2: tl.constexpr = 1.4142135623730951
    CUTOFF2: tl.constexpr = CUTOFF * CUTOFF
    PI_OVER_C: tl.constexpr = math.pi / CUTOFF
    if tl.sum(active.to(tl.int32), 0) > 0:
        max_cnt = tl.max(tl.where(active, count, 0), 0)
        for start in range(tl.cdiv(max_cnt, BI)):
            image = start * BI + tl.arange(0, BI)
            n0 = image[None, :] // s12[:, None] + lo0[:, None]
            n1 = (image[None, :] // size2[:, None]) % size1[:, None] + lo1[:, None]
            n2 = image[None, :] % size2[:, None] + lo2[:, None]
            x, y, z = dx[:, None] + n0.to(tl.float32), dy[:, None] + n1.to(tl.float32), dz[:, None] + n2.to(tl.float32)
            rx, ry, rz = x * a0 + y * b0 + z * c0, x * a1 + y * b1 + z * c1, x * a2 + y * b2 + z * c2
            squared = rx * rx + ry * ry + rz * rz
            inside = active[:, None] & (image[None, :] < count[:, None]) & (squared < CUTOFF2)
            inside &= ~((source[:, None] == target[:, None]) & (n0 == 0) & (n1 == 0) & (n2 == 0))
            if tl.sum(inside.to(tl.int32)) > 0:
                radius = tl.sqrt(squared)
                base_env = .5 * (1. + tl.cos(radius * PI_OVER_C))
                envelope = base_env * base_env
                env_in = tl.where(inside, envelope, 0.)
                inv_r = tl.rsqrt(squared + .25)
                qx, qy, qz = x * inv_r, y * inv_r, z * inv_r
                m_xx += tl.sum(env_in * qx * qx, 1)
                m_yy += tl.sum(env_in * qy * qy, 1)
                m_zz += tl.sum(env_in * qz * qz, 1)
                m_xy += tl.sum(env_in * (SQRT2 * qx * qy), 1)
                m_xz += tl.sum(env_in * (SQRT2 * qx * qz), 1)
                m_yz += tl.sum(env_in * (SQRT2 * qy * qz), 1)
                zscore = (radius[:, :, None] - centers[None, None, :]) * inv_width
                weight = tl.exp(-zscore * zscore) * env_in[:, :, None]
                scalar += tl.sum(weight, 1)
                mx += tl.sum(weight * qx[:, :, None], 1)
                my += tl.sum(weight * qy[:, :, None], 1)
                mz += tl.sum(weight * qz[:, :, None], 1)
    for reverse in tl.static_range(2):
        if reverse:
            index = (batch * N + target) * N + source
            write = present & (source != target)
            sign = -1.
        else:
            index = (batch * N + source) * N + target
            write = present
            sign = 1.
        base = index[:, None] * (4 * R)
        mask = write[:, None] & (radial[None, :] < R)
        tl.store(output + base + radial[None, :], scalar, mask)
        tl.store(output + base + R + 3 * radial[None, :], sign * mx, mask)
        tl.store(output + base + R + 3 * radial[None, :] + 1, sign * my, mask)
        tl.store(output + base + R + 3 * radial[None, :] + 2, sign * mz, mask)
        mbase = index * 6
        tl.store(angular + mbase + 0, m_xx, write)
        tl.store(angular + mbase + 1, m_yy, write)
        tl.store(angular + mbase + 2, m_zz, write)
        tl.store(angular + mbase + 3, m_xy, write)
        tl.store(angular + mbase + 4, m_xz, write)
        tl.store(angular + mbase + 5, m_yz, write)



def periodic_features(frac, lattice, inverse, valid, cutoff, radial_count, dtype):
    """Sum RBF and solid-harmonic moments over every periodic image inside cutoff."""
    batch, atoms, _ = frac.shape
    output = torch.empty(batch, atoms, atoms, 4 * radial_count, device=frac.device, dtype=dtype)
    angular = torch.empty(batch, atoms, atoms, 6, device=frac.device, dtype=torch.float32)
    pairs = atoms * (atoms + 1) // 2
    _periodic_rbf[(triton.cdiv(pairs, 2), batch)](
        frac.contiguous(), lattice.contiguous(), inverse.contiguous(), valid.contiguous(), output, angular,
        atoms, radial_count, cutoff, 2, 16, triton.next_power_of_2(radial_count), num_warps=4)
    return output, angular


@triton.jit
def _short_contacts(frac, lattice, valid, constructible, present,
                   N: tl.constexpr, radius: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    source, target = pair // N, pair % N
    mask = pair < N * N
    active = mask & (source < target)
    active &= tl.load(valid + row * N + source, mask, False) & tl.load(valid + row * N + target, mask, False)
    active &= tl.load(constructible + row)
    origin = (row * N + source) * 3
    destination = (row * N + target) * 3
    dx = tl.load(frac + destination, mask, 0) - tl.load(frac + origin, mask, 0)
    dy = tl.load(frac + destination + 1, mask, 0) - tl.load(frac + origin + 1, mask, 0)
    dz = tl.load(frac + destination + 2, mask, 0) - tl.load(frac + origin + 2, mask, 0)
    dx, dy, dz = dx - tl.floor(dx + 0.5), dy - tl.floor(dy + 0.5), dz - tl.floor(dz + 0.5)
    if tl.sum(active.to(tl.int32), 0) > 0:
        cell = lattice + row * 9
        a0, a1, a2 = tl.load(cell), tl.load(cell + 1), tl.load(cell + 2)
        b0, b1, b2 = tl.load(cell + 3), tl.load(cell + 4), tl.load(cell + 5)
        c0, c1, c2 = tl.load(cell + 6), tl.load(cell + 7), tl.load(cell + 8)
        u0, u1, u2 = b1 * c2 - b2 * c1, b2 * c0 - b0 * c2, b0 * c1 - b1 * c0
        v0, v1, v2 = c1 * a2 - c2 * a1, c2 * a0 - c0 * a2, c0 * a1 - c1 * a0
        w0, w1, w2 = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
        volume = tl.abs(a0 * u0 + a1 * u1 + a2 * u2)
        k0 = tl.ceil(radius * tl.sqrt(u0 * u0 + u1 * u1 + u2 * u2) / volume).to(tl.int32)
        k1 = tl.ceil(radius * tl.sqrt(v0 * v0 + v1 * v1 + v2 * v2) / volume).to(tl.int32)
        k2 = tl.ceil(radius * tl.sqrt(w0 * w0 + w1 * w1 + w2 * w2) / volume).to(tl.int32)
        contact = tl.full((BLOCK,), False, tl.int1)
        for s0 in range(-k0, k0 + 1):
            for s1 in range(-k1, k1 + 1):
                for s2 in range(-k2, k2 + 1):
                    x, y, z = dx + s0, dy + s1, dz + s2
                    rx, ry, rz = x * a0 + y * b0 + z * c0, x * a1 + y * b1 + z * c1, x * a2 + y * b2 + z * c2
                    contact |= active & (rx * rx + ry * ry + rz * rz < radius * radius)
        if tl.sum(contact.to(tl.int32), 0) > 0:
            tl.atomic_or(present + row, 1, sem="relaxed")


@triton.jit
def _load_sym3(ptr):
    return (tl.load(ptr).to(tl.float32), tl.load(ptr + 1).to(tl.float32), tl.load(ptr + 2).to(tl.float32),
            tl.load(ptr + 4).to(tl.float32), tl.load(ptr + 5).to(tl.float32), tl.load(ptr + 8).to(tl.float32))


@triton.jit
def _gs_pair_geometry(frac, metric, qnorm, batch, site_i, site_j):
    dx, dy, dz = _displacement(frac, site_j * 3, site_i * 3)
    delta = (dx - libdevice.rint(dx), dy - libdevice.rint(dy), dz - libdevice.rint(dz))
    return delta, _load_sym3(metric + batch * 9), _load_sym3(qnorm + site_i * 9), _load_sym3(qnorm + site_j * 9)


@triton.jit
def _gs_projection(x, y, z, q):
    q00, q01, q02, q11, q12, q22 = q
    return tl.maximum(x * (q00 * x + q01 * y + q02 * z) + y * (q01 * x + q11 * y + q12 * z)
                      + z * (q02 * x + q12 * y + q22 * z), 0.0)


@triton.jit
def _gs_image_geometry(img, delta, metric, qi, qj):
    dx, dy, dz = delta
    g00, g01, g02, g11, g12, g22 = metric
    u0 = dx + ((img // 9) - 1.0)
    u1 = dy + (((img // 3) % 3) - 1.0)
    u2 = dz + ((img % 3) - 1.0)
    ug0 = u0 * g00 + u1 * g01 + u2 * g02
    ug1 = u0 * g01 + u1 * g11 + u2 * g12
    ug2 = u0 * g02 + u1 * g12 + u2 * g22
    r2 = tl.maximum(u0 * ug0 + u1 * ug1 + u2 * ug2, 0.0)
    inv_r = tl.rsqrt(r2 + 0.25)
    h0, h1, h2 = ug0 * inv_r, ug1 * inv_r, ug2 * inv_r
    return r2, _gs_projection(h0, h1, h2, qi), _gs_projection(h0, h1, h2, qj)


@triton.jit
def _gs_fwd_kernel(
    frac_ptr, metric_ptr, qnorm_ptr, s_atom_ptr, eta_atom_ptr, valid_ptr,
    gs_pair_ptr,
    N: tl.constexpr, C_TOT: tl.constexpr, C_ISO: tl.constexpr, C_ANI: tl.constexpr,
    BC_ISO: tl.constexpr, BC_ANI: tl.constexpr,
):
    b = tl.program_id(1)
    pair = tl.program_id(0)
    i, j = _upper_triangle_pair(pair)

    vi = tl.load(valid_ptr + b * N + i)
    vj = tl.load(valid_ptr + b * N + j)
    pair_ok = (vi != 0) & (vj != 0)

    c_iso = tl.arange(0, BC_ISO)
    m_iso = c_iso < C_ISO
    c_ani = tl.arange(0, BC_ANI)
    m_ani = c_ani < C_ANI

    ov_iso = tl.zeros((BC_ISO,), dtype=tl.float32)
    ov_ani = tl.zeros((BC_ANI,), dtype=tl.float32)

    if pair_ok:
        delta, metric, qi, qj = _gs_pair_geometry(frac_ptr, metric_ptr, qnorm_ptr, b, b * N + i, b * N + j)
        si_iso = tl.load(s_atom_ptr + (b * N + i) * C_TOT + c_iso, mask=m_iso, other=1.0).to(tl.float32)
        sj_iso = tl.load(s_atom_ptr + (b * N + j) * C_TOT + c_iso, mask=m_iso, other=1.0).to(tl.float32)
        var_iso = si_iso * si_iso + sj_iso * sj_iso
        inv_2var_iso = -0.5 / var_iso
        ratio_iso = (2.0 * si_iso * sj_iso) / var_iso
        norm_iso = ratio_iso * tl.sqrt(ratio_iso)

        si_a = tl.load(s_atom_ptr + (b * N + i) * C_TOT + C_ISO + c_ani, mask=m_ani, other=1.0).to(tl.float32)
        sj_a = tl.load(s_atom_ptr + (b * N + j) * C_TOT + C_ISO + c_ani, mask=m_ani, other=1.0).to(tl.float32)
        si_a2 = si_a * si_a
        sj_a2 = sj_a * sj_a
        ratio_a = (2.0 * si_a * sj_a) / (si_a2 + sj_a2)
        norm_ani = ratio_a * tl.sqrt(ratio_a)
        eta_i = tl.load(eta_atom_ptr + (b * N + i) * C_ANI + c_ani, mask=m_ani, other=0.0).to(tl.float32)
        eta_j = tl.load(eta_atom_ptr + (b * N + j) * C_ANI + c_ani, mask=m_ani, other=0.0).to(tl.float32)

        same = (i == j)
        sum_iso = tl.zeros((BC_ISO,), dtype=tl.float32)
        sum_ani = tl.zeros((BC_ANI,), dtype=tl.float32)

        for img in range(27):
            if not (same and (img == 13)):
                r2, pi, pj = _gs_image_geometry(img, delta, metric, qi, qj)
                sum_iso += tl.exp(r2 * inv_2var_iso)
                var_ani = si_a2 * (1.0 + eta_i * pi) + sj_a2 * (1.0 + eta_j * pj)
                sum_ani += tl.exp(-0.5 * r2 / var_ani)

        ov_iso = norm_iso * sum_iso
        ov_ani = norm_ani * sum_ani

    base_ij = ((b * N + i) * N + j) * C_TOT
    tl.store(gs_pair_ptr + base_ij + c_iso, ov_iso, mask=m_iso)
    tl.store(gs_pair_ptr + base_ij + C_ISO + c_ani, ov_ani, mask=m_ani)
    if i != j:
        base_ji = ((b * N + j) * N + i) * C_TOT
        tl.store(gs_pair_ptr + base_ji + c_iso, ov_iso, mask=m_iso)
        tl.store(gs_pair_ptr + base_ji + C_ISO + c_ani, ov_ani, mask=m_ani)


@triton.jit
def _gs_bwd_kernel(
    frac_ptr, metric_ptr, qnorm_ptr, s_atom_ptr, eta_atom_ptr, valid_ptr,
    grad_pair_ptr, grad_s_ptr, grad_eta_ptr,
    N: tl.constexpr, C_TOT: tl.constexpr, C_ISO: tl.constexpr, C_ANI: tl.constexpr,
    BC_ISO: tl.constexpr, BC_ANI: tl.constexpr,
):
    b = tl.program_id(1)
    pair = tl.program_id(0)
    i, j = _upper_triangle_pair(pair)

    vi = tl.load(valid_ptr + b * N + i)
    vj = tl.load(valid_ptr + b * N + j)
    if (vi == 0) or (vj == 0):
        return

    c_iso = tl.arange(0, BC_ISO)
    m_iso = c_iso < C_ISO
    c_ani = tl.arange(0, BC_ANI)
    m_ani = c_ani < C_ANI

    base_ij = ((b * N + i) * N + j) * C_TOT
    g_iso = tl.load(grad_pair_ptr + base_ij + c_iso, mask=m_iso, other=0.0).to(tl.float32)
    g_ani = tl.load(grad_pair_ptr + base_ij + C_ISO + c_ani, mask=m_ani, other=0.0).to(tl.float32)
    if i != j:
        base_ji = ((b * N + j) * N + i) * C_TOT
        g_iso += tl.load(grad_pair_ptr + base_ji + c_iso, mask=m_iso, other=0.0).to(tl.float32)
        g_ani += tl.load(grad_pair_ptr + base_ji + C_ISO + c_ani, mask=m_ani, other=0.0).to(tl.float32)

    delta, metric, qi, qj = _gs_pair_geometry(frac_ptr, metric_ptr, qnorm_ptr, b, b * N + i, b * N + j)
    si_iso = tl.load(s_atom_ptr + (b * N + i) * C_TOT + c_iso, mask=m_iso, other=1.0).to(tl.float32)
    sj_iso = tl.load(s_atom_ptr + (b * N + j) * C_TOT + c_iso, mask=m_iso, other=1.0).to(tl.float32)
    var_iso = si_iso * si_iso + sj_iso * sj_iso
    inv_var_iso = 1.0 / var_iso
    inv_2var_iso = -0.5 * inv_var_iso
    ratio_iso = (2.0 * si_iso * sj_iso) * inv_var_iso
    norm_iso = ratio_iso * tl.sqrt(ratio_iso)

    si_a = tl.load(s_atom_ptr + (b * N + i) * C_TOT + C_ISO + c_ani, mask=m_ani, other=1.0).to(tl.float32)
    sj_a = tl.load(s_atom_ptr + (b * N + j) * C_TOT + C_ISO + c_ani, mask=m_ani, other=1.0).to(tl.float32)
    si_a2 = si_a * si_a
    sj_a2 = sj_a * sj_a
    var_a0 = si_a2 + sj_a2
    inv_var_a0 = 1.0 / var_a0
    ratio_a = (2.0 * si_a * sj_a) * inv_var_a0
    norm_ani = ratio_a * tl.sqrt(ratio_a)
    eta_i = tl.load(eta_atom_ptr + (b * N + i) * C_ANI + c_ani, mask=m_ani, other=0.0).to(tl.float32)
    eta_j = tl.load(eta_atom_ptr + (b * N + j) * C_ANI + c_ani, mask=m_ani, other=0.0).to(tl.float32)

    same = (i == j)
    sum_e_iso = tl.zeros((BC_ISO,), dtype=tl.float32)
    sum_r2e_iso = tl.zeros((BC_ISO,), dtype=tl.float32)

    sum_e_ani = tl.zeros((BC_ANI,), dtype=tl.float32)
    d_sia_exp = tl.zeros((BC_ANI,), dtype=tl.float32)
    d_sja_exp = tl.zeros((BC_ANI,), dtype=tl.float32)
    d_etai = tl.zeros((BC_ANI,), dtype=tl.float32)
    d_etaj = tl.zeros((BC_ANI,), dtype=tl.float32)

    for img in range(27):
        if not (same and (img == 13)):
            r2, pi, pj = _gs_image_geometry(img, delta, metric, qi, qj)
            e_iso = tl.exp(r2 * inv_2var_iso)
            sum_e_iso += e_iso
            sum_r2e_iso += r2 * e_iso

            ai = 1.0 + eta_i * pi
            aj = 1.0 + eta_j * pj
            var_ani = si_a2 * ai + sj_a2 * aj
            inv_va = 1.0 / var_ani
            e_ani = tl.exp(-0.5 * r2 * inv_va)
            sum_e_ani += e_ani
            d_v = 0.5 * r2 * e_ani * inv_va * inv_va
            d_sia_exp += d_v * (2.0 * si_a * ai)
            d_sja_exp += d_v * (2.0 * sj_a * aj)
            d_etai += d_v * (si_a2 * pi)
            d_etaj += d_v * (sj_a2 * pj)

    c_norm_iso = 1.5 * norm_iso * inv_var_iso * sum_e_iso
    c_exp_iso = norm_iso * inv_var_iso * inv_var_iso * sum_r2e_iso
    dsi_iso = g_iso * (c_norm_iso * (sj_iso * sj_iso - si_iso * si_iso) / si_iso + c_exp_iso * si_iso)
    dsj_iso = g_iso * (c_norm_iso * (si_iso * si_iso - sj_iso * sj_iso) / sj_iso + c_exp_iso * sj_iso)

    c_norm_ani = 1.5 * norm_ani * inv_var_a0 * sum_e_ani
    dsi_a = g_ani * (c_norm_ani * (sj_a2 - si_a2) / si_a + norm_ani * d_sia_exp)
    dsj_a = g_ani * (c_norm_ani * (si_a2 - sj_a2) / sj_a + norm_ani * d_sja_exp)
    detai = g_ani * (norm_ani * d_etai)
    detaj = g_ani * (norm_ani * d_etaj)

    if i == j:
        tl.atomic_add(grad_s_ptr + (b * N + i) * C_TOT + c_iso, dsi_iso + dsj_iso, mask=m_iso, sem="relaxed")
        tl.atomic_add(grad_s_ptr + (b * N + i) * C_TOT + C_ISO + c_ani, dsi_a + dsj_a, mask=m_ani, sem="relaxed")
        tl.atomic_add(grad_eta_ptr + (b * N + i) * C_ANI + c_ani, detai + detaj, mask=m_ani, sem="relaxed")
    else:
        tl.atomic_add(grad_s_ptr + (b * N + i) * C_TOT + c_iso, dsi_iso, mask=m_iso, sem="relaxed")
        tl.atomic_add(grad_s_ptr + (b * N + j) * C_TOT + c_iso, dsj_iso, mask=m_iso, sem="relaxed")
        tl.atomic_add(grad_s_ptr + (b * N + i) * C_TOT + C_ISO + c_ani, dsi_a, mask=m_ani, sem="relaxed")
        tl.atomic_add(grad_s_ptr + (b * N + j) * C_TOT + C_ISO + c_ani, dsj_a, mask=m_ani, sem="relaxed")
        tl.atomic_add(grad_eta_ptr + (b * N + i) * C_ANI + c_ani, detai, mask=m_ani, sem="relaxed")
        tl.atomic_add(grad_eta_ptr + (b * N + j) * C_ANI + c_ani, detaj, mask=m_ani, sem="relaxed")


@torch.library.custom_op("diffracsp::periodic_gs_fwd", mutates_args=())
def _periodic_gs_fwd_op(frac: torch.Tensor, metric: torch.Tensor, q_norm: torch.Tensor,
                        s_atom: torch.Tensor, eta_atom: torch.Tensor, valid: torch.Tensor,
                        iso_channels: int) -> torch.Tensor:
    bsz, n_atoms, _ = frac.shape
    c_tot = s_atom.shape[-1]
    c_ani = eta_atom.shape[-1]
    out = torch.empty((bsz, n_atoms, n_atoms, c_tot), device=frac.device, dtype=torch.float32)
    pairs = n_atoms * (n_atoms + 1) // 2
    _gs_fwd_kernel[(pairs, bsz)](
        frac.contiguous(), metric.contiguous(), q_norm.contiguous(),
        s_atom.contiguous(), eta_atom.contiguous(), valid.contiguous(),
        out, n_atoms, c_tot, iso_channels, c_ani,
        triton.next_power_of_2(max(1, iso_channels)),
        triton.next_power_of_2(max(1, c_ani)),
        num_warps=1,
    )
    return out


@_periodic_gs_fwd_op.register_fake
def _(frac, metric, q_norm, s_atom, eta_atom, valid, iso_channels):
    return frac.new_empty((frac.shape[0], frac.shape[1], frac.shape[1], s_atom.shape[-1]), dtype=torch.float32)


@torch.library.custom_op("diffracsp::periodic_gs_bwd", mutates_args=())
def _periodic_gs_bwd_op(frac: torch.Tensor, metric: torch.Tensor, q_norm: torch.Tensor,
                        s_atom: torch.Tensor, eta_atom: torch.Tensor, valid: torch.Tensor,
                        grad_pair: torch.Tensor, iso_channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, n_atoms, _ = frac.shape
    c_tot = s_atom.shape[-1]
    c_ani = eta_atom.shape[-1]
    grad_s = torch.zeros((bsz, n_atoms, c_tot), device=frac.device, dtype=torch.float32)
    grad_eta = torch.zeros((bsz, n_atoms, c_ani), device=frac.device, dtype=torch.float32)
    pairs = n_atoms * (n_atoms + 1) // 2
    _gs_bwd_kernel[(pairs, bsz)](
        frac.contiguous(), metric.contiguous(), q_norm.contiguous(),
        s_atom.contiguous(), eta_atom.contiguous(), valid.contiguous(),
        grad_pair.contiguous(), grad_s, grad_eta,
        n_atoms, c_tot, iso_channels, c_ani,
        triton.next_power_of_2(max(1, iso_channels)),
        triton.next_power_of_2(max(1, c_ani)),
        num_warps=1,
    )
    return grad_s, grad_eta


@_periodic_gs_bwd_op.register_fake
def _(frac, metric, q_norm, s_atom, eta_atom, valid, grad_pair, iso_channels):
    return torch.empty_like(s_atom, dtype=torch.float32), torch.empty_like(eta_atom, dtype=torch.float32)


def _periodic_gs_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:6])
    ctx.iso_channels = inputs[6]


def _periodic_gs_bwd_rule(ctx, grad_pair):
    frac, metric, q_norm, s_atom, eta_atom, valid = ctx.saved_tensors
    grad_s, grad_eta = _periodic_gs_bwd_op(frac, metric, q_norm, s_atom, eta_atom, valid, grad_pair, ctx.iso_channels)
    return None, None, None, grad_s.to(s_atom.dtype), grad_eta.to(eta_atom.dtype), None, None


torch.library.register_autograd("diffracsp::periodic_gs_fwd", _periodic_gs_bwd_rule, setup_context=_periodic_gs_setup)


def periodic_gaussian_overlap(frac, metric, q_norm, s_atom, eta_atom, valid, iso_channels):
    """Fused upper-triangle periodic 3D Gaussian overlap over 27 lattice images."""
    return _periodic_gs_fwd_op(frac, metric, q_norm, s_atom, eta_atom, valid, int(iso_channels))


def geometry_validity(frac, lattice, valid, min_distance, constructible):
    frac, lattice = frac.double().contiguous(), lattice.double().contiguous()
    present = torch.zeros(len(frac), device=frac.device, dtype=torch.int32)
    atoms = frac.shape[1]
    _short_contacts[(triton.cdiv(atoms * atoms, 128), len(frac))](
        frac, lattice, valid.contiguous(), constructible, present, atoms, min_distance, BLOCK=128)
    return constructible & present.eq(0)
