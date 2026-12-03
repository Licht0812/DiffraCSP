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
def _lattice_geometry(cell, count, mean, std, lattice, metric, inverse, values, vectors):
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
    tl.store(values + row * 3 + axis, tl.where(axis == 0, a, tl.where(axis == 1, b, c)), axis < 3)
    tl.store(vectors + row * 9 + axis * 3, va, axis < 3)
    tl.store(vectors + row * 9 + axis * 3 + 1, vb, axis < 3)
    tl.store(vectors + row * 9 + axis * 3 + 2, vc, axis < 3)


class _LatticeDerivative(torch.autograd.Function):
    @staticmethod
    def forward(cell, count, mean, std, dtype):
        lattice = torch.empty(len(cell), 3, 3, device=cell.device, dtype=dtype)
        metric, inverse = torch.empty_like(lattice), torch.empty_like(lattice)
        values = torch.empty(len(cell), 3, device=cell.device, dtype=dtype)
        vectors = torch.empty_like(lattice)
        _lattice_geometry[(len(cell),)](cell, count, mean, std, lattice, metric, inverse, values, vectors,
                                      num_warps=4)
        return lattice, metric, inverse, values, vectors

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_forward(inputs[1], inputs[3], output[3], output[4])
        ctx.mark_non_differentiable(output[0], output[2], output[3], output[4])

    @staticmethod
    def jvp(ctx, dcell, dcount, dmean, dstd, _dtype):
        count, std, values, vectors = ctx.saved_tensors
        tangent = vectors.mT @ smat(dcell.to(values.dtype) * std.to(values.dtype)) @ vectors
        gap = (values[:, :, None] - values[:, None, :]) / 2
        average = (values[:, :, None] + values[:, None, :]) / 2
        metric = vectors @ (average.exp() * sinhc(gap) * tangent) @ vectors.mT
        metric *= count.to(values.dtype).pow(2 / 3)[:, None, None]
        return None, metric, None, None, None


def sinhc(value):
    # The exponential divided difference has a finite limit at repeated eigenvalues.
    small = value.abs() < 1e-4
    return torch.where(small, 1 + value.square() / 6 + value.pow(4) / 120,
                       value.sinh() / torch.where(small, torch.ones_like(value), value))


def lattice_geometry(cell, count, mean, std, dtype=torch.float64):
    # Keep the stable V diag(exp(lambda/2)) frame; differentiate invariant metric tensors.
    return _LatticeDerivative.apply(cell.contiguous(), count.contiguous(), mean, std, dtype)


def lattice_validity(lattice):
    volume = torch.linalg.det(lattice)
    return (torch.isfinite(lattice).all(dim=(-2, -1)) & torch.isfinite(volume) & volume.ne(0))


@triton.jit
def _periodic_rbf(frac, lattice, inverse, valid, output, minimum, distance, angular,
                 N: tl.constexpr, R: tl.constexpr, CUTOFF: tl.constexpr,
                 BP: tl.constexpr, BI: tl.constexpr, BR: tl.constexpr,
                 dfrac=None, dmetric=None, TANGENT: tl.constexpr = False,
                 JOINT: tl.constexpr = False, primal=None, angular_primal=None, MIRROR: tl.constexpr = False,
                 UNIT_ANGULAR: tl.constexpr = False, BLOCH_C2: tl.constexpr = False):
    batch = tl.program_id(1)
    pair = tl.program_id(0) * BP + tl.arange(0, BP)
    if MIRROR:
        target = ((tl.sqrt((8 * pair + 1).to(tl.float32)) - 1.) * .5).to(tl.int32)
        source = pair - target * (target + 1) // 2
        present = pair < N * (N + 1) // 2
    else:
        source, target = pair // N, pair % N
        present = pair < N * N
    active = present & tl.load(valid + batch * N + source, present, False)
    active &= tl.load(valid + batch * N + target, present, False)
    origin, destination = (batch * N + source) * 3, (batch * N + target) * 3
    dx = tl.load(frac + destination, active, 0).to(tl.float32) - tl.load(frac + origin, active, 0).to(tl.float32)
    dy = tl.load(frac + destination + 1, active, 0).to(tl.float32) - tl.load(frac + origin + 1, active, 0).to(tl.float32)
    dz = tl.load(frac + destination + 2, active, 0).to(tl.float32) - tl.load(frac + origin + 2, active, 0).to(tl.float32)
    dx, dy, dz = dx - tl.floor(dx + .5), dy - tl.floor(dy + .5), dz - tl.floor(dz + .5)
    a0 = tl.load(lattice + batch * 9).to(tl.float32)
    a1 = tl.load(lattice + batch * 9 + 1).to(tl.float32)
    a2 = tl.load(lattice + batch * 9 + 2).to(tl.float32)
    b0 = tl.load(lattice + batch * 9 + 3).to(tl.float32)
    b1 = tl.load(lattice + batch * 9 + 4).to(tl.float32)
    b2 = tl.load(lattice + batch * 9 + 5).to(tl.float32)
    c0 = tl.load(lattice + batch * 9 + 6).to(tl.float32)
    c1 = tl.load(lattice + batch * 9 + 7).to(tl.float32)
    c2 = tl.load(lattice + batch * 9 + 8).to(tl.float32)
    r0 = (CUTOFF * libdevice.sqrt(tl.load(inverse + batch * 9))).to(tl.float32)
    r1 = (CUTOFF * libdevice.sqrt(tl.load(inverse + batch * 9 + 4))).to(tl.float32)
    r2 = (CUTOFF * libdevice.sqrt(tl.load(inverse + batch * 9 + 8))).to(tl.float32)
    r0 = tl.where(r0 == r0, tl.minimum(r0, 24.0), 0.0)
    r1 = tl.where(r1 == r1, tl.minimum(r1, 24.0), 0.0)
    r2 = tl.where(r2 == r2, tl.minimum(r2, 24.0), 0.0)
    lo0, hi0 = tl.maximum(tl.ceil(-dx - r0).to(tl.int32), -24), tl.minimum(tl.floor(-dx + r0).to(tl.int32), 24)
    lo1, hi1 = tl.maximum(tl.ceil(-dy - r1).to(tl.int32), -24), tl.minimum(tl.floor(-dy + r1).to(tl.int32), 24)
    lo2, hi2 = tl.maximum(tl.ceil(-dz - r2).to(tl.int32), -24), tl.minimum(tl.floor(-dz + r2).to(tl.int32), 24)
    count = (hi0 - lo0 + 1) * (hi1 - lo1 + 1) * (hi2 - lo2 + 1)
    active &= count > 0
    # Empty intervals occupy inactive lanes; their padded divisors are never physical images.
    size1, size2 = tl.maximum(hi1 - lo1 + 1, 1), tl.maximum(hi2 - lo2 + 1, 1)
    radial = tl.arange(0, BR)
    width: tl.constexpr = CUTOFF / (R - 1)
    centers = radial * width
    scalar = tl.full((BP, BR), 0., tl.float32)
    mx, my, mz = scalar, scalar, scalar
    channel = tl.arange(0, 16)
    moments = tl.full((BP, 16), 0., tl.float32)
    if JOINT:
        best = tl.full((BP,), CUTOFF * CUTOFF, tl.float32)
        bx, by, bz = tl.full((BP,), 0., tl.float32), tl.full((BP,), 0., tl.float32), tl.full((BP,), 0., tl.float32)
    if TANGENT:
        primal_scalar = tl.full((BP, BR), 0., tl.float32)
        primal_mx, primal_my, primal_mz = primal_scalar, primal_scalar, primal_scalar
        primal_moments = tl.full((BP, 16), 0., tl.float32)
        ddx = tl.load(dfrac + destination, active, 0).to(tl.float32) - tl.load(dfrac + origin, active, 0).to(tl.float32)
        ddy = tl.load(dfrac + destination + 1, active, 0).to(tl.float32) - tl.load(dfrac + origin + 1, active, 0).to(tl.float32)
        ddz = tl.load(dfrac + destination + 2, active, 0).to(tl.float32) - tl.load(dfrac + origin + 2, active, 0).to(tl.float32)
        da = tl.load(dmetric + batch * 9).to(tl.float32)
        db = tl.load(dmetric + batch * 9 + 4).to(tl.float32)
        dc = tl.load(dmetric + batch * 9 + 8).to(tl.float32)
        dab = tl.load(dmetric + batch * 9 + 1).to(tl.float32)
        dac = tl.load(dmetric + batch * 9 + 2).to(tl.float32)
        dbc = tl.load(dmetric + batch * 9 + 5).to(tl.float32)
        drx, dry, drz = ddx * a0 + ddy * b0 + ddz * c0, ddx * a1 + ddy * b1 + ddz * c1, ddx * a2 + ddy * b2 + ddz * c2
    if tl.sum(active.to(tl.int32), 0) > 0:
        for start in range(tl.cdiv(tl.max(tl.where(active, count, 0), 0), BI)):
            image = start * BI + tl.arange(0, BI)
            n0 = image[None, :] // (size1 * size2)[:, None] + lo0[:, None]
            n1 = image[None, :] // size2[:, None] % size1[:, None] + lo1[:, None]
            n2 = image[None, :] % size2[:, None] + lo2[:, None]
            x, y, z = dx[:, None] + n0.to(tl.float32), dy[:, None] + n1.to(tl.float32), dz[:, None] + n2.to(tl.float32)
            rx, ry, rz = x * a0 + y * b0 + z * c0, x * a1 + y * b1 + z * c1, x * a2 + y * b2 + z * c2
            squared = rx * rx + ry * ry + rz * rz
            inside = active[:, None] & (image[None, :] < count[:, None]) & (squared < CUTOFF * CUTOFF)
            inside &= ~((source[:, None] == target[:, None]) & (n0 == 0) & (n1 == 0) & (n2 == 0))
            radius = tl.sqrt(squared)
            phase = radius * (math.pi / CUTOFF)
            base_env = .5 * (1 + tl.cos(phase))
            envelope = base_env * base_env if BLOCH_C2 else base_env
            if UNIT_ANGULAR or BLOCH_C2:
                inv_r = tl.rsqrt(squared + .25)
                qx, qy, qz = x * inv_r, y * inv_r, z * inv_r
                norm = squared * inv_r * inv_r
            else:
                qx, qy, qz = x / CUTOFF, y / CUTOFF, z / CUTOFF
                norm = squared / (CUTOFF * CUTOFF)
            polynomial = tl.where(channel[None, None, :] == 0, 1.,
                tl.where(channel[None, None, :] == 1, qx[:, :, None],
                tl.where(channel[None, None, :] == 2, qy[:, :, None],
                tl.where(channel[None, None, :] == 3, qz[:, :, None],
                tl.where(channel[None, None, :] == 4, (qx * qx)[:, :, None],
                tl.where(channel[None, None, :] == 5, (qy * qy)[:, :, None],
                tl.where(channel[None, None, :] == 6, (qz * qz)[:, :, None],
                tl.where(channel[None, None, :] == 7, (math.sqrt(2) * qx * qy)[:, :, None],
                tl.where(channel[None, None, :] == 8, (math.sqrt(2) * qx * qz)[:, :, None],
                         (math.sqrt(2) * qy * qz)[:, :, None])))))))))
            moment = envelope[:, :, None] * polynomial
            moment = tl.where(channel[None, None, :] == 10, (envelope * envelope * norm)[:, :, None], moment)
            moment = tl.where(channel[None, None, :] == 11, (envelope * envelope * norm * norm)[:, :, None], moment)
            moment = tl.where(inside[:, :, None], moment, 0.)
            zscore = (radius[:, :, None] - centers[None, None, :]) / width
            gaussian = tl.exp(-zscore * zscore)
            weight = tl.where(inside[:, :, None], gaussian * envelope[:, :, None], 0.)
            if TANGENT:
                primal_moments += tl.sum(moment, 1)
                primal_scalar += tl.sum(weight, 1)
                dip_x = qx if BLOCH_C2 else x.to(tl.float32)
                dip_y = qy if BLOCH_C2 else y.to(tl.float32)
                dip_z = qz if BLOCH_C2 else z.to(tl.float32)
                primal_mx += tl.sum(weight * dip_x[:, :, None], 1)
                primal_my += tl.sum(weight * dip_y[:, :, None], 1)
                primal_mz += tl.sum(weight * dip_z[:, :, None], 1)
                dsquared = (2 * (rx * drx[:, None] + ry * dry[:, None] + rz * drz[:, None])
                            + da * x * x + db * y * y + dc * z * z
                            + 2 * (dab * x * y + dac * x * z + dbc * y * z)).to(tl.float32)
                dradius = dsquared / tl.where(radius > 0, 2 * radius, 1.)
                denvelope = (-base_env * (math.pi / CUTOFF) * tl.sin(phase)
                             if BLOCH_C2 else -.5 * (math.pi / CUTOFF) * tl.sin(phase))
                dw = denvelope * dradius
                if UNIT_ANGULAR or BLOCH_C2:
                    inv_r2 = inv_r * inv_r
                    scale_d = .5 * inv_r2 * dsquared
                    ux = ddx.to(tl.float32)[:, None] * inv_r - qx * scale_d
                    uy = ddy.to(tl.float32)[:, None] * inv_r - qy * scale_d
                    uz = ddz.to(tl.float32)[:, None] * inv_r - qz * scale_d
                    dpolynomial = tl.where(channel[None, None, :] == 0, 0.,
                        tl.where(channel[None, None, :] == 1, ux[:, :, None],
                        tl.where(channel[None, None, :] == 2, uy[:, :, None],
                        tl.where(channel[None, None, :] == 3, uz[:, :, None],
                        tl.where(channel[None, None, :] == 4, (2 * ux * qx)[:, :, None],
                        tl.where(channel[None, None, :] == 5, (2 * uy * qy)[:, :, None],
                        tl.where(channel[None, None, :] == 6, (2 * uz * qz)[:, :, None],
                        tl.where(channel[None, None, :] == 7, (math.sqrt(2) * (ux * qy + uy * qx))[:, :, None],
                        tl.where(channel[None, None, :] == 8, (math.sqrt(2) * (ux * qz + uz * qx))[:, :, None],
                                 (math.sqrt(2) * (uy * qz + uz * qy))[:, :, None])))))))))
                    dnorm = (1. - norm) * inv_r2 * dsquared
                else:
                    ux, uy, uz = ddx.to(tl.float32) / CUTOFF, ddy.to(tl.float32) / CUTOFF, ddz.to(tl.float32) / CUTOFF
                    dpolynomial = tl.where(channel[None, None, :] == 0, 0.,
                        tl.where(channel[None, None, :] == 1, ux[:, None, None],
                        tl.where(channel[None, None, :] == 2, uy[:, None, None],
                        tl.where(channel[None, None, :] == 3, uz[:, None, None],
                        tl.where(channel[None, None, :] == 4, (2 * ux[:, None] * qx)[:, :, None],
                        tl.where(channel[None, None, :] == 5, (2 * uy[:, None] * qy)[:, :, None],
                        tl.where(channel[None, None, :] == 6, (2 * uz[:, None] * qz)[:, :, None],
                        tl.where(channel[None, None, :] == 7, (math.sqrt(2) * (ux[:, None] * qy + uy[:, None] * qx))[:, :, None],
                        tl.where(channel[None, None, :] == 8, (math.sqrt(2) * (ux[:, None] * qz + uz[:, None] * qx))[:, :, None],
                                 (math.sqrt(2) * (uy[:, None] * qz + uz[:, None] * qy))[:, :, None])))))))))
                    dnorm = dsquared / (CUTOFF * CUTOFF)
                dmoment = dw[:, :, None] * polynomial + envelope[:, :, None] * dpolynomial
                dmoment = tl.where(channel[None, None, :] == 10,
                    (2 * envelope * dw * norm + envelope * envelope * dnorm)[:, :, None], dmoment)
                dmoment = tl.where(channel[None, None, :] == 11,
                    (2 * envelope * dw * norm * norm + 2 * envelope * envelope * norm * dnorm)[:, :, None], dmoment)
                moments += tl.sum(tl.where(inside[:, :, None], dmoment, 0.), 1)
                tangent = gaussian * (denvelope[:, :, None] - 2 * zscore / width * envelope[:, :, None]) * dradius[:, :, None]
                tangent = tl.where(inside[:, :, None], tangent, 0.)
                scalar += tl.sum(tangent, 1)
                ddip_x = ux[:, :, None] if BLOCH_C2 else ddx.to(tl.float32)[:, None, None]
                ddip_y = uy[:, :, None] if BLOCH_C2 else ddy.to(tl.float32)[:, None, None]
                ddip_z = uz[:, :, None] if BLOCH_C2 else ddz.to(tl.float32)[:, None, None]
                mx += tl.sum(tangent * dip_x[:, :, None] + weight * ddip_x, 1)
                my += tl.sum(tangent * dip_y[:, :, None] + weight * ddip_y, 1)
                mz += tl.sum(tangent * dip_z[:, :, None] + weight * ddip_z, 1)
            else:
                moments += tl.sum(moment, 1)
                scalar += tl.sum(weight, 1)
                dip_x = qx if BLOCH_C2 else x.to(tl.float32)
                dip_y = qy if BLOCH_C2 else y.to(tl.float32)
                dip_z = qz if BLOCH_C2 else z.to(tl.float32)
                mx += tl.sum(weight * dip_x[:, :, None], 1)
                my += tl.sum(weight * dip_y[:, :, None], 1)
                mz += tl.sum(weight * dip_z[:, :, None], 1)
            if JOINT:
                closest = tl.min(tl.where(inside & (source[:, None] != target[:, None]), squared, CUTOFF * CUTOFF), 1)
                chosen = tl.min(tl.where(inside & (squared == closest[:, None]), image[None, :], count[:, None]), 1)
                selected = image[None, :] == chosen[:, None]
                better = closest < best
                bx = tl.where(better, tl.sum(tl.where(selected, x, 0.), 1), bx)
                by = tl.where(better, tl.sum(tl.where(selected, y, 0.), 1), by)
                bz = tl.where(better, tl.sum(tl.where(selected, z, 0.), 1), bz)
                best = tl.minimum(best, closest)
    # Reversing a periodic pair negates only its first moments, including their JVPs.
    for reverse in tl.static_range(2 if MIRROR else 1):
        if reverse:
            index = (batch * N + target) * N + source
            write = present & (source != target)
            sign = -1.
            parity = tl.where((channel >= 1) & (channel <= 3), -1., 1.)
        else:
            index = (batch * N + source) * N + target
            write = present
            sign = 1.
            parity = tl.full((16,), 1., tl.float32)
        base = index[:, None] * (4 * R)
        mask = write[:, None] & (radial[None, :] < R)
        tl.store(output + base + radial[None, :], scalar, mask)
        tl.store(output + base + R + 3 * radial[None, :], sign * mx, mask)
        tl.store(output + base + R + 3 * radial[None, :] + 1, sign * my, mask)
        tl.store(output + base + R + 3 * radial[None, :] + 2, sign * mz, mask)
        moment_address = index[:, None] * 12 + channel[None, :]
        moment_mask = write[:, None] & (channel[None, :] < 12)
        tl.store(angular + moment_address, moments * parity[None, :], moment_mask)
        if TANGENT:
            tl.store(primal + base + radial[None, :], primal_scalar, mask)
            tl.store(primal + base + R + 3 * radial[None, :], sign * primal_mx, mask)
            tl.store(primal + base + R + 3 * radial[None, :] + 1, sign * primal_my, mask)
            tl.store(primal + base + R + 3 * radial[None, :] + 2, sign * primal_mz, mask)
            tl.store(angular_primal + moment_address, primal_moments * parity[None, :], moment_mask)
        if JOINT:
            tl.store(minimum + index * 3, sign * bx, write)
            tl.store(minimum + index * 3 + 1, sign * by, write)
            tl.store(minimum + index * 3 + 2, sign * bz, write)
            tl.store(distance + index, best, write)


class _PeriodicGeometry(torch.autograd.Function):
    @staticmethod
    def forward(frac, lattice, inverse, valid, dfrac, dmetric, cutoff, radial_count, dtype, joint, mirror,
                unit_angular, bloch_c2=False):
        batch, atoms, _ = frac.shape
        output = torch.empty(batch, atoms, atoms, 4 * radial_count, device=frac.device, dtype=dtype)
        tangent = torch.empty_like(output) if dfrac is not None else None
        angular = torch.empty(batch, atoms, atoms, 12, device=frac.device, dtype=torch.float32)
        angular_tangent = torch.empty_like(angular) if dfrac is not None else None
        minimum = torch.empty(batch, atoms, atoms, 3, device=frac.device, dtype=torch.float64) if joint else None
        distance = torch.empty(batch, atoms, atoms, device=frac.device, dtype=torch.float64) if joint else None
        pairs = atoms * (atoms + 1) // 2 if mirror else atoms * atoms
        _periodic_rbf[(triton.cdiv(pairs, 4), batch)](
            frac, lattice, inverse, valid, tangent if dfrac is not None else output,
            minimum, distance, angular_tangent if dfrac is not None else angular,
            atoms, radial_count, cutoff, 4, 32, triton.next_power_of_2(radial_count),
            dfrac, dmetric, TANGENT=dfrac is not None, JOINT=joint, primal=output,
            angular_primal=angular, MIRROR=mirror, UNIT_ANGULAR=unit_angular, BLOCH_C2=bloch_c2, num_warps=4)
        return output, minimum, distance, tangent, angular, angular_tangent

    @staticmethod
    def setup_context(ctx, inputs, output):
        if inputs[9]:
            ctx.mark_non_differentiable(output[1], output[2])


def periodic_features(frac, lattice, metric, inverse, valid, cutoff, radial_count, dtype, joint,
                     mirror=False, unit_angular=False, bloch_c2=False):
    """Sum RBF and solid-harmonic moments over every periodic image inside cutoff."""
    # Unpack before the custom op so primal and tangent share one image enumeration.
    frac, dfrac = torch.autograd.forward_ad.unpack_dual(frac.contiguous())
    metric, dmetric = torch.autograd.forward_ad.unpack_dual(metric.contiguous())
    differentiate = dfrac is not None or dmetric is not None
    if differentiate:
        # A fixed argument contributes a zero tangent, including cell-only and coordinate-only JVPs.
        dfrac = torch.zeros_like(frac) if dfrac is None else dfrac
        dmetric = torch.zeros_like(metric) if dmetric is None else dmetric
    # Cell derivatives enter through G; the search frame and integer image bounds stay primal.
    lattice, _ = torch.autograd.forward_ad.unpack_dual(lattice.contiguous())
    inverse, _ = torch.autograd.forward_ad.unpack_dual(inverse.contiguous())
    output, minimum, distance, tangent, angular, angular_tangent = _PeriodicGeometry.apply(frac, lattice.contiguous(),
        inverse.contiguous(), valid.contiguous(), dfrac, dmetric, cutoff, radial_count, dtype, joint, mirror,
        unit_angular, bloch_c2)
    if differentiate:
        output = torch.autograd.forward_ad.make_dual(output, tangent)
        angular = torch.autograd.forward_ad.make_dual(angular, angular_tangent)
    return output, minimum, distance, angular


@triton.jit
def _short_contacts(frac, lattice, valid, constructible, first, present,
                   N: tl.constexpr, radius: tl.constexpr, SELF_IMAGES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    source, target = pair // N, pair % N
    mask = pair < N * N
    active = mask & (source < target)
    if SELF_IMAGES:
        active |= mask & (source == target) & (source == tl.load(first + row))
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
        # Nonzero self images must also satisfy the unchanged validity threshold.
        k0 = tl.ceil(radius * tl.sqrt(u0 * u0 + u1 * u1 + u2 * u2) / volume).to(tl.int32)
        k1 = tl.ceil(radius * tl.sqrt(v0 * v0 + v1 * v1 + v2 * v2) / volume).to(tl.int32)
        k2 = tl.ceil(radius * tl.sqrt(w0 * w0 + w1 * w1 + w2 * w2) / volume).to(tl.int32)
        contact = tl.full((BLOCK,), False, tl.int1)
        for s0 in range(-k0, k0 + 1):
            for s1 in range(-k1, k1 + 1):
                for s2 in range(-k2, k2 + 1):
                    x, y, z = dx + s0, dy + s1, dz + s2
                    rx, ry, rz = x * a0 + y * b0 + z * c0, x * a1 + y * b1 + z * c1, x * a2 + y * b2 + z * c2
                    inside = active & (rx * rx + ry * ry + rz * rz < radius * radius)
                    contact |= inside & ~((source == target) & (s0 == 0) & (s1 == 0) & (s2 == 0))
        if tl.sum(contact.to(tl.int32), 0) > 0:
            tl.atomic_or(present + row, 1, sem="relaxed")


def geometry_validity(frac, lattice, valid, min_distance, *, self_images=True, constructible=None):
    frac, lattice = frac.double().contiguous(), lattice.double().contiguous()
    if constructible is None:
        constructible = lattice_validity(lattice) & torch.isfinite(frac).all(dim=(-2, -1))
    present = torch.zeros(len(frac), device=frac.device, dtype=torch.int32)
    first = valid.to(torch.int8).argmax(1) if self_images else None
    atoms = frac.shape[1]
    _short_contacts[(triton.cdiv(atoms * atoms, 128), len(frac))](
        frac, lattice, valid.contiguous(), constructible, first, present, atoms, min_distance, self_images, BLOCK=128)
    return constructible & present.eq(0)
