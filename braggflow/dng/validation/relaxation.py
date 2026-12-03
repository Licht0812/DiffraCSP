"""NequIP loading and batched float64 FIRE with a GPU Fréchet cell filter."""
from __future__ import annotations

import warnings
from collections import defaultdict

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _multiply(a, b):
    return tl.sum(a[:, :, None] * b[None, :, :], axis=1)


@triton.jit
def _exponential(A, E, R, L, DERIVATIVE: tl.constexpr):
    batch = tl.program_id(0)
    row, col = tl.arange(0, 4)[:, None], tl.arange(0, 4)[None, :]
    mask = (row < 3) & (col < 3)
    index = batch * 9 + row * 3 + col
    a = tl.load(A + index, mask, 0)
    # Scaling is chosen independently on the GPU for each 3x3 matrix.
    norm = tl.max(tl.sum(tl.abs(a), axis=0), axis=0)
    squares = tl.maximum(0, tl.ceil(tl.log2(tl.maximum(norm * 2, 1).to(tl.float32)))).to(tl.int32)
    scale = tl.exp2(-squares.to(tl.float32)).to(a.dtype)
    a = a * scale
    term = ((row == col) & mask).to(a.dtype)
    result = term
    if DERIVATIVE:
        e = tl.load(E + index, mask, 0) * scale
        derivative = tl.full((4, 4), 0, a.dtype)
        total = derivative
    # ||A / 2**s||_1 <= 1/2; 18 Taylor terms resolve float64 roundoff.
    for order in range(1, 19):
        if DERIVATIVE:
            derivative = (_multiply(derivative, a) + _multiply(term, e)) / order
            total += derivative
        term = _multiply(term, a) / order
        result += term
    for _ in range(squares):
        if DERIVATIVE:
            total = _multiply(result, total) + _multiply(total, result)
        result = _multiply(result, result)
    tl.store(R + index, result, mask)
    if DERIVATIVE:
        tl.store(L + index, total, mask)


@triton.jit
def _pack_csr_neighbors_kernel(
    nbr_mat_ptr,
    nbr_shift_ptr,
    num_nbr_ptr,
    nbr_ptr_ptr,
    edges_out_ptr,
    shifts_out_ptr,
    total_atoms,
    total_edges,
    max_neighbors,
    BLOCK_K: tl.constexpr,
):
    """Pack each atom’s neighbors into its CSR interval."""
    atom = tl.program_id(0)
    if atom >= total_atoms:
        return
    cnt = tl.load(num_nbr_ptr + atom)
    start = tl.load(nbr_ptr_ptr + atom)
    atom_i64 = atom.to(tl.int64)
    row_mat_base = atom * max_neighbors
    for off in range(0, cnt, BLOCK_K):
        k = off + tl.arange(0, BLOCK_K)
        m = k < cnt
        j = tl.load(nbr_mat_ptr + row_mat_base + k, mask=m, other=0).to(tl.int64)
        out_idx = start + k
        tl.store(edges_out_ptr + out_idx, atom_i64, mask=m)
        tl.store(edges_out_ptr + total_edges + out_idx, j, mask=m)
        s_base = (row_mat_base + k) * 3
        o_base = out_idx * 3
        sx = tl.load(nbr_shift_ptr + s_base, mask=m, other=0).to(tl.float64)
        sy = tl.load(nbr_shift_ptr + s_base + 1, mask=m, other=0).to(tl.float64)
        sz = tl.load(nbr_shift_ptr + s_base + 2, mask=m, other=0).to(tl.float64)
        tl.store(shifts_out_ptr + o_base, sx, mask=m)
        tl.store(shifts_out_ptr + o_base + 1, sy, mask=m)
        tl.store(shifts_out_ptr + o_base + 2, sz, mask=m)


def matrix_exp(a):
    a = a.contiguous()
    result = torch.empty_like(a)
    _exponential[(len(a),)](a, a, result, result, False, num_warps=1)
    return result


def frechet_adjoint(a, gradient):
    # <G, Dexp_A[E]> = <Dexp_(A.T)[G], E>: one direction replaces nine.
    a, gradient = a.mT.contiguous(), gradient.contiguous()
    result, derivative = torch.empty_like(a), torch.empty_like(a)
    _exponential[(len(a),)](a, gradient, result, derivative, True, num_warps=1)
    return derivative


@triton.jit
def _isfinite_f64(x):
    return (x == x) & (tl.abs(x) != float("inf"))


@triton.jit
def _fire_pre_kernel(
    energy_ptr,
    force_ptr,
    stress_ptr,
    atom_ptr_ptr,
    counts_ptr,
    failed_finite_ptr,
    failed_force_ptr,
    failed_out_ptr,
    deformation_ptr,
    col_cell_ptr,
    log_pos_ptr,
    inverse_out_ptr,
    a_scaled_out_ptr,
    grad_arg_out_ptr,
    BLOCK_A: tl.constexpr,
):
    sys = tl.program_id(0)
    a0 = tl.load(atom_ptr_ptr + sys)
    cnt = tl.load(counts_ptr + sys)
    cnt_f = cnt.to(tl.float64)

    e_val = tl.load(energy_ptr + sys).to(tl.float64)
    s_base = stress_ptr + sys * 9
    s00 = tl.load(s_base + 0).to(tl.float64)
    s01 = tl.load(s_base + 1).to(tl.float64)
    s02 = tl.load(s_base + 2).to(tl.float64)
    s10 = tl.load(s_base + 3).to(tl.float64)
    s11 = tl.load(s_base + 4).to(tl.float64)
    s12 = tl.load(s_base + 5).to(tl.float64)
    s20 = tl.load(s_base + 6).to(tl.float64)
    s21 = tl.load(s_base + 7).to(tl.float64)
    s22 = tl.load(s_base + 8).to(tl.float64)

    fin = (
        _isfinite_f64(e_val)
        & _isfinite_f64(s00) & _isfinite_f64(s01) & _isfinite_f64(s02)
        & _isfinite_f64(s10) & _isfinite_f64(s11) & _isfinite_f64(s12)
        & _isfinite_f64(s20) & _isfinite_f64(s21) & _isfinite_f64(s22)
    )
    max_f = tl.full((), 0.0, tl.float64)
    for off in range(0, cnt, BLOCK_A):
        k = off + tl.arange(0, BLOCK_A)
        m = k < cnt
        fb = force_ptr + (a0 + k) * 3
        fx = tl.load(fb + 0, mask=m, other=0.0).to(tl.float64)
        fy = tl.load(fb + 1, mask=m, other=0.0).to(tl.float64)
        fz = tl.load(fb + 2, mask=m, other=0.0).to(tl.float64)
        f_ok = (~m) | (_isfinite_f64(fx) & _isfinite_f64(fy) & _isfinite_f64(fz))
        fin = fin & (tl.sum((~f_ok).to(tl.int32), axis=0) == 0)
        fn = tl.where(m, libdevice.sqrt(fx * fx + fy * fy + fz * fz), 0.0)
        max_f = tl.maximum(max_f, tl.max(fn, axis=0))

    ff = tl.load(failed_finite_ptr + sys) | (~fin)
    ffrc = tl.load(failed_force_ptr + sys) | (max_f > tl.full((), 1e6, tl.float64))
    fail = ff | ffrc
    tl.store(failed_finite_ptr + sys, ff)
    tl.store(failed_force_ptr + sys, ffrc)
    tl.store(failed_out_ptr + sys, fail)

    zero64 = tl.full((), 0.0, tl.float64)
    if fail:
        for ii in tl.static_range(9):
            tl.store(s_base + ii, zero64)
        for off in range(0, cnt, BLOCK_A):
            k = off + tl.arange(0, BLOCK_A)
            m = k < cnt
            fb = force_ptr + (a0 + k) * 3
            tl.store(fb + 0, zero64, mask=m)
            tl.store(fb + 1, zero64, mask=m)
            tl.store(fb + 2, zero64, mask=m)
    s00 = tl.where(fail, zero64, s00); s01 = tl.where(fail, zero64, s01); s02 = tl.where(fail, zero64, s02)
    s10 = tl.where(fail, zero64, s10); s11 = tl.where(fail, zero64, s11); s12 = tl.where(fail, zero64, s12)
    s20 = tl.where(fail, zero64, s20); s21 = tl.where(fail, zero64, s21); s22 = tl.where(fail, zero64, s22)

    d_base = deformation_ptr + sys * 9
    d00 = tl.load(d_base + 0); d01 = tl.load(d_base + 1); d02 = tl.load(d_base + 2)
    d10 = tl.load(d_base + 3); d11 = tl.load(d_base + 4); d12 = tl.load(d_base + 5)
    d20 = tl.load(d_base + 6); d21 = tl.load(d_base + 7); d22 = tl.load(d_base + 8)
    ic00 = d11 * d22 - d12 * d21
    ic01 = d02 * d21 - d01 * d22
    ic02 = d01 * d12 - d02 * d11
    ic10 = d12 * d20 - d10 * d22
    ic11 = d00 * d22 - d02 * d20
    ic12 = d02 * d10 - d00 * d12
    ic20 = d10 * d21 - d11 * d20
    ic21 = d01 * d20 - d00 * d21
    ic22 = d00 * d11 - d01 * d10
    det_d = d00 * ic00 + d01 * ic10 + d02 * ic20
    inv_det_d = tl.where(tl.abs(det_d) > 1e-30, 1.0 / det_d, 0.0)
    i00 = ic00 * inv_det_d; i01 = ic01 * inv_det_d; i02 = ic02 * inv_det_d
    i10 = ic10 * inv_det_d; i11 = ic11 * inv_det_d; i12 = ic12 * inv_det_d
    i20 = ic20 * inv_det_d; i21 = ic21 * inv_det_d; i22 = ic22 * inv_det_d

    ib = inverse_out_ptr + sys * 9
    tl.store(ib + 0, i00); tl.store(ib + 1, i01); tl.store(ib + 2, i02)
    tl.store(ib + 3, i10); tl.store(ib + 4, i11); tl.store(ib + 5, i12)
    tl.store(ib + 6, i20); tl.store(ib + 7, i21); tl.store(ib + 8, i22)

    cb = col_cell_ptr + sys * 9
    c00 = tl.load(cb + 0); c01 = tl.load(cb + 1); c02 = tl.load(cb + 2)
    c10 = tl.load(cb + 3); c11 = tl.load(cb + 4); c12 = tl.load(cb + 5)
    c20 = tl.load(cb + 6); c21 = tl.load(cb + 7); c22 = tl.load(cb + 8)
    det_c = c00 * (c11 * c22 - c12 * c21) - c01 * (c10 * c22 - c12 * c20) + c02 * (c10 * c21 - c11 * c20)
    nd = -det_c
    v00 = nd * s00; v01 = nd * s01; v02 = nd * s02
    v10 = nd * s10; v11 = nd * s11; v12 = nd * s12
    v20 = nd * s20; v21 = nd * s21; v22 = nd * s22

    # grad_arg = virial @ inverse.T
    gb = grad_arg_out_ptr + sys * 9
    tl.store(gb + 0, v00 * i00 + v01 * i01 + v02 * i02)
    tl.store(gb + 1, v00 * i10 + v01 * i11 + v02 * i12)
    tl.store(gb + 2, v00 * i20 + v01 * i21 + v02 * i22)
    tl.store(gb + 3, v10 * i00 + v11 * i01 + v12 * i02)
    tl.store(gb + 4, v10 * i10 + v11 * i11 + v12 * i12)
    tl.store(gb + 5, v10 * i20 + v11 * i21 + v12 * i22)
    tl.store(gb + 6, v20 * i00 + v21 * i01 + v22 * i02)
    tl.store(gb + 7, v20 * i10 + v21 * i11 + v22 * i12)
    tl.store(gb + 8, v20 * i20 + v21 * i21 + v22 * i22)

    inv_cnt = 1.0 / cnt_f
    lpb = log_pos_ptr + sys * 9
    ab = a_scaled_out_ptr + sys * 9
    for ii in tl.static_range(9):
        tl.store(ab + ii, tl.load(lpb + ii) * inv_cnt)


@triton.jit
def _fire_post_kernel(
    force_ptr,
    cell_force_raw_ptr,
    velocity_ptr,
    cell_vel_ptr,
    dt_ptr,
    alpha_ptr,
    pos_steps_ptr,
    failed_ptr,
    inverse_ptr,
    positions_ptr,
    log_pos_ptr,
    a_scaled_out_ptr,
    unstrained_out_ptr,
    atom_ptr_ptr,
    counts_ptr,
    STEP_GT_ZERO: tl.constexpr,
    BLOCK_A: tl.constexpr,
):
    sys = tl.program_id(0)
    a0 = tl.load(atom_ptr_ptr + sys)
    cnt = tl.load(counts_ptr + sys)
    inv_cnt = 1.0 / cnt.to(tl.float64)

    cfb = cell_force_raw_ptr + sys * 9
    cf0 = tl.load(cfb + 0) * inv_cnt; cf1 = tl.load(cfb + 1) * inv_cnt; cf2 = tl.load(cfb + 2) * inv_cnt
    cf3 = tl.load(cfb + 3) * inv_cnt; cf4 = tl.load(cfb + 4) * inv_cnt; cf5 = tl.load(cfb + 5) * inv_cnt
    cf6 = tl.load(cfb + 6) * inv_cnt; cf7 = tl.load(cfb + 7) * inv_cnt; cf8 = tl.load(cfb + 8) * inv_cnt

    cvb = cell_vel_ptr + sys * 9
    cv0 = tl.load(cvb + 0); cv1 = tl.load(cvb + 1); cv2 = tl.load(cvb + 2)
    cv3 = tl.load(cvb + 3); cv4 = tl.load(cvb + 4); cv5 = tl.load(cvb + 5)
    cv6 = tl.load(cvb + 6); cv7 = tl.load(cvb + 7); cv8 = tl.load(cvb + 8)

    dt_s = tl.load(dt_ptr + sys)
    alp_s = tl.load(alpha_ptr + sys)
    fail_s = tl.load(failed_ptr + sys)
    positive = tl.full((), True, tl.int1)
    mixing = tl.full((), 0.0, tl.float64)

    if STEP_GT_ZERO:
        f_dot_v = tl.full((), 0.0, tl.float64)
        v_sq = tl.full((), 0.0, tl.float64)
        f_sq = tl.full((), 0.0, tl.float64)
        for off in range(0, cnt, BLOCK_A):
            k = off + tl.arange(0, BLOCK_A)
            m = k < cnt
            fb = force_ptr + (a0 + k) * 3
            vb = velocity_ptr + (a0 + k) * 3
            fx = tl.load(fb + 0, mask=m, other=0.0); fy = tl.load(fb + 1, mask=m, other=0.0); fz = tl.load(fb + 2, mask=m, other=0.0)
            vx = tl.load(vb + 0, mask=m, other=0.0); vy = tl.load(vb + 1, mask=m, other=0.0); vz = tl.load(vb + 2, mask=m, other=0.0)
            f_dot_v += tl.sum(fx * vx + fy * vy + fz * vz, axis=0)
            v_sq += tl.sum(vx * vx + vy * vy + vz * vz, axis=0)
            f_sq += tl.sum(fx * fx + fy * fy + fz * fz, axis=0)

        c_dot = cf0 * cv0 + cf1 * cv1 + cf2 * cv2 + cf3 * cv3 + cf4 * cv4 + cf5 * cv5 + cf6 * cv6 + cf7 * cv7 + cf8 * cv8
        cv_sq = cv0 * cv0 + cv1 * cv1 + cv2 * cv2 + cv3 * cv3 + cv4 * cv4 + cv5 * cv5 + cv6 * cv6 + cv7 * cv7 + cv8 * cv8
        cf_sq = cf0 * cf0 + cf1 * cf1 + cf2 * cf2 + cf3 * cf3 + cf4 * cf4 + cf5 * cf5 + cf6 * cf6 + cf7 * cf7 + cf8 * cf8

        f64_zero = tl.full((), 0.0, tl.float64)
        f64_one = tl.full((), 1.0, tl.float64)
        f64_1p1 = tl.full((), 1.1, tl.float64)
        f64_0p5 = tl.full((), 0.5, tl.float64)
        f64_0p99 = tl.full((), 0.99, tl.float64)
        f64_0p1 = tl.full((), 0.1, tl.float64)
        f64_eps = tl.full((), 1e-16, tl.float64)

        power = f_dot_v + c_dot
        positive = power > f64_zero
        psteps = tl.load(pos_steps_ptr + sys)
        inc = positive & (psteps > 5)
        dt_s = tl.where(positive, tl.where(inc, tl.minimum(dt_s * f64_1p1, f64_one), dt_s), dt_s * f64_0p5)
        alp_s = tl.where(positive, tl.where(inc, alp_s * f64_0p99, alp_s), f64_0p1)
        psteps = tl.where(positive, psteps + 1, 0)
        tl.store(dt_ptr + sys, dt_s)
        tl.store(alpha_ptr + sys, alp_s)
        tl.store(pos_steps_ptr + sys, psteps)

        vnorm = libdevice.sqrt(v_sq + cv_sq)
        fnorm = libdevice.sqrt(f_sq + cf_sq)
        mixing = vnorm / (fnorm + f64_eps)
        om = f64_one - alp_s
        am = alp_s * mixing
        cv0 = tl.where(positive, om * cv0 + am * cf0, f64_zero)
        cv1 = tl.where(positive, om * cv1 + am * cf1, f64_zero)
        cv2 = tl.where(positive, om * cv2 + am * cf2, f64_zero)
        cv3 = tl.where(positive, om * cv3 + am * cf3, f64_zero)
        cv4 = tl.where(positive, om * cv4 + am * cf4, f64_zero)
        cv5 = tl.where(positive, om * cv5 + am * cf5, f64_zero)
        cv6 = tl.where(positive, om * cv6 + am * cf6, f64_zero)
        cv7 = tl.where(positive, om * cv7 + am * cf7, f64_zero)
        cv8 = tl.where(positive, om * cv8 + am * cf8, f64_zero)

    cv0 += cf0 * dt_s; cv1 += cf1 * dt_s; cv2 += cf2 * dt_s
    cv3 += cf3 * dt_s; cv4 += cf4 * dt_s; cv5 += cf5 * dt_s
    cv6 += cf6 * dt_s; cv7 += cf7 * dt_s; cv8 += cf8 * dt_s
    tl.store(cvb + 0, cv0); tl.store(cvb + 1, cv1); tl.store(cvb + 2, cv2)
    tl.store(cvb + 3, cv3); tl.store(cvb + 4, cv4); tl.store(cvb + 5, cv5)
    tl.store(cvb + 6, cv6); tl.store(cvb + 7, cv7); tl.store(cvb + 8, cv8)

    dc0 = cv0 * dt_s; dc1 = cv1 * dt_s; dc2 = cv2 * dt_s
    dc3 = cv3 * dt_s; dc4 = cv4 * dt_s; dc5 = cv5 * dt_s
    dc6 = cv6 * dt_s; dc7 = cv7 * dt_s; dc8 = cv8 * dt_s
    dc_sq = dc0 * dc0 + dc1 * dc1 + dc2 * dc2 + dc3 * dc3 + dc4 * dc4 + dc5 * dc5 + dc6 * dc6 + dc7 * dc7 + dc8 * dc8

    f64_0p2 = tl.full((), 0.2, tl.float64)
    f64_one2 = tl.full((), 1.0, tl.float64)
    f64_zero2 = tl.full((), 0.0, tl.float64)
    f64_eps2 = tl.full((), 1e-16, tl.float64)
    dr_sq = tl.full((), 0.0, tl.float64)
    om_a = f64_one2 - alp_s
    am_a = alp_s * mixing
    for off in range(0, cnt, BLOCK_A):
        k = off + tl.arange(0, BLOCK_A)
        m = k < cnt
        fb = force_ptr + (a0 + k) * 3
        vb = velocity_ptr + (a0 + k) * 3
        fx = tl.load(fb + 0, mask=m, other=0.0); fy = tl.load(fb + 1, mask=m, other=0.0); fz = tl.load(fb + 2, mask=m, other=0.0)
        vx = tl.load(vb + 0, mask=m, other=0.0); vy = tl.load(vb + 1, mask=m, other=0.0); vz = tl.load(vb + 2, mask=m, other=0.0)
        if STEP_GT_ZERO:
            vx = tl.where(positive, om_a * vx + am_a * fx, f64_zero2)
            vy = tl.where(positive, om_a * vy + am_a * fy, f64_zero2)
            vz = tl.where(positive, om_a * vz + am_a * fz, f64_zero2)
        vx = vx + fx * dt_s
        vy = vy + fy * dt_s
        vz = vz + fz * dt_s
        tl.store(vb + 0, vx, mask=m)
        tl.store(vb + 1, vy, mask=m)
        tl.store(vb + 2, vz, mask=m)
        drx = tl.where(m, vx * dt_s, f64_zero2)
        dry = tl.where(m, vy * dt_s, f64_zero2)
        drz = tl.where(m, vz * dt_s, f64_zero2)
        dr_sq += tl.sum(drx * drx + dry * dry + drz * drz, axis=0)

    length = libdevice.sqrt(dr_sq + dc_sq)
    scale = tl.where(length > f64_0p2, f64_0p2 / (length + f64_eps2), f64_one2)
    scale = tl.where(fail_s, f64_zero2, scale)

    lpb = log_pos_ptr + sys * 9
    ab = a_scaled_out_ptr + sys * 9
    lp0 = tl.load(lpb + 0) + dc0 * scale; lp1 = tl.load(lpb + 1) + dc1 * scale; lp2 = tl.load(lpb + 2) + dc2 * scale
    lp3 = tl.load(lpb + 3) + dc3 * scale; lp4 = tl.load(lpb + 4) + dc4 * scale; lp5 = tl.load(lpb + 5) + dc5 * scale
    lp6 = tl.load(lpb + 6) + dc6 * scale; lp7 = tl.load(lpb + 7) + dc7 * scale; lp8 = tl.load(lpb + 8) + dc8 * scale
    tl.store(lpb + 0, lp0); tl.store(lpb + 1, lp1); tl.store(lpb + 2, lp2)
    tl.store(lpb + 3, lp3); tl.store(lpb + 4, lp4); tl.store(lpb + 5, lp5)
    tl.store(lpb + 6, lp6); tl.store(lpb + 7, lp7); tl.store(lpb + 8, lp8)
    tl.store(ab + 0, lp0 * inv_cnt); tl.store(ab + 1, lp1 * inv_cnt); tl.store(ab + 2, lp2 * inv_cnt)
    tl.store(ab + 3, lp3 * inv_cnt); tl.store(ab + 4, lp4 * inv_cnt); tl.store(ab + 5, lp5 * inv_cnt)
    tl.store(ab + 6, lp6 * inv_cnt); tl.store(ab + 7, lp7 * inv_cnt); tl.store(ab + 8, lp8 * inv_cnt)

    ib = inverse_ptr + sys * 9
    i00 = tl.load(ib + 0); i01 = tl.load(ib + 1); i02 = tl.load(ib + 2)
    i10 = tl.load(ib + 3); i11 = tl.load(ib + 4); i12 = tl.load(ib + 5)
    i20 = tl.load(ib + 6); i21 = tl.load(ib + 7); i22 = tl.load(ib + 8)
    dt_sc = dt_s * scale
    for off in range(0, cnt, BLOCK_A):
        k = off + tl.arange(0, BLOCK_A)
        m = k < cnt
        pb = positions_ptr + (a0 + k) * 3
        vb = velocity_ptr + (a0 + k) * 3
        ub = unstrained_out_ptr + (a0 + k) * 3
        px = tl.load(pb + 0, mask=m, other=0.0); py = tl.load(pb + 1, mask=m, other=0.0); pz = tl.load(pb + 2, mask=m, other=0.0)
        vx = tl.load(vb + 0, mask=m, other=0.0); vy = tl.load(vb + 1, mask=m, other=0.0); vz = tl.load(vb + 2, mask=m, other=0.0)
        ux = i00 * px + i01 * py + i02 * pz + vx * dt_sc
        uy = i10 * px + i11 * py + i12 * pz + vy * dt_sc
        uz = i20 * px + i21 * py + i22 * pz + vz * dt_sc
        tl.store(ub + 0, ux, mask=m)
        tl.store(ub + 1, uy, mask=m)
        tl.store(ub + 2, uz, mask=m)


@triton.jit
def _apply_deformation_kernel(
    deformation_ptr,
    reference_ptr,
    col_cell_ptr,
    row_cell_ptr,
    unstrained_ptr,
    positions_ptr,
    atom_ptr_ptr,
    counts_ptr,
    BLOCK_A: tl.constexpr,
):
    sys = tl.program_id(0)
    db = deformation_ptr + sys * 9
    rb = reference_ptr + sys * 9
    cb = col_cell_ptr + sys * 9
    rcb = row_cell_ptr + sys * 9
    d00 = tl.load(db + 0); d01 = tl.load(db + 1); d02 = tl.load(db + 2)
    d10 = tl.load(db + 3); d11 = tl.load(db + 4); d12 = tl.load(db + 5)
    d20 = tl.load(db + 6); d21 = tl.load(db + 7); d22 = tl.load(db + 8)
    r00 = tl.load(rb + 0); r01 = tl.load(rb + 1); r02 = tl.load(rb + 2)
    r10 = tl.load(rb + 3); r11 = tl.load(rb + 4); r12 = tl.load(rb + 5)
    r20 = tl.load(rb + 6); r21 = tl.load(rb + 7); r22 = tl.load(rb + 8)

    c00 = d00 * r00 + d01 * r10 + d02 * r20
    c01 = d00 * r01 + d01 * r11 + d02 * r21
    c02 = d00 * r02 + d01 * r12 + d02 * r22
    c10 = d10 * r00 + d11 * r10 + d12 * r20
    c11 = d10 * r01 + d11 * r11 + d12 * r21
    c12 = d10 * r02 + d11 * r12 + d12 * r22
    c20 = d20 * r00 + d21 * r10 + d22 * r20
    c21 = d20 * r01 + d21 * r11 + d22 * r21
    c22 = d20 * r02 + d21 * r12 + d22 * r22

    tl.store(cb + 0, c00); tl.store(cb + 1, c01); tl.store(cb + 2, c02)
    tl.store(cb + 3, c10); tl.store(cb + 4, c11); tl.store(cb + 5, c12)
    tl.store(cb + 6, c20); tl.store(cb + 7, c21); tl.store(cb + 8, c22)
    # row_cell = col_cell.T stored contiguously
    tl.store(rcb + 0, c00); tl.store(rcb + 1, c10); tl.store(rcb + 2, c20)
    tl.store(rcb + 3, c01); tl.store(rcb + 4, c11); tl.store(rcb + 5, c21)
    tl.store(rcb + 6, c02); tl.store(rcb + 7, c12); tl.store(rcb + 8, c22)

    a0 = tl.load(atom_ptr_ptr + sys)
    cnt = tl.load(counts_ptr + sys)
    for off in range(0, cnt, BLOCK_A):
        k = off + tl.arange(0, BLOCK_A)
        m = k < cnt
        ub = unstrained_ptr + (a0 + k) * 3
        pb = positions_ptr + (a0 + k) * 3
        ux = tl.load(ub + 0, mask=m, other=0.0)
        uy = tl.load(ub + 1, mask=m, other=0.0)
        uz = tl.load(ub + 2, mask=m, other=0.0)
        # positions = unstrained_shifted @ deformation.T
        tl.store(pb + 0, ux * d00 + uy * d01 + uz * d02, mask=m)
        tl.store(pb + 1, ux * d10 + uy * d11 + uz * d12, mask=m)
        tl.store(pb + 2, ux * d20 + uy * d21 + uz * d22, mask=m)


class FrechetRelaxer:
    def __init__(self, calculator):
        self.calculator = calculator

    def _relax_tensors(
        self,
        row_cells: torch.Tensor,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        counts_long: torch.Tensor,
        steps: int = 200,
    ):
        from nequip.data import AtomicDataDict as keys
        from nequip.data.transforms import NeighborListTransform
        from nvalchemiops.neighborlist import (
            allocate_cell_list,
            batch_build_cell_list,
            batch_query_cell_list,
            estimate_batch_cell_list_sizes,
        )

        device = self.calculator.device
        dtype = self.calculator.dtype
        systems = int(counts_long.shape[0])
        total_atoms = int(positions.shape[0])
        row_cell = row_cells.to(device=device, dtype=dtype).contiguous()
        col_cell = row_cell.mT.contiguous()
        positions = positions.to(device=device, dtype=dtype).contiguous()
        atomic_numbers = atomic_numbers.to(device=device, dtype=torch.int32)
        counts_long = counts_long.to(device=device, dtype=torch.long).contiguous()
        atom_ptr = torch.zeros(systems + 1, device=device, dtype=torch.long)
        torch.cumsum(counts_long, dim=0, out=atom_ptr[1:])
        batch = torch.repeat_interleave(torch.arange(systems, device=device, dtype=torch.long), counts_long)
        pbc = torch.ones((systems, 3), device=device, dtype=torch.bool)

        data = {
            keys.ATOMIC_NUMBERS_KEY: atomic_numbers,
            keys.BATCH_KEY: batch,
            keys.NUM_NODES_KEY: counts_long,
            keys.PBC_KEY: pbc,
        }
        neighbors = None
        for transform in self.calculator.transforms:
            if isinstance(transform, NeighborListTransform):
                neighbors = transform
            else:
                data = transform(data)
        neighbor_batch = batch.to(torch.int32)
        cutoff = float(neighbors.r_max)

        init_cells, init_rad = estimate_batch_cell_list_sizes(row_cell, pbc, cutoff)
        nl_state = {"max_nbr": 512, "max_cells": max(int(init_cells * 2), systems * 16, 16)}
        nbr_mat = torch.empty((total_atoms, nl_state["max_nbr"]), dtype=torch.int32, device=device)
        nbr_shifts = torch.empty((total_atoms, nl_state["max_nbr"], 3), dtype=torch.int32, device=device)
        num_nbr = torch.zeros((total_atoms,), dtype=torch.int32, device=device)
        nbr_ptr = torch.zeros((total_atoms + 1,), dtype=torch.int32, device=device)
        cell_cache = allocate_cell_list(total_atoms, nl_state["max_cells"], init_rad, device)

        def evaluate():
            nonlocal nbr_mat, nbr_shifts, cell_cache
            req_cells, search_rad = estimate_batch_cell_list_sizes(row_cell, pbc, cutoff)
            if req_cells > nl_state["max_cells"]:
                nl_state["max_cells"] = max(int(req_cells * 2), nl_state["max_cells"] * 2)
                cell_cache = allocate_cell_list(total_atoms, nl_state["max_cells"], search_rad, device)
            while True:
                num_nbr.zero_()
                cell_cache[0].zero_()
                cell_cache[2].zero_()
                cell_cache[3].zero_()
                cell_cache[4].zero_()
                cell_cache[5].zero_()
                cell_cache[6].zero_()
                active_cache = (cell_cache[0], search_rad, *cell_cache[2:])
                batch_build_cell_list(positions, cutoff, row_cell, pbc, neighbor_batch, *active_cache)
                batch_query_cell_list(
                    positions, row_cell, pbc, cutoff, neighbor_batch, *active_cache, nbr_mat, nbr_shifts, num_nbr, False
                )
                torch.cumsum(num_nbr, dim=0, out=nbr_ptr[1:])
                stats = torch.stack((nbr_ptr[-1], num_nbr.max() if total_atoms > 0 else nbr_ptr[0])).cpu()
                tot_e, max_k = int(stats[0]), int(stats[1])
                if max_k <= nl_state["max_nbr"]:
                    break
                nl_state["max_nbr"] = max(max_k * 2, nl_state["max_nbr"] * 2)
                nbr_mat = torch.empty((total_atoms, nl_state["max_nbr"]), dtype=torch.int32, device=device)
                nbr_shifts = torch.empty((total_atoms, nl_state["max_nbr"], 3), dtype=torch.int32, device=device)

            edges_out = torch.empty((2, tot_e), dtype=torch.int64, device=device)
            shifts_out = torch.empty((tot_e, 3), dtype=dtype, device=device)
            if tot_e > 0:
                _pack_csr_neighbors_kernel[(total_atoms,)](
                    nbr_mat,
                    nbr_shifts,
                    num_nbr,
                    nbr_ptr,
                    edges_out,
                    shifts_out,
                    total_atoms,
                    tot_e,
                    nl_state["max_nbr"],
                    BLOCK_K=64,
                    num_warps=2,
                )
            data[keys.POSITIONS_KEY] = positions
            data[keys.CELL_KEY] = row_cell
            data[keys.EDGE_INDEX_KEY] = edges_out
            data[keys.EDGE_CELL_SHIFT_KEY] = shifts_out
            if neighbors._pruner is not None:
                neighbors._pruner(data)
            output = self.calculator.model(data)
            return tuple(output[key].detach().contiguous() for key in (keys.TOTAL_ENERGY_KEY, keys.FORCE_KEY, keys.STRESS_KEY))

        reference = col_cell.clone()
        deformation = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(systems, 1, 1).contiguous()
        inverse_buf = torch.empty_like(deformation)
        a_scaled_buf = torch.empty_like(deformation)
        grad_arg_buf = torch.empty_like(deformation)
        log_position = torch.zeros_like(reference)
        velocity = torch.zeros_like(positions)
        unstrained_buf = torch.empty_like(positions)
        cell_velocity = torch.zeros_like(reference)
        dt = torch.full((systems,), 0.1, device=device, dtype=dtype)
        alpha = torch.full((systems,), 0.1, device=device, dtype=dtype)
        positive_steps = torch.zeros(systems, device=device, dtype=torch.int32)
        failed_finite = torch.zeros(systems, device=device, dtype=torch.bool)
        failed_force = torch.zeros_like(failed_finite)
        failed_buf = torch.zeros_like(failed_finite)
        energy, force, stress = evaluate()

        for step in range(steps + 1):
            with torch.no_grad():
                _fire_pre_kernel[(systems,)](
                    energy,
                    force,
                    stress,
                    atom_ptr,
                    counts_long,
                    failed_finite,
                    failed_force,
                    failed_buf,
                    deformation,
                    col_cell,
                    log_position,
                    inverse_buf,
                    a_scaled_buf,
                    grad_arg_buf,
                    BLOCK_A=32,
                    num_warps=1,
                )
                cell_force_raw = frechet_adjoint(a_scaled_buf, grad_arg_buf)
                if step == steps:
                    break
                # TorchSim 0.5.2 CellFireState uses Cartesian forces in ASE FIRE.
                _fire_post_kernel[(systems,)](
                    force,
                    cell_force_raw,
                    velocity,
                    cell_velocity,
                    dt,
                    alpha,
                    positive_steps,
                    failed_buf,
                    inverse_buf,
                    positions,
                    log_position,
                    a_scaled_buf,
                    unstrained_buf,
                    atom_ptr,
                    counts_long,
                    STEP_GT_ZERO=(step > 0),
                    BLOCK_A=32,
                    num_warps=1,
                )
                deformation = matrix_exp(a_scaled_buf)
                _apply_deformation_kernel[(systems,)](
                    deformation,
                    reference,
                    col_cell,
                    row_cell,
                    unstrained_buf,
                    positions,
                    atom_ptr,
                    counts_long,
                    BLOCK_A=32,
                    num_warps=1,
                )
            energy, force, stress = evaluate()

        final_row_cells = row_cell.detach().cpu().numpy()
        final_positions = positions.detach().cpu().numpy()
        energies = energy.view(-1).detach().cpu().numpy()
        fin_err_arr, frc_err_arr = torch.stack((failed_finite, failed_force)).cpu().numpy()
        return final_row_cells, final_positions, energies, fin_err_arr, frc_err_arr

    def relax_many(self, structures, steps):
        from pymatgen.core import Element, Lattice, Structure

        systems = len(structures)
        counts_np = np.array([len(s) for s in structures], dtype=np.int64)
        row_cells_np = np.stack([s.lattice.matrix for s in structures]).astype(np.float64, copy=False)
        pos_np = np.concatenate([s.cart_coords for s in structures], axis=0).astype(np.float64, copy=False)
        z_np = np.concatenate([[site.specie.number for site in s] for s in structures], axis=0).astype(np.int32, copy=False)

        final_cells, final_pos, energies, fin_errs, frc_errs = self._relax_tensors(
            torch.from_numpy(row_cells_np),
            torch.from_numpy(z_np),
            torch.from_numpy(pos_np),
            torch.from_numpy(counts_np),
            steps=steps,
        )
        offsets = np.zeros(systems + 1, dtype=np.int64)
        np.cumsum(counts_np, out=offsets[1:])

        survivors = []
        fail_counts = defaultdict(int)
        div_count = 0
        for idx in range(systems):
            val = float(energies[idx])
            if fin_errs[idx]:
                fail_counts["relax_non_finite"] += 1
            elif frc_errs[idx]:
                fail_counts["relax_divergence"] += 1
                div_count += 1
            elif not np.isfinite(val):
                fail_counts["relax_non_finite"] += 1
            else:
                s0, s1 = int(offsets[idx]), int(offsets[idx + 1])
                species = [Element.from_Z(int(z)) for z in z_np[s0:s1]]
                structure = Structure(
                    lattice=Lattice(final_cells[idx], pbc=(True, True, True)),
                    species=species,
                    coords=final_pos[s0:s1],
                    coords_are_cartesian=True,
                )
                survivors.append((structure, val))
        return survivors, dict(fail_counts), div_count


def make_nequip_batch_calculator(compiled_model, device):
    import torch
    from nequip.integrations.torchsim import NequIPTorchSimCalc

    previous_dtype = torch.get_default_dtype()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "(Trying to use|Defaulting to using) model type names")
            return NequIPTorchSimCalc.from_compiled_model(compile_path=str(compiled_model), device=device)
    finally:
        # NequIP model loading changes the global default dtype.
        torch.set_default_dtype(previous_dtype)


def relax_batched(relaxer, structures, steps):
    relaxations = []
    failures = defaultdict(int)
    divergence = 0

    def relax_batch(batch):
        nonlocal divergence
        try:
            survivors, batch_failures, batch_div = relaxer.relax_many(batch, steps)
        except (torch.OutOfMemoryError, torch.linalg.LinAlgError, np.linalg.LinAlgError) as exc:
            if len(batch) == 1:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                failures[f"exception:{type(exc).__name__}"] += 1
            else:
                midpoint = len(batch) // 2
                relax_batch(batch[:midpoint])
                relax_batch(batch[midpoint:])
        else:
            relaxations.extend(survivors)
            for reason, cnt in batch_failures.items():
                failures[reason] += cnt
            divergence += batch_div

    relax_batch(structures)
    return relaxations, dict(failures), divergence


def relax_raw_batch(relaxer, payload, steps: int = 200):
    """Relax packed arrays without transferring pymatgen structures between processes."""
    row_cells, z_flat, pos_flat, counts = payload
    out_cells, out_z, out_pos, out_counts, out_energies = [], [], [], [], []
    failures = defaultdict(int)
    divergence = 0

    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])

    def run_slice(sys_indices: np.ndarray):
        nonlocal divergence
        if len(sys_indices) == 0:
            return
        sub_counts = counts[sys_indices]
        sub_cells = row_cells[sys_indices]
        atom_slices = [slice(int(offsets[i]), int(offsets[i + 1])) for i in sys_indices]
        sub_z = np.concatenate([z_flat[sl] for sl in atom_slices], axis=0)
        sub_pos = np.concatenate([pos_flat[sl] for sl in atom_slices], axis=0)
        try:
            f_cells, f_pos, f_en, fin_errs, frc_errs = relaxer._relax_tensors(
                torch.from_numpy(sub_cells),
                torch.from_numpy(sub_z),
                torch.from_numpy(sub_pos),
                torch.from_numpy(sub_counts),
                steps=steps,
            )
        except (torch.OutOfMemoryError, torch.linalg.LinAlgError, np.linalg.LinAlgError) as exc:
            if len(sys_indices) == 1:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                failures[f"exception:{type(exc).__name__}"] += 1
            else:
                mid = len(sys_indices) // 2
                run_slice(sys_indices[:mid])
                run_slice(sys_indices[mid:])
            return

        sub_off = np.zeros(len(sub_counts) + 1, dtype=np.int64)
        np.cumsum(sub_counts, out=sub_off[1:])
        for idx in range(len(sub_counts)):
            val = float(f_en[idx])
            if fin_errs[idx]:
                failures["relax_non_finite"] += 1
            elif frc_errs[idx]:
                failures["relax_divergence"] += 1
                divergence += 1
            elif not np.isfinite(val):
                failures["relax_non_finite"] += 1
            else:
                a0, a1 = int(sub_off[idx]), int(sub_off[idx + 1])
                out_cells.append(f_cells[idx])
                out_z.append(sub_z[a0:a1])
                out_pos.append(f_pos[a0:a1])
                out_counts.append(int(sub_counts[idx]))
                out_energies.append(val)

    run_slice(np.arange(len(counts), dtype=np.int64))
    if out_counts:
        packed_survivors = (
            np.stack(out_cells, axis=0),
            np.concatenate(out_z, axis=0),
            np.concatenate(out_pos, axis=0),
            np.array(out_counts, dtype=np.int64),
            np.array(out_energies, dtype=np.float64),
        )
    else:
        packed_survivors = (
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )
    return packed_survivors, dict(failures), divergence
