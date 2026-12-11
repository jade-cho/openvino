// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Shared helpers of the decoder megakernel PoC (decoder_pre_attn_opt, decoder_post_attn_opt).
// Inlined into every kernel separately (no include guard), helper functions go through FUNC.
//
// int4 GEMM on XMX (DPAS i8 x i4):
// - weights [N, K] signed int4, two per byte, low nibble first; scales [N, K / MK_GS] f16, MK_GS = 128
// - activations of up to MK_TB (<= 8) tokens are quantized per token and per 128 group to int8 in
//   local memory: xq [MK_TB, K] int8, xsc [MK_TB, K / 128] f32
// - a tile is 16 rows (lane l = row r0 + l) by all tokens; DPAS M = 8 rows of A are the tokens,
//   N = 16 lanes are the rows, K = 32 per instruction. The 16 bytes of a row for one K32 step are
//   the int4 B operand of the lane as they are stored, so the weights need no repacking.
// - the K groups of a tile are split over ks sub-groups of a work-group, reduced in local memory
// - MK_X2 (decode, MK_TB == 1): residual int8, x ~ sc * (q1 + q2 / 254). q2 is stored as a second
//   row of xq (xq [2, K]) and rides in DPAS row 1, so the DPAS count is unchanged

#include "include/batch_headers/common.cl"

#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

extern void __builtin_IB_eu_thread_pause(uint);

#ifndef MK_DOT_UNROLL
#define MK_DOT_UNROLL 1
#endif

#ifndef MK_X2
#define MK_X2 0
#endif
#if MK_X2 && MK_TB > 1
#error "MK_X2 needs MK_TB == 1"
#endif

#define MK_SG (MK_LWS / 16)  // sub-groups per work-group
#ifndef MK_PREFETCH
#define MK_PREFETCH 0  // bit 0: o at start, bit 1: gate/up before barrier 1, bit 2: down before barrier 2
#endif
#ifndef MK_RED2
#define MK_RED2 1
#endif
#define MK_RB (MK_SG / MK_KS) // 16-row tiles per work-group

// Sum over the work-group. Uniform control flow required.
inline float FUNC(mk_wg_sum)(float v, __local float* tmp) {
    v = sub_group_reduce_add(v);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_local_id() == 0) {
        tmp[get_sub_group_id()] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint lane = get_sub_group_local_id();
    return sub_group_reduce_add(lane < get_num_sub_groups() ? tmp[lane] : 0.0f);
}

// rr[t] = rsqrt(mean(src[t]^2) + eps) for t < tb; src rows have n f16 values.
inline void FUNC(mk_rms_factor)(const __global half* src, int n, int tb, float eps, __local float* rr, __local float* tmp) {
    for (int t = 0; t < tb; ++t) {
        float ss = 0.0f;
        for (int i = get_local_id(0); i < n; i += get_local_size(0)) {
            const float v = src[(size_t)t * n + i];
            ss += v * v;
        }
        ss = FUNC_CALL(mk_wg_sum)(ss, tmp);
        if (get_local_id(0) == 0) {
            rr[t] = rsqrt(ss / n + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Quantizes tb rows of k values to int8 per 128 group: x = src (* rr[t] * gamma when gamma != 0).
// One sub-group per group, 8 values per lane. Ends with a work-group barrier.
inline void FUNC(mk_quant_to_local)(const __global half* src, int k, int tb, const __global half* gamma, const __local float* rr,
                                    __local char* xq, __local float* xsc) {
    const int lane = get_sub_group_local_id();
    const int ng = k / 128;
    for (int i = get_sub_group_id(); i < tb * ng; i += MK_SG) {
        const int t = i / ng;
        const int g = i % ng;
        const int o = g * 128 + lane * 8;
        float8 v = convert_float8(vload8(0, src + (size_t)t * k + o));
        if (gamma) {
            v *= rr[t] * convert_float8(vload8(0, gamma + o));
        }
        const float8 a = fabs(v);
        float m = fmax(fmax(fmax(a.s0, a.s1), fmax(a.s2, a.s3)), fmax(fmax(a.s4, a.s5), fmax(a.s6, a.s7)));
        m = sub_group_reduce_max(m);
        const float sc = m > 0.0f ? m / 127.0f : 1.0f;
        const char8 q1 = convert_char8_sat_rte(v * (1.0f / sc));
        vstore8(q1, 0, xq + t * k + o);
#if MK_X2
        vstore8(convert_char8_sat_rte((v - convert_float8(q1) * sc) * (254.0f / sc)), 0, xq + k + o);
#endif
        if (lane == 0) {
            xsc[t * ng + g] = sc;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// A operand of one K32 step: row t = token t holds int8 pair (k0 + 2 l, k0 + 2 l + 1) in lane l.
inline short8 FUNC(mk_load_a)(const __local char* xq, int k, int k0) {
    const __local ushort* p = (const __local ushort*)(xq + k0) + get_sub_group_local_id();
    short8 a = (short8)(0);
    a.s0 = as_short(p[0]);
#if MK_X2
    a.s1 = as_short(p[k / 2]);
#endif
#if MK_TB > 1
    a.s1 = as_short(p[k / 2]);
    a.s2 = as_short(p[k]);
    a.s3 = as_short(p[3 * k / 2]);
    a.s4 = as_short(p[2 * k]);
    a.s5 = as_short(p[5 * k / 2]);
    a.s6 = as_short(p[3 * k]);
    a.s7 = as_short(p[7 * k / 2]);
#endif
    return a;
}

// acc[t] += row (r0 + lane) . x[t] over the 128 groups g = ki, ki + ks, ... of k.
inline void FUNC(mk_tile_dot)(float* acc, const __global uchar* w, const __global half* s, int k, int r0, int ki, int ks,
                              const __local char* xq, const __local float* xsc) {
    const int n = r0 + get_sub_group_local_id();
    const __global uint* wr = (const __global uint*)(w + (size_t)n * (k / 2));
    const __global half* sr = s + (size_t)n * (k / 128);
    const int ng = k / 128;
    __attribute__((opencl_unroll_hint(MK_DOT_UNROLL))) for (int g = ki; g < ng; g += ks) {
        const uint16 b = vload16(0, wr + g * 16);
        const float ws = sr[g];
        int8 c = (int8)(0);
        c = intel_sub_group_i8_i4_matrix_mad_k32(FUNC_CALL(mk_load_a)(xq, k, g * 128), as_int4(b.s0123), c);
        c = intel_sub_group_i8_i4_matrix_mad_k32(FUNC_CALL(mk_load_a)(xq, k, g * 128 + 32), as_int4(b.s4567), c);
        c = intel_sub_group_i8_i4_matrix_mad_k32(FUNC_CALL(mk_load_a)(xq, k, g * 128 + 64), as_int4(b.s89ab), c);
        c = intel_sub_group_i8_i4_matrix_mad_k32(FUNC_CALL(mk_load_a)(xq, k, g * 128 + 96), as_int4(b.scdef), c);
#if MK_X2
        acc[0] += ((float)c.s0 + (float)c.s1 * (1.0f / 254.0f)) * ws * xsc[g];
#else
        acc[0] += (float)c.s0 * ws * xsc[g];
#endif
#if MK_TB > 1
        acc[1] += (float)c.s1 * ws * xsc[ng + g];
        acc[2] += (float)c.s2 * ws * xsc[2 * ng + g];
        acc[3] += (float)c.s3 * ws * xsc[3 * ng + g];
        acc[4] += (float)c.s4 * ws * xsc[4 * ng + g];
        acc[5] += (float)c.s5 * ws * xsc[5 * ng + g];
        acc[6] += (float)c.s6 * ws * xsc[6 * ng + g];
        acc[7] += (float)c.s7 * ws * xsc[7 * ng + g];
#endif
    }
}

// Two reductions (e.g. gate and up) with one barrier pair. red is [2, MK_SG, MK_TB, 16].
inline void FUNC(mk_tile_reduce2)(float* acc0, float* acc1, __local float* red, int ks) {
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    __local float* red1 = red + MK_SG * MK_TB * 16;
    for (int t = 0; t < MK_TB; ++t) {
        red[(sg * MK_TB + t) * 16 + lane] = acc0[t];
        red1[(sg * MK_TB + t) * 16 + lane] = acc1[t];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg % ks == 0) {
        for (int t = 0; t < MK_TB; ++t) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            for (int i = 0; i < ks; ++i) {
                v0 += red[((sg + i) * MK_TB + t) * 16 + lane];
                v1 += red1[((sg + i) * MK_TB + t) * 16 + lane];
            }
            acc0[t] = v0;
            acc1[t] = v1;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Prefetches the weight bytes mk_tile_dot will read for one 16-row tile (rows x k int4 matrix) into
// the cache, so the loads overlap a prologue or a grid barrier wait.
inline void FUNC(mk_prefetch_tile)(const __global uchar* w, int k, int rows, int tile, int ki, int ks, int bit) {
#if MK_PREFETCH
    if ((MK_PREFETCH & bit) == 0) {
        return;
    }
    if (tile < rows / 16) {
        for (int g = ki; g < k / 128; g += ks) {
            intel_sub_group_2d_block_prefetch_32b_16r8x1c((__global void*)w, k / 2, rows, k / 2, (int2)(g * 16, tile * 16));
            intel_sub_group_2d_block_prefetch_32b_16r8x1c((__global void*)w, k / 2, rows, k / 2, (int2)(g * 16 + 8, tile * 16));
        }
    }
#endif
}

// Sums acc over the ks sub-groups of a tile; afterwards the first sub-group of the tile (ki == 0)
// holds the totals. red is [MK_SG, MK_TB, 16]. Uniform control flow required.
inline void FUNC(mk_tile_reduce)(float* acc, __local float* red, int ks) {
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    for (int t = 0; t < MK_TB; ++t) {
        red[(sg * MK_TB + t) * 16 + lane] = acc[t];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg % ks == 0) {
        for (int t = 0; t < MK_TB; ++t) {
            float v = 0.0f;
            for (int i = 0; i < ks; ++i) {
                v += red[((sg + i) * MK_TB + t) * 16 + lane];
            }
            acc[t] = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
