// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Multi-token (prefill) stages of the decoder megakernel PoC. Prefill is compute bound, so instead
// of one persistent launch it runs a few plain launches inside the same primitive:
//   MK_OP_QUANT: x[T, K] f16 (optionally RMSNorm) -> int8 xq[T, K] + f32 scales xsc[T, K / 128]
//   MK_OP_GEMM:  y[T, N] = xq . W^T on XMX (DPAS i8 x i4) with a fused epilogue
//   MK_OP_ROPE:  q/k head RMSNorm + RoPE of the QKV GEMM output, v copy
// Weights are the plain [N, K] int4 tensors with [N, K / 128] f16 scales (see decoder_attn_common.cl).

#include "include/batch_headers/common.cl"

#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable

#define MK_OP_QUANT 0
#define MK_OP_GEMM 1
#define MK_OP_ROPE 2

#define MK_EPI_RES 0     // out = res + y
#define MK_EPI_SWIGLU 1  // out = silu(y_gate) * y_up
#define MK_EPI_STORE 2   // out = y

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

#if MK_OP == MK_OP_QUANT

// One work-group per token; one sub-group per 128 group, 8 values per lane.
REQD_SUB_GROUP_SIZE(16)
__attribute__((reqd_work_group_size(MK_LWS, 1, 1)))
KERNEL(decoder_attn_prefill)(const __global half* src,  // [T, K]
#if MK_RMS
                             const __global half* gamma,  // [K]
#endif
                             __global char* xq,           // [T, K]
                             __global float* xsc,         // [T, K / 128]
                             int ntok) {
    __local float tmp[16];
    const int t = get_group_id(0);
    const int lane = get_sub_group_local_id();
    const __global half* x = src + (size_t)t * MK_K;
#if MK_RMS
    float ss = 0.0f;
    for (int i = get_local_id(0); i < MK_K; i += MK_LWS) {
        const float v = x[i];
        ss += v * v;
    }
    const float r = rsqrt(FUNC_CALL(mk_wg_sum)(ss, tmp) / MK_K + MK_EPS);
#endif
    for (int g = get_sub_group_id(); g < MK_K / 128; g += MK_LWS / 16) {
        const int o = g * 128 + lane * 8;
        float8 v = convert_float8(vload8(0, x + o));
#if MK_RMS
        v *= r * convert_float8(vload8(0, gamma + o));
#endif
        const float8 a = fabs(v);
        float m = fmax(fmax(fmax(a.s0, a.s1), fmax(a.s2, a.s3)), fmax(fmax(a.s4, a.s5), fmax(a.s6, a.s7)));
        m = sub_group_reduce_max(m);
        const float sc = m > 0.0f ? m / 127.0f : 1.0f;
        vstore8(convert_char8_sat_rte(v * (1.0f / sc)), 0, xq + (size_t)t * MK_K + o);
        if (lane == 0) {
            xsc[(size_t)t * (MK_K / 128) + g] = sc;
        }
    }
}

#elif MK_OP == MK_OP_GEMM

#if MK_EPI == MK_EPI_SWIGLU
#define MK_NW 2  // gate and up
#else
#define MK_NW 1
#endif
#define MK_NJ (MK_NB * MK_NW)  // 16-row weight tiles per sub-group
#define MK_G (MK_K / 128)
// [K / 128, N] scales: single-weight GEMMs stage the work-group's rows in SLM once (the group loop would otherwise
// wait on a new cache line per group); gate / up has enough work per group to hide direct reads.
#define MK_ST_SLM (MK_ST && MK_NW == 1)

// Sub-group = 16 tokens (two DPAS blocks of 8) by MK_NB 16-row weight tiles (of each weight).
// Work-group = MK_SGM sub-groups stacked along the tokens, sharing the weight rows (L1 hits).
// Token blocks are the fastest grid dimension, so the work-groups that share weight rows run
// together and hit L2. A comes in with 2D block reads, which return 0 past the last token.
REQD_SUB_GROUP_SIZE(16)
__attribute__((reqd_work_group_size(16 * MK_SGM, 1, 1)))
KERNEL(decoder_attn_prefill)(const __global char* xq,    // [T, K]
                             const __global float* xsc,  // [T, K / 128]
                             const __global uchar* w,    // [N, K / 2]
                             const __global half* s,     // [N, K / 128]
#if MK_EPI == MK_EPI_SWIGLU
                             const __global uchar* w2,   // [N, K / 2] (up)
                             const __global half* s2,    // [N, K / 128]
#endif
#if MK_EPI == MK_EPI_RES
                             const __global half* res,   // [T, N]
#endif
                             __global half* out,         // [T, N]
                             int ntok) {
    const int lane = get_sub_group_local_id();
    const int m0 = (get_group_id(0) * MK_SGM + get_sub_group_id()) * 16;
    const int n0 = get_group_id(1) * MK_NB * 16;
#if MK_ST_SLM
    // Filled by all sub-groups before the ones past the last token leave.
    __local half sl_s[MK_G * MK_NJ * 16];
    // Row i = (group i / MK_NJ, tile i % MK_NJ), one block read per row; all loads issue before the stores.
    half sv[(MK_G * MK_NJ + MK_SGM - 1) / MK_SGM];
    unroll_for (int r = 0; r < (MK_G * MK_NJ + MK_SGM - 1) / MK_SGM; ++r) {
        const int i = get_sub_group_id() + r * MK_SGM;
        if (i < MK_G * MK_NJ) {
            const int jj = i % MK_NJ;
#if MK_NW == 2
            const __global half* sj = jj < MK_NB ? s : s2;
#else
            const __global half* sj = s;
#endif
            sv[r] = as_half(intel_sub_group_block_read_us((const __global ushort*)(sj + (size_t)(i / MK_NJ) * MK_N + n0 + (jj % MK_NB) * 16)));
        }
    }
    unroll_for (int r = 0; r < (MK_G * MK_NJ + MK_SGM - 1) / MK_SGM; ++r) {
        const int i = get_sub_group_id() + r * MK_SGM;
        if (i < MK_G * MK_NJ) {
            sl_s[i * 16 + lane] = sv[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    if (m0 >= ntok) {
        return;
    }
    const __global uint* wr[MK_NJ];
    const __global half* sr[MK_NJ];
    unroll_for (int j = 0; j < MK_NJ; ++j) {
        const int n = n0 + (j % MK_NB) * 16 + lane;
#if MK_NW == 2
        const __global uchar* wj = j < MK_NB ? w : w2;
        const __global half* sj = j < MK_NB ? s : s2;
#else
        const __global uchar* wj = w;
        const __global half* sj = s;
#endif
        wr[j] = (const __global uint*)(wj + (size_t)n * (MK_K / 2));
#if MK_ST
        sr[j] = sj + n;
#else
        sr[j] = sj + (size_t)n * MK_G;
#endif
    }
    const __global float* xs = xsc + (size_t)min(m0 + lane, ntok - 1) * MK_G;

    float acc[MK_NJ][16];
    unroll_for (int j = 0; j < MK_NJ; ++j) {
        unroll_for (int t = 0; t < 16; ++t) {
            acc[j][t] = 0.0f;
        }
    }

    for (int g = 0; g < MK_G; ++g) {
#if MK_ST_SLM
        float bs[MK_NJ];
        unroll_for (int j = 0; j < MK_NJ; ++j) {
            bs[j] = sl_s[(g * MK_NJ + j) * 16 + lane];
        }
#endif
        ushort a_all[2][32];
        unroll_for (int h = 0; h < 2; ++h) {
            intel_sub_group_2d_block_read_8b_16r32x2c((__global void*)xq, MK_K, ntok, MK_K, (int2)(g * 128 + h * 64, m0), a_all[h]);
        }
        int8 c[2][MK_NJ];
        unroll_for (int mb = 0; mb < 2; ++mb) {
            unroll_for (int j = 0; j < MK_NJ; ++j) {
                c[mb][j] = (int8)(0);
            }
        }
        unroll_for (int cc = 0; cc < 4; ++cc) {
            int4 b[MK_NJ];
            unroll_for (int j = 0; j < MK_NJ; ++j) {
                b[j] = as_int4(vload4(g * 4 + cc, wr[j]));
            }
            unroll_for (int mb = 0; mb < 2; ++mb) {
                short8 a;
                unroll_for (int t = 0; t < 8; ++t) {
                    a[t] = as_short(a_all[cc / 2][(cc % 2) * 16 + mb * 8 + t]);
                }
                unroll_for (int j = 0; j < MK_NJ; ++j) {
                    c[mb][j] = intel_sub_group_i8_i4_matrix_mad_k32(a, b[j], c[mb][j]);
                }
            }
        }
        const float as = xs[g];
#if !MK_ST_SLM
        float bs[MK_NJ];
        unroll_for (int j = 0; j < MK_NJ; ++j) {
            bs[j] = sr[j][(size_t)g * (MK_ST ? MK_N : 1)];
        }
#endif
        unroll_for (int mb = 0; mb < 2; ++mb) {
            unroll_for (int t = 0; t < 8; ++t) {
                const float at = sub_group_broadcast(as, mb * 8 + t);
                unroll_for (int j = 0; j < MK_NJ; ++j) {
                    acc[j][mb * 8 + t] = fma((float)c[mb][j][t] * at, bs[j], acc[j][mb * 8 + t]);
                }
            }
        }
    }

    unroll_for (int t = 0; t < 16; ++t) {
        if (m0 + t < ntok) {
            unroll_for (int j = 0; j < MK_NB; ++j) {
                const size_t idx = (size_t)(m0 + t) * MK_N + n0 + j * 16 + lane;
#if MK_EPI == MK_EPI_RES
                out[idx] = (half)((float)res[idx] + acc[j][t]);
#elif MK_EPI == MK_EPI_SWIGLU
                const float gt = acc[j][t];
                out[idx] = (half)(gt / (1.0f + native_exp(-gt)) * acc[MK_NB + j][t]);
#else
                out[idx] = (half)acc[j][t];
#endif
            }
        }
    }
}

#elif MK_OP == MK_OP_ROPE

// One sub-group per (head, token), MK_RSG heads of the same token per work-group. Sub-group block
// reads / writes: lane l owns dimensions l + 16 j (j < 4) and their RoPE partners 64 + l + 16 j
// (MK_D == 128), so the head norm is a sub-group reduction. Heads: [0, QH) q, [QH, QH + KVH) k, then v.
#if MK_D != 128
#error "MK_OP_ROPE needs MK_D == 128"
#endif
#define MK_RD4(p) as_half4(intel_sub_group_block_read_us4((const __global ushort*)(p)))
#define MK_WR4(p, x) intel_sub_group_block_write_us4((__global ushort*)(p), as_ushort4(x))
REQD_SUB_GROUP_SIZE(16)
__attribute__((reqd_work_group_size(16 * MK_RSG, 1, 1)))
KERNEL(decoder_attn_prefill)(const __global half* qkv,      // [T, NH * D]
                             const __global half* cos_t,    // [T, D]
                             const __global half* sin_t,    // [T, D]
                             const __global half* qn_gamma, // [D]
                             const __global half* kn_gamma, // [D]
                             __global half* q_out,          // [T, QH * D]
                             __global half* k_out,          // [T, KVH * D]
                             __global half* v_out,          // [T, KVH * D]
                             int ntok) {
    const int head = get_group_id(0) * MK_RSG + get_sub_group_id();
    const int t = get_group_id(1);
    const __global half* src = qkv + (size_t)t * (MK_NH * MK_D) + head * MK_D;
    const half4 a = MK_RD4(src);
    const half4 b = MK_RD4(src + MK_D / 2);
    if (head >= MK_QH + MK_KVH) {
        __global half* dst = v_out + (size_t)t * (MK_KVH * MK_D) + (head - MK_QH - MK_KVH) * MK_D;
        MK_WR4(dst, a);
        MK_WR4(dst + MK_D / 2, b);
        return;
    }
    const float4 x0 = convert_float4(a);
    const float4 x1 = convert_float4(b);
    const float r = rsqrt(sub_group_reduce_add(dot(x0, x0) + dot(x1, x1)) / MK_D + MK_QK_EPS);
    const bool is_q = head < MK_QH;
    const __global half* gamma = is_q ? qn_gamma : kn_gamma;
    const float4 n0 = x0 * r * convert_float4(MK_RD4(gamma));
    const float4 n1 = x1 * r * convert_float4(MK_RD4(gamma + MK_D / 2));
    const __global half* ct = cos_t + (size_t)t * MK_D;
    const __global half* st = sin_t + (size_t)t * MK_D;
    const float4 o0 = n0 * convert_float4(MK_RD4(ct)) - n1 * convert_float4(MK_RD4(st));
    const float4 o1 = n1 * convert_float4(MK_RD4(ct + MK_D / 2)) + n0 * convert_float4(MK_RD4(st + MK_D / 2));
    __global half* dst = is_q ? q_out + (size_t)t * (MK_QH * MK_D) + head * MK_D : k_out + (size_t)t * (MK_KVH * MK_D) + (head - MK_QH) * MK_D;
    MK_WR4(dst, convert_half4(o0));
    MK_WR4(dst + MK_D / 2, convert_half4(o1));
}
#undef MK_RD4
#undef MK_WR4

#endif
