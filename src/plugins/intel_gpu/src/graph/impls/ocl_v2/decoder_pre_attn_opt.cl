// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decoder_attn_common.cl"

// Decoder layer part before attention for one token (decode): RMSNorm -> fused QKV int4 GEMM ->
// q/k head RMSNorm -> RoPE. Multi-token input goes through decoder_attn_prefill.cl instead.
// Heads: [0, QH) q, [QH, QH + KVH) k, [QH + KVH, NH) v; the fused weight rows follow the same order.
//
// MK_SPLIT work-groups per head (1, 2 or 4) to raise the number of loads in flight. Part p of a
// head owns the 16-row tiles p * HH + j and D / 32 + p * HH + j (j < HH = MK_HT / 2), which keeps
// both RoPE partners (d, d +- D / 2) in the same work-group. The q/k head norm needs the sum of
// squares of all parts: each part publishes its partial sum in xchg and waits for the others
// (all parts are resident: the grid stays below the device thread capacity).
// xchg per head: [0] arrival count (grows by MK_SPLIT per launch, zeroed once per allocation),
// [1 + p] partial sums. Each work-group recomputes the input RMSNorm and quantizes it to int8.
#define MK_HT (MK_D / 16 / MK_SPLIT)  // tiles per work-group
#define MK_HH (MK_HT / 2)
#if MK_HT % MK_RB != 0
#error "MK_LWS / 16 / MK_KS must divide the tiles per work-group (uniform barriers in mk_tile_reduce)"
#endif

REQD_SUB_GROUP_SIZE(16)
__attribute__((reqd_work_group_size(MK_LWS, 1, 1)))
KERNEL(decoder_pre_attn_opt)(const __global half* hidden,  // [1, H]
                             const __global half* ln_gamma,  // [H]
                             const __global uchar* qkv_w,    // [NH * D, H / 2]
                             const __global half* qkv_s,     // [NH * D, H / GS]
                             const __global half* cos_t,     // [1, D]
                             const __global half* sin_t,     // [1, D]
                             const __global half* qn_gamma,  // [D]
                             const __global half* kn_gamma,  // [D]
                             __global half* q_out,           // [1, QH * D]
                             __global half* k_out,           // [1, KVH * D]
                             __global half* v_out,           // [1, KVH * D]
                             __global int* xchg,             // [NH * 8]
                             int ntok) {
    __local char xq[MK_H * (1 + MK_X2)];
    __local float xsc[MK_H / 128];
    __local float red[MK_SG * 16];
    __local float hv[MK_D];
    __local float rr[1];
    __local float tmp[16];

    const int head = get_group_id(0) / MK_SPLIT;
    const int part = get_group_id(0) % MK_SPLIT;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid = get_local_id(0);

    FUNC_CALL(mk_rms_factor)(hidden, MK_H, 1, MK_EPS, rr, tmp);
    FUNC_CALL(mk_quant_to_local)(hidden, MK_H, 1, ln_gamma, rr, xq, xsc);

    for (int lt = sg / MK_KS; lt < MK_HT; lt += MK_RB) {
        const int tile = (lt / MK_HH) * (MK_D / 32) + part * MK_HH + lt % MK_HH;
        float acc[1] = {0.0f};
        FUNC_CALL(mk_tile_dot)(acc, qkv_w, qkv_s, MK_H, head * MK_D + tile * 16, sg % MK_KS, MK_KS, xq, xsc);
        FUNC_CALL(mk_tile_reduce)(acc, red, MK_KS);
        if (sg % MK_KS == 0) {
            hv[tile * 16 + lane] = acc[0];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Dimension owned by this lane (lanes past MK_D / 2 idle).
    const bool active = lid < MK_HT * 16;
    const int d = ((lid / 16) / MK_HH) * (MK_D / 2) + (part * MK_HH + (lid / 16) % MK_HH) * 16 + lid % 16;
    const float v = active ? hv[d] : 0.0f;

    if (head >= MK_QH + MK_KVH) {
        if (active) {
            v_out[(head - MK_QH - MK_KVH) * MK_D + d] = (half)v;
        }
        return;
    }

    float ss = FUNC_CALL(mk_wg_sum)(v * v, tmp);
#if MK_SPLIT > 1
    if (lid == 0) {
        __global int* x = xchg + head * 8;
        volatile __global atomic_int* cnt = (volatile __global atomic_int*)x;
        atomic_store_explicit((volatile __global atomic_int*)(x + 1 + part), as_int(ss), memory_order_relaxed, memory_scope_device);
        const int prev = atomic_fetch_add_explicit(cnt, 1, memory_order_acq_rel, memory_scope_device);
        const int target = (prev / MK_SPLIT + 1) * MK_SPLIT;
        int n = 0;
        while (atomic_load_explicit(cnt, memory_order_acquire, memory_scope_device) < target && ++n < MK_SPIN_MAX) {
            __builtin_IB_eu_thread_pause(8);
        }
        float total = 0.0f;
        for (int i = 0; i < MK_SPLIT; ++i) {
            total += as_float(atomic_load_explicit((volatile __global atomic_int*)(x + 1 + i), memory_order_relaxed, memory_scope_device));
        }
        tmp[0] = total;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ss = tmp[0];
#endif

    if (active) {
        const float r = rsqrt(ss / MK_D + MK_QK_EPS);
        const bool is_q = head < MK_QH;
        const __global half* gamma = is_q ? qn_gamma : kn_gamma;
        __global half* out = is_q ? q_out + head * MK_D : k_out + (head - MK_QH) * MK_D;
        const int pd = d < MK_D / 2 ? d + MK_D / 2 : d - MK_D / 2;
        const float n = v * r * (float)gamma[d];
        const float np = hv[pd] * r * (float)gamma[pd];
        const float c = cos_t[d];
        const float s = sin_t[d];
        out[d] = (half)(d < MK_D / 2 ? n * c - np * s : n * c + np * s);
    }
}
