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

#if MK_KV
// Write the token into the 4-bit paged KV cache like pa_kv_cache_update_ref.cl (GENERATE, one token, u4 cache),
// expression for expression so the cache bytes match. K page (per kv head): [16 tokens][MK_D / 2] bytes, two
// adjacent channels per byte, then per channel (scale, zp) f16; the block is requantized per channel with the new
// token. V page: [16 tokens][MK_D / 2] bytes, byte b = dims b (low) and b + MK_D / 2 (high), then scale[16], zp[16].
#define MK_KV_PAIRS (MK_KV_BLOCK / 2)

inline char FUNC(mk_u4x2)(char2 v) {
    char v0 = (v.s1 & 0x0F) << 4;
    return v0 | (v.s0 & 0x0F);
}

// One sub-group: channels [16 * part, 16 * part + 16) of a K page. Lane: byte column col (channels 2 col, 2 col + 1)
// and token parity par.
inline void FUNC(mk_kv_write_k)(const __global half* in, __global uchar* page, const uint pos, const uint part, const uint sglid) {
    const uint col = sglid % 8;
    const uint par = sglid / 8;
    const uint total = pos + 1;
    const uint npo = pos / 2;
    const uint np = total / 2;
    const uint odd_tail = total % 2;
    const uint c_lo = 16 * part + 2 * col;
    const uint data_off = c_lo / 2;
    __global half* comp_ptr = (__global half*)(page + (MK_D / 2) * MK_KV_BLOCK + 2 * c_lo * (uint)sizeof(half));

    half orig_scale[2], orig_zp[2], max_value[2], min_value[2];
    unroll_for (uint n = 0; n < 2; n++) {
        orig_scale[n] = comp_ptr[2 * n];
        orig_zp[n] = comp_ptr[2 * n + 1];
        max_value[n] = -HALF_MAX;
        min_value[n] = HALF_MAX;
    }
    half token_vals[2][MK_KV_PAIRS + 1];
    unroll_for (uint it = 0; it < MK_KV_PAIRS; ++it) {
        if (it < npo) {
            const uchar packed_byte = page[data_off + (2 * it + par) * (MK_D / 2)];
            unroll_for (uint n = 0; n < 2; n++) {
                const char u4_val = (char)((packed_byte >> (4 * n)) & 0x0F);
                const half v = ((half)u4_val - orig_zp[n]) * orig_scale[n];
                token_vals[n][it] = v;
                max_value[n] = fmax(max_value[n], v);
                min_value[n] = fmin(min_value[n], v);
            }
        }
    }
    if (pos % 2) {
        const uchar packed_byte = page[data_off + (pos - 1) * (MK_D / 2)];
        unroll_for (uint n = 0; n < 2; n++) {
            const char u4_val = (char)((packed_byte >> (4 * n)) & 0x0F);
            const half v = ((half)u4_val - orig_zp[n]) * orig_scale[n];
            unroll_for (uint s = 0; s < MK_KV_PAIRS + 1; ++s) {
                if (s == npo)
                    token_vals[n][s] = v;
            }
            max_value[n] = fmax(max_value[n], v);
            min_value[n] = fmin(min_value[n], v);
        }
    }
    {
        const half2 nv = vload2(0, in + c_lo);
        const bool mine = ((pos % 2) == par) || odd_tail;
        unroll_for (uint n = 0; n < 2; n++) {
            const half v = (n == 0) ? nv.s0 : nv.s1;
            unroll_for (uint s = 0; s < MK_KV_PAIRS + 1; ++s) {
                if (mine && s == pos / 2)
                    token_vals[n][s] = v;
            }
            max_value[n] = fmax(max_value[n], v);
            min_value[n] = fmin(min_value[n], v);
        }
    }
    unroll_for (uint n = 0; n < 2; n++) {
        max_value[n] = fmax(max_value[n], intel_sub_group_shuffle(max_value[n], sglid ^ 8));
        min_value[n] = fmin(min_value[n], intel_sub_group_shuffle(min_value[n], sglid ^ 8));
    }
    float q_scale[2], q_zp[2];
    unroll_for (uint n = 0; n < 2; n++) {
        float range = (max_value[n] == min_value[n]) ? (0.004) : (max_value[n] - min_value[n]);
        const float min_range = fabs(max_value[n] * 0.1f);
        if (range <= min_range) {
            range += fmax(1.0f, min_range);
        }
        q_scale[n] = (float)((15) / range);
        q_zp[n] = (float)(-min_value[n] * q_scale[n]);
    }
    unroll_for (uint n = 0; n < 2; n++) {
        comp_ptr[2 * n] = 1.0 / (half)q_scale[n];
        comp_ptr[2 * n + 1] = (half)q_zp[n];
    }
    unroll_for (uint it = 0; it < MK_KV_PAIRS; ++it) {
        if (it < np) {
            char q[2];
            unroll_for (uint n = 0; n < 2; n++) {
                q[n] = (char)clamp(convert_int_rte((float)(token_vals[n][it] * q_scale[n] + q_zp[n])), 0, 15);
            }
            char2 res_vec = {q[0], q[1]};
            page[data_off + (2 * it + par) * (MK_D / 2)] = FUNC_CALL(mk_u4x2)(res_vec);
        }
    }
    if (odd_tail) {
        char q[2];
        unroll_for (uint n = 0; n < 2; n++) {
            half tail_val = token_vals[n][0];
            unroll_for (uint s = 1; s < MK_KV_PAIRS + 1; ++s) {
                if (s == np)
                    tail_val = token_vals[n][s];
            }
            q[n] = (char)clamp(convert_int_rte((float)(tail_val * q_scale[n] + q_zp[n])), 0, 15);
        }
        char2 res_vec = {q[0], q[1]};
        page[data_off + (total - 1) * (MK_D / 2)] = FUNC_CALL(mk_u4x2)(res_vec);
    }
}

// One sub-group: the token's row of a V page, quantized over all MK_D dims.
inline void FUNC(mk_kv_write_v)(const __global half* in, __global uchar* page, const uint pos, const uint sglid) {
    const half grp_max = 0.004;
    half max_value = -HALF_MAX;
    half min_value = HALF_MAX;
    half input_data[MK_D / 16];
    unroll_for (uint i = 0; i < MK_D / 16; i++) {
        input_data[i] = in[i * 16 + sglid];
        max_value = fmax(max_value, input_data[i]);
        min_value = fmin(min_value, input_data[i]);
    }
    min_value = sub_group_reduce_min(min_value);
    max_value = sub_group_reduce_max(max_value);
    float diff_value = max_value == min_value ? (grp_max) : (max_value - min_value);
    float scale_tmp = (float)((15) / diff_value);
    float zp_tmp = (float)(-min_value * scale_tmp);
    half scale = (half)(scale_tmp);
    half zp = (half)(zp_tmp);
    char quant_data[MK_D / 16];
    unroll_for (uint i = 0; i < MK_D / 16; i++) {
        quant_data[i] = (char)clamp(convert_int_rte((float)(input_data[i] * scale + zp)), 0, 15);
    }
    const uint n_lo = MK_D / 2 / 16;
    unroll_for (uint i = 0; i < n_lo; i++) {
        char2 res_vec = {quant_data[i], quant_data[i + n_lo]};
        page[pos * (MK_D / 2) + i * 16 + sglid] = FUNC_CALL(mk_u4x2)(res_vec);
    }
    __global half* comp_ptr = (__global half*)(page + (MK_D / 2) * MK_KV_BLOCK);
    if (sglid == 0) {
        comp_ptr[pos] = 1.0 / scale;
        comp_ptr[MK_KV_BLOCK + pos] = zp;
    }
}
#endif

#if MK_TSTAMP
ulong __attribute__((overloadable)) intel_get_cycle_counter(void);
// debug: per work-group cycle stamps [wg][4] = start, prologue done, qkv done, end
#define MK_TS(i)                                                  \
    barrier(CLK_LOCAL_MEM_FENCE);                                 \
    if (get_local_id(0) == 0) {                                   \
        ts[get_group_id(0) * 4 + (i)] = intel_get_cycle_counter(); \
    }
#else
#define MK_TS(i)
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
                             int ntok
#if MK_TSTAMP
                             , __global ulong* ts
#endif
#if MK_KV
                             ,
                             __global uchar* key_cache,
                             __global uchar* value_cache,
                             const __global int* past_lens,
                             const __global int* block_indices,
                             const __global int* block_indices_begins
#endif
#if MK_ROPE_IN
                             ,
                             const __global float* inv_freq,
                             const __global MK_POS_TYPE* position_ids
#endif
                             ) {
#if MK_TB > 1
    // Up to MK_TB tokens of different sequences (continuous batching decode): one work-group per head
    // computes all of them, so each weight row is read once per step. The graph writes the KV cache and
    // builds the cos / sin tables ([T, D]) for multi-token runs.
#if MK_KV || MK_SPLIT != 1
#error "multi-token decode needs MK_KV == 0 and MK_SPLIT == 1"
#endif
    __local char xq[MK_TB * MK_H];
    __local float xsc[MK_TB * (MK_H / 128)];
    __local float red[MK_SG * MK_TB * 16];
    __local float hv[MK_TB * MK_D];
    __local float rr[MK_TB];
    __local float tmp[MK_SG > 16 ? MK_SG : 16];

    const int head = get_group_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid = get_local_id(0);
    const int tb = min(ntok, MK_TB);

    FUNC_CALL(mk_rms_factor)(hidden, MK_H, tb, MK_EPS, rr, tmp);
    FUNC_CALL(mk_quant_to_local)(hidden, MK_H, tb, ln_gamma, rr, xq, xsc);
    for (int tile = sg / MK_KS; tile < MK_HT; tile += MK_RB) {
        float acc[MK_TB];
        for (int t = 0; t < MK_TB; ++t) {
            acc[t] = 0.0f;
        }
        FUNC_CALL(mk_tile_dot)(acc, qkv_w, qkv_s, MK_H, MK_NH * MK_D, head * MK_D + tile * 16, sg % MK_KS, MK_KS, xq, xsc);
        FUNC_CALL(mk_tile_reduce)(acc, red, MK_KS);
        if (sg % MK_KS == 0) {
            for (int t = 0; t < tb; ++t) {
                hv[t * MK_D + tile * 16 + lane] = acc[t];
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const bool active = lid < MK_D;
    const int d = lid;
    for (int t = 0; t < tb; ++t) {
        const float v = active ? hv[t * MK_D + d] : 0.0f;
        if (head >= MK_QH + MK_KVH) {
            if (active) {
                v_out[(t * MK_KVH + head - MK_QH - MK_KVH) * MK_D + d] = (half)v;
            }
            continue;
        }
        const float ss = FUNC_CALL(mk_wg_sum)(v * v, tmp);
        if (active) {
            const float r = rsqrt(ss / MK_D + MK_QK_EPS);
            const bool is_q = head < MK_QH;
            const __global half* gamma = is_q ? qn_gamma : kn_gamma;
            __global half* out = is_q ? q_out + (t * MK_QH + head) * MK_D : k_out + (t * MK_KVH + head - MK_QH) * MK_D;
            const int pd = d < MK_D / 2 ? d + MK_D / 2 : d - MK_D / 2;
            const float n = v * r * (float)gamma[d];
            const float np = hv[t * MK_D + pd] * r * (float)gamma[pd];
            const float c = cos_t[t * MK_D + d];
            const float s = sin_t[t * MK_D + d];
            out[d] = (half)(d < MK_D / 2 ? n * c - np * s : n * c + np * s);
        }
    }
#else
    __local char xq[MK_H * (1 + MK_X2)];
    __local float xsc[MK_H / 128];
    __local float red[MK_SG * 16];
    __local float hv[MK_D];
    __local float rr[1];
    __local float tmp[MK_SG > 16 ? MK_SG : 16];

    const int head = get_group_id(0) / MK_SPLIT;
    const int part = get_group_id(0) % MK_SPLIT;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int lid = get_local_id(0);

#if MK_KV
    // Page of this token for the k/v heads, loaded first so the dependent loads overlap the GEMV.
    uint kv_pos = 0;
    uint kv_page = 0;
    if (head >= MK_QH) {
        const uint past = past_lens[0];
        kv_pos = past % MK_KV_BLOCK;
        const uint blk = block_indices[block_indices_begins[0] + past / MK_KV_BLOCK];
        kv_page = blk * MK_KVH + (head - MK_QH) % MK_KVH;
    }
#endif

    MK_TS(0)
#if MK_QFAST
    FUNC_CALL(mk_quant1_to_local)(hidden, MK_H, MK_NR(MK_H), ln_gamma, MK_EPS, xq, xsc, tmp);
#else
    FUNC_CALL(mk_rms_factor)(hidden, MK_H, 1, MK_EPS, rr, tmp);
    FUNC_CALL(mk_quant_to_local)(hidden, MK_H, 1, ln_gamma, rr, xq, xsc);
#endif
    MK_TS(1)

    for (int lt = sg / MK_KS; lt < MK_HT; lt += MK_RB) {
        const int tile = (lt / MK_HH) * (MK_D / 32) + part * MK_HH + lt % MK_HH;
        float acc[1] = {0.0f};
        FUNC_CALL(mk_tile_dot)(acc, qkv_w, qkv_s, MK_H, MK_NH * MK_D, head * MK_D + tile * 16, sg % MK_KS, MK_KS, xq, xsc);
        FUNC_CALL(mk_tile_reduce)(acc, red, MK_KS);
        if (sg % MK_KS == 0) {
            hv[tile * 16 + lane] = acc[0];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    MK_TS(2)

    // Dimension owned by this lane (lanes past MK_D / 2 idle).
    const bool active = lid < MK_HT * 16;
    const int d = ((lid / 16) / MK_HH) * (MK_D / 2) + (part * MK_HH + (lid / 16) % MK_HH) * 16 + lid % 16;
    const float v = active ? hv[d] : 0.0f;

    if (head >= MK_QH + MK_KVH) {
        if (active) {
            v_out[(head - MK_QH - MK_KVH) * MK_D + d] = (half)v;
        }
#if MK_KV
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (sg == 0) {
            FUNC_CALL(mk_kv_write_v)(v_out + (head - MK_QH - MK_KVH) * MK_D, value_cache + kv_page * (MK_D / 2 + 4) * MK_KV_BLOCK, kv_pos, lane);
        }
#endif
        MK_TS(3)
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
#if MK_ROPE_IN
        // Same as the graph's table: f32 position * inv_freq, f32 cos / sin, rounded to f16.
        const float f = (float)position_ids[0] * inv_freq[d % (MK_D / 2)];
        const float c = (float)(half)cos(f);
        const float s = (float)(half)sin(f);
#else
        const float c = cos_t[d];
        const float s = sin_t[d];
#endif
        out[d] = (half)(d < MK_D / 2 ? n * c - np * s : n * c + np * s);
    }
#if MK_KV
    if (head >= MK_QH) {
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (sg < MK_D / 16) {
            FUNC_CALL(mk_kv_write_k)(k_out + (head - MK_QH) * MK_D, key_cache + kv_page * MK_KV_KPAGE, kv_pos, sg, lane);
        }
    }
#endif
    MK_TS(3)
#endif
}
