// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decoder_attn_common.cl"


#if MK_TSTAMP
ulong __attribute__((overloadable)) intel_get_cycle_counter(void);
// debug: per work-group cycle stamps [wg][8] = start, o done, after barrier 1, gate/up done, after barrier 2, end,
// gate/up prologue done, down prologue done
#define MK_TS(i)                                                             \
    barrier(CLK_LOCAL_MEM_FENCE);                                            \
    if (get_local_id(0) == 0) {                                              \
        ts[get_group_id(0) * 8 + (i)] = intel_get_cycle_counter();            \
    }
#else
#define MK_TS(i)
#endif

#ifndef MK_PHASE_MASK
#define MK_PHASE_MASK 7  // debug: bit i runs phase i + 1
#endif

// Self-resetting grid barrier over all work-groups of the launch (they must all be resident).
// bar[0] counts arrivals, bar[1] is the generation, bar[2] the error flag. The last work-group to
// arrive resets the count and bumps the generation; the others spin until the generation changes.
// A bounded spin turns a residency failure into a wrong result plus the error flag instead of a hang.
inline void FUNC(mk_grid_barrier)(__global int* bar) {
#ifdef MK_BAR_OFF
    return;
#endif
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    if (get_local_id(0) == 0) {
        volatile __global atomic_int* count = (volatile __global atomic_int*)bar;
        volatile __global atomic_int* gen = (volatile __global atomic_int*)(bar + 1);
        const int g = atomic_load_explicit(gen, memory_order_acquire, memory_scope_device);
        const int arrived = atomic_fetch_add_explicit(count, 1, memory_order_acq_rel, memory_scope_device);
        if (arrived == (int)get_num_groups(0) - 1) {
            atomic_store_explicit(count, 0, memory_order_relaxed, memory_scope_device);
            atomic_store_explicit(gen, g + 1, memory_order_release, memory_scope_device);
        } else {
            int n = 0;
            while (atomic_load_explicit(gen, memory_order_acquire, memory_scope_device) == g) {
                __builtin_IB_eu_thread_pause(8);
                if (++n > MK_SPIN_MAX) {
                    bar[2] = 1;
                    break;
                }
            }
        }
    }
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
}

// Decoder layer part after attention, one persistent launch with two grid barriers:
//   1. h = residual + o_proj(attn)                  (stored in the output buffer)
//   2. act = silu(gate(rms(h))) * up(rms(h))        (each work-group recomputes rms(h))
//   3. out = h + down(act)
// Each phase walks MK_TB tokens at a time: every work-group quantizes the phase input of these
// tokens to int8 in local memory, then computes 16-row tiles (MK_SG / ks per work-group, round robin over
// the grid) on XMX (see decoder_attn_common.cl).
// MK_SLM_PAD enlarges the local buffer so that at most the intended number of work-groups fit on
// one Xe-core; otherwise the dispatcher may pack several of them on some cores and leave others idle.
#ifndef MK_KS_O
#define MK_KS_O MK_KS
#endif
#ifndef MK_KS_GU
#define MK_KS_GU MK_KS
#endif
#ifndef MK_KS_D
#define MK_KS_D MK_KS
#endif
#ifndef MK_SLM_PAD
#define MK_SLM_PAD 0
#endif
REQD_SUB_GROUP_SIZE(16)
__attribute__((reqd_work_group_size(MK_LWS, 1, 1)))
KERNEL(decoder_post_attn_opt)(const __global half* attn,      // [T, A]
                              const __global half* residual,  // [T, H]
                              const __global uchar* o_w,      // [H, A / 2]
                              const __global half* o_s,       // [H, A / GS]
                              const __global half* ln_gamma,  // [H]
                              const __global uchar* g_w,      // [F, H / 2]
                              const __global half* g_s,       // [F, H / GS]
                              const __global uchar* u_w,      // [F, H / 2]
                              const __global half* u_s,       // [F, H / GS]
                              const __global uchar* d_w,      // [H, F / 2]
                              const __global half* d_s,       // [H, F / GS]
                              __global half* out,             // [T, H]
                              __global int* bar,              // grid barrier state
                              __global half* act,             // [T, F]
                              int ntok
#if MK_TSTAMP
                              , __global ulong* ts
#endif
                              ) {
    __local char xq[MK_TB * MK_F * (1 + MK_X2) + MK_SLM_PAD];
    __local float xsc[MK_TB * (MK_F / 128)];
    __local float red[2 * MK_SG * MK_TB * 16];
    __local float rr[MK_TB];
    __local float tmp[16];

    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    // Tile split per phase: ks sub-groups per tile, MK_SG / ks tiles per work-group per round.
    // Rounds are counted per work-group so all its sub-groups hit the same barriers.
#define MK_PHASE_SPLIT(ks)                                   \
    const int ki = sg % (ks);                                \
    const int tile0 = get_group_id(0) * (MK_SG / (ks)) + sg / (ks); \
    const int tstride = get_num_groups(0) * (MK_SG / (ks));  \
    const int wg_tile0 = get_group_id(0) * (MK_SG / (ks));

    MK_TS(0)
    // 1. o_proj + residual
    {
    MK_PHASE_SPLIT(MK_KS_O)
    FUNC_CALL(mk_prefetch_tile)(o_w, MK_A, MK_H, tile0, ki, MK_KS_O, 1);
    for (int t0 = 0; t0 < ntok * (MK_PHASE_MASK & 1); t0 += MK_TB) {
        const int tb = min(MK_TB, ntok - t0);
#if MK_QREG && MK_KS_O == MK_SG
        short2 aq[MK_QR * 4];
        float xs[MK_QR];
        FUNC_CALL(mk_quant1_reg)(attn + (size_t)t0 * MK_A, MK_A, MK_NR(MK_A), aq, xs);
#elif MK_QFAST && MK_TB == 1
        FUNC_CALL(mk_quant1_to_local)(attn + (size_t)t0 * MK_A, MK_A, MK_NR(MK_A), 0, 0.0f, xq, xsc, tmp);
#else
        FUNC_CALL(mk_quant_to_local)(attn + (size_t)t0 * MK_A, MK_A, tb, 0, rr, xq, xsc);
#endif
        for (int base = wg_tile0, tile = tile0; base < MK_H / 16; base += tstride, tile += tstride) {
            float acc[MK_TB];
            for (int t = 0; t < MK_TB; ++t) {
                acc[t] = 0.0f;
            }
            if (tile < MK_H / 16) {
#if MK_QREG && MK_KS_O == MK_SG
                FUNC_CALL(mk_tile_dot_reg)(acc, o_w, o_s, MK_A, MK_H, tile * 16, MK_NR(MK_A), aq, xs);
#else
                FUNC_CALL(mk_tile_dot)(acc, o_w, o_s, MK_A, MK_H, tile * 16, ki, MK_KS_O, xq, xsc);
#endif
            }
            FUNC_CALL(mk_tile_reduce)(acc, red, MK_KS_O);
            if (ki == 0 && tile < MK_H / 16) {
                for (int t = 0; t < tb; ++t) {
                    const size_t idx = (size_t)(t0 + t) * MK_H + tile * 16 + lane;
                    out[idx] = (half)((float)residual[idx] + acc[t]);
                }
            }
        }
    }
    }
    {
        const int ki = sg % MK_KS_GU;
        const int tile0 = get_group_id(0) * (MK_SG / MK_KS_GU) + sg / MK_KS_GU;
        FUNC_CALL(mk_prefetch_tile)(g_w, MK_H, MK_F, tile0, ki, MK_KS_GU, 2);
        FUNC_CALL(mk_prefetch_tile)(u_w, MK_H, MK_F, tile0, ki, MK_KS_GU, 2);
    }
    MK_TS(1)
    FUNC_CALL(mk_grid_barrier)(bar);
    MK_TS(2)

    // 2. RMSNorm + gate/up + SwiGLU
    {
    MK_PHASE_SPLIT(MK_KS_GU)
    for (int t0 = 0; t0 < ntok * ((MK_PHASE_MASK >> 1) & 1); t0 += MK_TB) {
        const int tb = min(MK_TB, ntok - t0);
#if MK_QFAST && MK_TB == 1
        FUNC_CALL(mk_quant1_to_local)(out + (size_t)t0 * MK_H, MK_H, MK_NR(MK_H), ln_gamma, MK_EPS, xq, xsc, tmp);
#else
        FUNC_CALL(mk_rms_factor)(out + (size_t)t0 * MK_H, MK_H, tb, MK_EPS, rr, tmp);
        FUNC_CALL(mk_quant_to_local)(out + (size_t)t0 * MK_H, MK_H, tb, ln_gamma, rr, xq, xsc);
#endif
        MK_TS(6)
        for (int base = wg_tile0, tile = tile0; base < MK_F / 16; base += tstride, tile += tstride) {
            float acc_g[MK_TB];
            float acc_u[MK_TB];
            for (int t = 0; t < MK_TB; ++t) {
                acc_g[t] = 0.0f;
                acc_u[t] = 0.0f;
            }
            if (tile < MK_F / 16) {
                FUNC_CALL(mk_tile_dot)(acc_g, g_w, g_s, MK_H, MK_F, tile * 16, ki, MK_KS_GU, xq, xsc);
                FUNC_CALL(mk_tile_dot)(acc_u, u_w, u_s, MK_H, MK_F, tile * 16, ki, MK_KS_GU, xq, xsc);
            }
#if MK_RED2
            FUNC_CALL(mk_tile_reduce2)(acc_g, acc_u, red, MK_KS_GU);
#else
            FUNC_CALL(mk_tile_reduce)(acc_g, red, MK_KS_GU);
            FUNC_CALL(mk_tile_reduce)(acc_u, red, MK_KS_GU);
#endif
            if (ki == 0 && tile < MK_F / 16) {
                for (int t = 0; t < tb; ++t) {
                    const float g = acc_g[t];
                    act[(size_t)(t0 + t) * MK_F + tile * 16 + lane] = (half)(g / (1.0f + native_exp(-g)) * acc_u[t]);
                }
            }
        }
    }
    }
    {
        const int ki = sg % MK_KS_D;
        const int tile0 = get_group_id(0) * (MK_SG / MK_KS_D) + sg / MK_KS_D;
        FUNC_CALL(mk_prefetch_tile)(d_w, MK_F, MK_H, tile0, ki, MK_KS_D, 4);
    }
    MK_TS(3)
    FUNC_CALL(mk_grid_barrier)(bar);
    MK_TS(4)

    // 3. down_proj + residual
    {
    MK_PHASE_SPLIT(MK_KS_D)
    for (int t0 = 0; t0 < ntok * ((MK_PHASE_MASK >> 2) & 1); t0 += MK_TB) {
        const int tb = min(MK_TB, ntok - t0);
#if MK_QREG && MK_KS_D == MK_SG
        short2 aq[MK_QR * 4];
        float xs[MK_QR];
        FUNC_CALL(mk_quant1_reg)(act + (size_t)t0 * MK_F, MK_F, MK_NR(MK_F), aq, xs);
#elif MK_QFAST && MK_TB == 1
        FUNC_CALL(mk_quant1_to_local)(act + (size_t)t0 * MK_F, MK_F, MK_NR(MK_F), 0, 0.0f, xq, xsc, tmp);
#else
        FUNC_CALL(mk_quant_to_local)(act + (size_t)t0 * MK_F, MK_F, tb, 0, rr, xq, xsc);
#endif
        MK_TS(7)
        for (int base = wg_tile0, tile = tile0; base < MK_H / 16; base += tstride, tile += tstride) {
            float acc[MK_TB];
            for (int t = 0; t < MK_TB; ++t) {
                acc[t] = 0.0f;
            }
            if (tile < MK_H / 16) {
#if MK_QREG && MK_KS_D == MK_SG
                FUNC_CALL(mk_tile_dot_reg)(acc, d_w, d_s, MK_F, MK_H, tile * 16, MK_NR(MK_F), aq, xs);
#else
                FUNC_CALL(mk_tile_dot)(acc, d_w, d_s, MK_F, MK_H, tile * 16, ki, MK_KS_D, xq, xsc);
#endif
            }
            FUNC_CALL(mk_tile_reduce)(acc, red, MK_KS_D);
            if (ki == 0 && tile < MK_H / 16) {
                for (int t = 0; t < tb; ++t) {
                    const size_t idx = (size_t)(t0 + t) * MK_H + tile * 16 + lane;
                    out[idx] = (half)((float)out[idx] + acc[t]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    }
    MK_TS(5)
}
