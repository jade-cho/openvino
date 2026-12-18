// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decoder_attn_opt.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "intel_gpu/primitives/decoder_attn.hpp"
#include "../primitive_ocl_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "primitive_inst.h"

#ifdef ENABLE_ONEDNN_FOR_GPU
#    include <oneapi/dnnl/dnnl.hpp>
#endif

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t lws = 256;          // 16 sub-groups of 16 lanes
constexpr size_t group_size = 128;   // int4 weight quantization group

size_t env_size(const char* name, size_t def) {
    const char* v = std::getenv(name);
    return v != nullptr && *v != '\0' ? static_cast<size_t>(std::stoul(v)) : def;
}

// Tokens of a [T.., W] layout.
size_t token_count(const layout& l) {
    if (l.is_dynamic()) {
        return 1;
    }
    const auto shape = l.get_shape();
    return shape.empty() ? 1 : ov::shape_size(shape) / shape.back();
}

// Rows of a [N, K] weight input.
size_t rows(const RuntimeParams& params, size_t idx) {
    return params.get_input_layout(idx).get_shape()[0];
}

size_t cols(const RuntimeParams& params, size_t idx) {
    return params.get_input_layout(idx).get_shape()[1];
}

// Weight scales come as [N, K / 128] or, when the fusion shares the oneDNN copy, as [K / 128, N].
int scales_transposed(const RuntimeParams& params) {
    return rows(params, 3) != rows(params, 2) ? 1 : 0;
}

void set_token_scalar(KernelData& kd, size_t tokens) {
    kd.params.scalars.clear();
    scalar_desc desc;
    desc.t = scalar_desc::Types::INT32;
    desc.v.s32 = static_cast<int32_t>(tokens);
    kd.params.scalars.push_back(desc);
}

// Tokens of the multi-token decode stages (continuous batching: one token of up to this many sequences
// per step). They read each weight once for all tokens like single-token decode; the kernels hold up to
// 4 tokens, each costs about 6 us more per layer, so from 4 tokens the oneDNN GEMMs win on B70
// (decode step 6.13 / 6.48 / 6.82 ms vs 6.45 / 6.54 / 6.66 ms for 2 / 3 / 4 sequences). 0 disables them.
size_t mt_decode_tokens() {
    return std::min<size_t>(env_size("OV_GPU_MK_MT", 3), 4);
}

bool use_mt_decode(size_t tokens) {
    return tokens > 1 && tokens <= mt_decode_tokens();
}

// Number of persistent work-groups of decoder_post_attn. All of them must be resident at once
// (grid barrier): 2 work-groups of 16 threads per Xe-core for decode and multi-token decode (4 tokens
// of int8 activations, about 47 KB of local memory); 8 tokens (about 88 KB) leave only 1 per Xe-core.
size_t post_attn_work_groups(const RuntimeParams& params, size_t tokens_per_pass) {
    const auto& info = params.get_device_info();
    const size_t xe_cores = std::max<size_t>(1, info.execution_units_count / 8);
    if (tokens_per_pass > 4) {
        return env_size("OV_GPU_MK_NWG_PREFILL", xe_cores);
    }
    return env_size("OV_GPU_MK_NWG", xe_cores * 2);
}

// Work-groups per head of the decode pre_attn kernel (1, 2 or 4; see decoder_pre_attn_opt.cl).
// More parts per head were slower on B70 (each repeats the RMSNorm + quantization prologue).
size_t pre_attn_split() {
    return env_size("OV_GPU_MK_PRE_SPLIT", 1);
}

// Work-group size of the decode pre_attn kernel: 32 sub-groups quantize the 2560 activations in one
// round and 4 share each tile (B70: 17.8 -> 17.1 us per layer vs 256 / 2).
size_t pre_attn_lws() {
    return env_size("OV_GPU_MK_PRE_LWS", 512);
}

class DecoderPreAttnGenerator : public KernelGenerator {
public:
    explicit DecoderPreAttnGenerator(size_t tokens_per_pass, std::string_view suffix)
        : KernelGenerator("decoder_pre_attn_opt", suffix),
          m_tb(tokens_per_pass) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<decoder_pre_attn>();
        jit.make("MK_H", cols(params, 2));
        jit.make("MK_ST", scales_transposed(params));
        jit.make("MK_D", desc->head_size);
        jit.make("MK_QH", desc->q_heads);
        jit.make("MK_KVH", desc->kv_heads);
        jit.make("MK_NH", desc->q_heads + 2 * desc->kv_heads);
        jit.make("MK_GS", group_size);
        jit.make("MK_TB", m_tb);
        jit.make("MK_LWS", pre_attn_lws());
        jit.make("MK_EPS", desc->epsilon);
        jit.make("MK_QK_EPS", desc->qk_epsilon);
        jit.make("MK_KS", env_size("OV_GPU_MK_PRE_KS", pre_attn_lws() / 128));  // sub-groups per 16-row tile
        jit.make("MK_SPLIT", m_tb == 1 ? pre_attn_split() : 1);
        jit.make("MK_X2", m_tb == 1 ? env_size("OV_GPU_MK_X2", 1) : 0);  // residual int8 activations
        jit.make("MK_QFAST", m_tb == 1 ? env_size("OV_GPU_MK_QFAST", 1) : 0);  // one-pass rms + quantization
        jit.make("MK_SPIN_MAX", env_size("OV_GPU_MK_SPIN_MAX", 1U << 24));
        // Inputs 9..13 (key_cache, value_cache, past_lens, block_indices, block_indices_begins): the decode kernel
        // also writes the token into the 4-bit paged KV cache (see FuseDecoderPreAttn).
        const bool kv = m_tb == 1 && params.input_layouts.size() >= 14;
        jit.make("MK_KV", kv ? 1 : 0);
        // Inputs 14, 15 (inv_freq [D / 2] f32, position_ids): the decode kernel builds the RoPE cos / sin from the token
        // position.
        const bool rope_in = kv && params.input_layouts.size() == 16;
        jit.make("MK_ROPE_IN", rope_in ? 1 : 0);
        if (rope_in) {
            jit.make("MK_POS_TYPE", params.input_layouts[15].data_type == ov::element::i64 ? "long" : "int");
        }
        if (kv) {
            OPENVINO_ASSERT(pre_attn_split() == 1, "[GPU] MK: the fused KV update needs one work-group per head");
            jit.make("MK_KV_BLOCK", 16);
            jit.make("MK_KV_KPAGE", desc->head_size * (16 / 2 + 4));  // bytes of one head's K page
            jit.make("MK_KV_VROW", desc->head_size / 2 + 4);           // bytes of one V page row (data + scale/zp)
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        for (uint32_t i = 0; i < 8; i++) {
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }
        for (uint32_t i = 0; i < 3; i++) {
            args.push_back({ArgumentDescriptor::Types::OUTPUT, i});
        }
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 3});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});
        if (m_tb == 1 && params.input_layouts.size() >= 14) {
            for (uint32_t i = 9; i < params.input_layouts.size(); i++) {
                args.push_back({ArgumentDescriptor::Types::INPUT, i});
            }
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        const size_t tb = m_tb;
        return DispatchDataFunc{[tb](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            const auto desc = params.typed_desc<decoder_pre_attn>();
            const size_t tokens = token_count(params.get_output_layout(0));
            const size_t heads = desc->q_heads + 2 * desc->kv_heads;
            kd.params.workGroups.global = {heads * (tb == 1 ? pre_attn_split() : 1) * pre_attn_lws(), 1, 1};
            kd.params.workGroups.local = {pre_attn_lws(), 1, 1};
            set_token_scalar(kd, tokens);
        }};
    }

private:
    size_t m_tb;
};

class DecoderPostAttnGenerator : public KernelGenerator {
public:
    explicit DecoderPostAttnGenerator(size_t tokens_per_pass, std::string_view suffix)
        : KernelGenerator("decoder_post_attn_opt", suffix),
          m_tb(tokens_per_pass) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<decoder_post_attn>();
        jit.make("MK_H", rows(params, 2));
        jit.make("MK_ST", scales_transposed(params));
        jit.make("MK_A", cols(params, 2));
        jit.make("MK_F", rows(params, 5));
        jit.make("MK_GS", group_size);
        jit.make("MK_TB", m_tb);
        jit.make("MK_LWS", lws);
        jit.make("MK_EPS", desc->epsilon);
        jit.make("MK_SPIN_MAX", env_size("OV_GPU_MK_SPIN_MAX", 1U << 24));
        jit.make("MK_KS", env_size("OV_GPU_MK_KS", 8));  // sub-groups per 16-row tile
        // per phase: o / down (160 tiles) are faster with 16, gate/up with 8 (B70 sweep)
        jit.make("MK_KS_O", env_size("OV_GPU_MK_KS_O", 16));
        jit.make("MK_KS_GU", env_size("OV_GPU_MK_KS_GU", 8));
        jit.make("MK_KS_D", env_size("OV_GPU_MK_KS_D", 16));
        const size_t x2 = m_tb == 1 ? env_size("OV_GPU_MK_X2", 1) : 0;
        const size_t qfast = m_tb == 1 ? env_size("OV_GPU_MK_QFAST", 1) : 0;
        jit.make("MK_X2", x2);  // residual int8 activations
        jit.make("MK_QFAST", qfast);  // one-pass rms + quantization
        // o / down with all sub-groups on a tile: activations quantized in registers
        jit.make("MK_QREG", qfast && x2 ? env_size("OV_GPU_MK_QREG", 1) : 0);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        for (uint32_t i = 0; i < 11; i++) {
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        const size_t tb = m_tb;
        return DispatchDataFunc{[tb](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            const size_t tokens = token_count(params.get_output_layout(0));
            kd.params.workGroups.global = {post_attn_work_groups(params, tb) * lws, 1, 1};
            kd.params.workGroups.local = {lws, 1, 1};
            set_token_scalar(kd, tokens);
        }};
    }

private:
    size_t m_tb;
};

// Multi-token stages (decoder_attn_prefill.cl): plain launches of int8 quantization, DPAS GEMM
// with a fused epilogue, and q/k norm + RoPE. Prefill is compute bound, so a persistent launch
// that re-reads all weights per few tokens loses to GEMM tiles that reuse each weight tile across
// 16 tokens per sub-group and MK_SGM sub-groups per work-group.
enum class PrefillStep { pre_quant, pre_qkv, pre_rope, post_quant_attn, post_o, post_quant_h, post_gate_up, post_quant_act, post_down };

constexpr int op_quant = 0;
constexpr int op_gemm = 1;
constexpr int op_rope = 2;
constexpr int epi_res = 0;
constexpr int epi_swiglu = 1;
constexpr int epi_store = 2;

// Internal buffers of the multi-token stages. Pre: 0 xq, 1 xsc, 2 qkv. Post: 0 barrier, 1 act, 2 xq, 3 xsc.
struct PrefillStepInfo {
    int op;
    int epi;      // op_gemm
    bool rms;     // op_quant
    size_t n_in;  // weight input giving N (op_gemm)
    size_t nb;    // 16-row weight tiles per sub-group (op_gemm)
};

PrefillStepInfo step_info(PrefillStep step) {
    switch (step) {
    case PrefillStep::pre_quant:       return {op_quant, 0, true, 0, 0};
    case PrefillStep::pre_qkv:         return {op_gemm, epi_store, false, 2, 2};
    case PrefillStep::pre_rope:        return {op_rope, 0, false, 0, 0};
    case PrefillStep::post_quant_attn: return {op_quant, 0, false, 0, 0};
    case PrefillStep::post_o:          return {op_gemm, epi_res, false, 2, env_size("OV_GPU_MK_PF_NB_O", 2)};
    case PrefillStep::post_quant_h:    return {op_quant, 0, true, 0, 0};
    case PrefillStep::post_gate_up:    return {op_gemm, epi_swiglu, false, 5, 1};
    case PrefillStep::post_quant_act:  return {op_quant, 0, false, 0, 0};
    case PrefillStep::post_down:       return {op_gemm, epi_res, false, 9, env_size("OV_GPU_MK_PF_NB_D", 2)};
    }
    OPENVINO_THROW("unknown prefill step");
}

bool is_pre(PrefillStep step) {
    return step == PrefillStep::pre_quant || step == PrefillStep::pre_qkv || step == PrefillStep::pre_rope;
}

// Reduction width K of the step (weight inputs are [N, K] int4).
size_t step_k(const RuntimeParams& params, PrefillStep step) {
    switch (step) {
    case PrefillStep::pre_quant:       return cols(params, 2);
    case PrefillStep::pre_qkv:         return cols(params, 2);
    case PrefillStep::post_quant_attn: return cols(params, 2);
    case PrefillStep::post_o:          return cols(params, 2);
    case PrefillStep::post_quant_h:    return rows(params, 2);
    case PrefillStep::post_gate_up:    return rows(params, 2);
    case PrefillStep::post_quant_act:  return rows(params, 5);
    case PrefillStep::post_down:       return rows(params, 5);
    case PrefillStep::pre_rope:        break;
    }
    return 0;
}

// Heads per work-group of the q/k norm + RoPE step (one sub-group per head and token).
size_t rope_heads_per_wg(const RuntimeParams& params) {
    const auto desc = params.typed_desc<decoder_pre_attn>();
    const size_t nh = desc->q_heads + 2 * desc->kv_heads;
    return nh % 4 == 0 ? 4 : nh % 2 == 0 ? 2 : 1;
}

size_t prefill_sgm() {
    return env_size("OV_GPU_MK_PF_SGM", 4);
}

class DecoderPrefillGenerator : public KernelGenerator {
public:
    DecoderPrefillGenerator(PrefillStep step, std::string_view suffix) : KernelGenerator("decoder_attn_prefill", suffix), m_step(step) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        const auto info = step_info(m_step);
        jit.make("MK_OP", info.op);
        jit.make("MK_ST", scales_transposed(params));
        if (info.op == op_quant) {
            jit.make("MK_K", step_k(params, m_step));
            jit.make("MK_RMS", info.rms ? 1 : 0);
            jit.make("MK_EPS", is_pre(m_step) ? params.typed_desc<decoder_pre_attn>()->epsilon : params.typed_desc<decoder_post_attn>()->epsilon);
            jit.make("MK_LWS", lws);
        } else if (info.op == op_gemm) {
            jit.make("MK_K", step_k(params, m_step));
            jit.make("MK_N", rows(params, info.n_in));
            jit.make("MK_NB", info.nb);
            jit.make("MK_EPI", info.epi);
            jit.make("MK_SGM", prefill_sgm());
        } else {
            const auto desc = params.typed_desc<decoder_pre_attn>();
            jit.make("MK_D", desc->head_size);
            jit.make("MK_QH", desc->q_heads);
            jit.make("MK_KVH", desc->kv_heads);
            jit.make("MK_NH", desc->q_heads + 2 * desc->kv_heads);
            jit.make("MK_QK_EPS", desc->qk_epsilon);
            jit.make("MK_RSG", rope_heads_per_wg(params));
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using T = ArgumentDescriptor::Types;
        const auto in = [](uint32_t i) { return ArgumentDescriptor{T::INPUT, i}; };
        const auto out = [](uint32_t i) { return ArgumentDescriptor{T::OUTPUT, i}; };
        const auto ib = [](uint32_t i) { return ArgumentDescriptor{T::INTERNAL_BUFFER, i}; };
        Arguments args;
        switch (m_step) {
        case PrefillStep::pre_quant:       args = {in(0), in(1), ib(0), ib(1)}; break;
        case PrefillStep::pre_qkv:         args = {ib(0), ib(1), in(2), in(3), ib(2)}; break;
        case PrefillStep::pre_rope:        args = {ib(2), in(4), in(5), in(6), in(7), out(0), out(1), out(2)}; break;
        case PrefillStep::post_quant_attn: args = {in(0), ib(2), ib(3)}; break;
        case PrefillStep::post_o:          args = {ib(2), ib(3), in(2), in(3), in(1), out(0)}; break;
        case PrefillStep::post_quant_h:    args = {out(0), in(4), ib(2), ib(3)}; break;
        case PrefillStep::post_gate_up:    args = {ib(2), ib(3), in(5), in(6), in(7), in(8), ib(1)}; break;
        case PrefillStep::post_quant_act:  args = {ib(1), ib(2), ib(3)}; break;
        case PrefillStep::post_down:       args = {ib(2), ib(3), in(9), in(10), out(0), out(0)}; break;
        }
        args.push_back({T::SCALAR, 0});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        const PrefillStep step = m_step;
        return DispatchDataFunc{[step](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            const auto info = step_info(step);
            const size_t tokens = token_count(params.get_output_layout(0));
            auto& wg = kd.params.workGroups;
            if (info.op == op_quant) {
                wg.global = {tokens * lws, 1, 1};
                wg.local = {lws, 1, 1};
            } else if (info.op == op_gemm) {
                const size_t sgm = prefill_sgm();
                const size_t mb = 16 * sgm;
                wg.global = {(tokens + mb - 1) / mb * mb, rows(params, info.n_in) / (16 * info.nb), 1};
                wg.local = {mb, 1, 1};
            } else {
                const auto desc = params.typed_desc<decoder_pre_attn>();
                wg.global = {(desc->q_heads + 2 * desc->kv_heads) * 16, tokens, 1};
                wg.local = {16 * rope_heads_per_wg(params), 1, 1};
            }
            set_token_scalar(kd, tokens);
        }};
    }

private:
    PrefillStep m_step;
};


// Multi-token runs (prompts, and decode of several sequences under continuous batching) use the four FC
// GEMMs of oneDNN instead of the MK tile GEMM for small and large M; quantization, RMSNorm, RoPE and
// the epilogues stay in the MK stages. Single-token decode is not affected. Crossovers on B70: oneDNN
// is faster up to 32 tokens and from 129 tokens (the MK tile GEMM steps up past 128), the MK tile GEMM
// in between. On PTL-H the upper crossover was about 256.
bool use_onednn_gemm(size_t tokens) {
    static const size_t lo = env_size("OV_GPU_MK_PF_DNN_LO", 32);
    static const size_t hi = env_size("OV_GPU_MK_PF_DNN_T", 129);
    return tokens > 1 && !use_mt_decode(tokens) && (tokens <= lo || tokens >= hi);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
enum class DnnPost { none, residual_add, sum, swish, mul };

// int8 [T, K] activations with f32 per-128 scales (the MK quant stage output) x int4 [N, K]
// weights with f16 per-128 scales stored [K / 128, N] -> f16 [T, N]. One primitive per T.
class DnnGemm {
public:
    DnnGemm(int64_t k, int64_t n, DnnPost post) : m_k(k), m_n(n), m_post(post) {}

    void run(cldnn::stream& stream,
             const dnnl::engine& eng,
             int64_t t,
             const cldnn::memory::ptr& src,
             const cldnn::memory::ptr& src_scale,
             const cldnn::memory::ptr& wei,
             const cldnn::memory::ptr& wei_scale,
             const cldnn::memory::ptr& dst,
             const cldnn::memory::ptr& bin) {
        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        // Keep only the primitive of the current T (prompt lengths vary); the other layers with the same T
        // get it back from the oneDNN primitive cache.
        if (t != m_t) {
            m_prim.reset();
            m_t = t;
        }
        auto& prim = m_prim;
        const dnnl::memory::desc src_md({t, m_k}, dt::s8, tag::ab);
        const dnnl::memory::desc wei_md({m_k, m_n}, dt::s4, tag::ba);
        const dnnl::memory::desc dst_md({t, m_n}, dt::f16, tag::ab);
        const dnnl::memory::desc bin_md({t, m_n}, dt::f16, tag::ab);
        if (!prim) {
            dnnl::primitive_attr attr;
            attr.set_scales(DNNL_ARG_SRC, (1 << 0) + (1 << 1), {1, static_cast<int64_t>(group_size)}, dt::f32);
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) + (1 << 1), {static_cast<int64_t>(group_size), 1}, dt::f16);
            dnnl::post_ops po;
            if (m_post == DnnPost::residual_add || m_post == DnnPost::mul) {
                po.append_binary(m_post == DnnPost::mul ? dnnl::algorithm::binary_mul : dnnl::algorithm::binary_add, bin_md);
            } else if (m_post == DnnPost::sum) {
                po.append_sum(1.0F);
            } else if (m_post == DnnPost::swish) {
                po.append_eltwise(dnnl::algorithm::eltwise_swish, 1.0F, 0.0F);
            }
            attr.set_post_ops(po);
            prim = std::make_shared<dnnl::matmul>(dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr));
        }
        // Build the oneDNN memory objects only when T or a buffer changes, like the plugin's oneDNN impls:
        // creating them on every call cost host time on each prefill. The cache holds the buffers, so a
        // freed buffer can't come back at the same address.
        std::vector<cldnn::memory::ptr> mems{src, src_scale, wei, wei_scale, dst, bin};
        if (t != m_args_t || mems != m_mems) {
            const int64_t groups = m_k / static_cast<int64_t>(group_size);
            m_args.clear();
            m_args.insert({DNNL_ARG_SRC, src->get_onednn_memory(src_md)});
            m_args.insert({DNNL_ARG_WEIGHTS, wei->get_onednn_memory(wei_md)});
            m_args.insert({DNNL_ARG_DST, dst->get_onednn_memory(dst_md)});
            m_args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, src_scale->get_onednn_memory(dnnl::memory::desc({t, groups}, dt::f32, tag::ab))});
            m_args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wei_scale->get_onednn_memory(dnnl::memory::desc({groups, m_n}, dt::f16, tag::ab))});
            if (bin) {
                m_args.insert({DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, bin->get_onednn_memory(bin_md)});
            }
            m_args_t = t;
            m_mems = std::move(mems);
        }
        prim->execute(stream.get_onednn_stream(), m_args);
    }

private:
    int64_t m_k;
    int64_t m_n;
    DnnPost m_post;
    int64_t m_t = 0;
    std::shared_ptr<dnnl::matmul> m_prim;
    int64_t m_args_t = 0;
    std::vector<cldnn::memory::ptr> m_mems;
    std::unordered_map<int, dnnl::memory> m_args;
};

int64_t dim(const cldnn::memory::ptr& m, size_t i) {
    return static_cast<int64_t>(m->get_layout().get_shape()[i]);
}
#endif

class DecoderPreAttnOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::DecoderPreAttnOptImpl)

    Stage::Ptr decode = make_stage<DecoderPreAttnGenerator>(1, "decode");
    Stage::Ptr quant = make_stage<DecoderPrefillGenerator>(PrefillStep::pre_quant, "pf_quant");
    Stage::Ptr qkv = make_stage<DecoderPrefillGenerator>(PrefillStep::pre_qkv, "pf_qkv");
    Stage::Ptr rope = make_stage<DecoderPrefillGenerator>(PrefillStep::pre_rope, "pf_rope");
    Stage::Ptr decode_mt = make_stage<DecoderPreAttnGenerator>(4, "decode_mt");

    DecoderPreAttnOptImpl() : PrimitiveImplOCL(DecoderPreAttnOpt::get_type_info_static()) {}
    DecoderPreAttnOptImpl(const program_node& node, const RuntimeParams& params) : DecoderPreAttnOptImpl() {
        add_stage(decode, params);
        add_stage(quant, params);
        add_stage(qkv, params);
        add_stage(rope, params);
        add_stage(decode_mt, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<DecoderPreAttnOptImpl>(this);
    }

    std::vector<size_t> get_stages_execution_order(const cldnn::kernel_impl_params& impl_params) const override {
        const size_t tokens = token_count(impl_params.get_output_layout(0));
        if (tokens == 1) {
            return {0};
        }
        if (use_mt_decode(tokens)) {
            return {4};
        }
        return {1, 2, 3};
    }

    // Multi-token stages: 0 int8 activations [T, H], 1 their scales [T, H / 128], 2 QKV GEMM output [T, NH * D].
    // Decode: 3 per-head exchange of the head-norm partial sums, kept across runs and never shared.
    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        const size_t tokens = token_count(params.get_output_layout(0));
        const size_t h = params.get_input_layout(0).get_partial_shape().rbegin()->get_length();
        const size_t nqkv = params.get_input_layout(2).get_partial_shape()[0].get_length();
        return {BufferDescriptor{tokens * h, ov::element::i8}, BufferDescriptor{tokens * h / group_size, ov::element::f32},
                BufferDescriptor{tokens * nqkv, ov::element::f16}, BufferDescriptor{8 * 256, ov::element::i32, false, false}};
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance) override {
        // The arrival counters must start at zero; clear them once per allocation.
        const auto& xchg = instance.get_intermediates_memories().at(3);
        // Every shape change reinterprets the buffer into a new object over the same allocation, so compare the
        // allocation: a fill on each prefill after decode left the GPU idle in each layer. Holding the cleared
        // object keeps its allocation alive, so a new allocation can't reuse the address.
        std::vector<cldnn::event::ptr> deps = events;
        if (!m_cleared_xchg || xchg->buffer_ptr() != m_cleared_xchg->buffer_ptr()) {
            deps = {xchg->fill(instance.get_network().get_stream(), events, false)};
            m_cleared_xchg = xchg;
        }
#ifdef ENABLE_ONEDNN_FOR_GPU
        const size_t tokens = token_count(instance.get_impl_params()->get_output_layout(0));
        if (use_onednn_gemm(tokens)) {
            // Refresh kernel arguments and dispatch data like PrimitiveImplOCL::execute(); without it the MK
            // stages kept the buffers of the previous prompt length (GPU page fault in WWB).
            update_rt_params(instance);
            auto& stream = instance.get_network().get_stream();
            const auto& eng = instance.get_network().get_engine().get_onednn_engine();
            const auto& ib = instance.get_intermediates_memories();
            auto ev = execute_stage(deps, instance, quant);
            const auto w = instance.dep_memory_ptr(2);
            if (!m_qkv) {
                m_qkv = std::make_shared<DnnGemm>(dim(w, 1), dim(w, 0), DnnPost::none);
            }
            m_qkv->run(stream, eng, static_cast<int64_t>(tokens), ib[0], ib[1], w, instance.dep_memory_ptr(8), ib[2], nullptr);
            return execute_stage({ev}, instance, rope);
        }
#endif
        return PrimitiveImplOCL::execute(deps, instance);
    }

private:
    cldnn::memory::ptr m_cleared_xchg;
#ifdef ENABLE_ONEDNN_FOR_GPU
    std::shared_ptr<DnnGemm> m_qkv;
#endif
};

class DecoderPostAttnOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::DecoderPostAttnOptImpl)

    Stage::Ptr decode = make_stage<DecoderPostAttnGenerator>(1, "decode");
    Stage::Ptr quant_attn = make_stage<DecoderPrefillGenerator>(PrefillStep::post_quant_attn, "pf_quant_attn");
    Stage::Ptr o_proj = make_stage<DecoderPrefillGenerator>(PrefillStep::post_o, "pf_o");
    Stage::Ptr quant_h = make_stage<DecoderPrefillGenerator>(PrefillStep::post_quant_h, "pf_quant_h");
    Stage::Ptr gate_up = make_stage<DecoderPrefillGenerator>(PrefillStep::post_gate_up, "pf_gate_up");
    Stage::Ptr quant_act = make_stage<DecoderPrefillGenerator>(PrefillStep::post_quant_act, "pf_quant_act");
    Stage::Ptr down = make_stage<DecoderPrefillGenerator>(PrefillStep::post_down, "pf_down");
    Stage::Ptr decode_mt = make_stage<DecoderPostAttnGenerator>(4, "decode_mt");

    DecoderPostAttnOptImpl() : PrimitiveImplOCL(DecoderPostAttnOpt::get_type_info_static()) {}
    DecoderPostAttnOptImpl(const program_node& node, const RuntimeParams& params) : DecoderPostAttnOptImpl() {
        add_stage(decode, params);
        add_stage(quant_attn, params);
        add_stage(o_proj, params);
        add_stage(quant_h, params);
        add_stage(gate_up, params);
        add_stage(quant_act, params);
        add_stage(down, params);
        add_stage(decode_mt, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<DecoderPostAttnOptImpl>(this);
    }

    std::vector<size_t> get_stages_execution_order(const cldnn::kernel_impl_params& impl_params) const override {
        const size_t tokens = token_count(impl_params.get_output_layout(0));
        if (tokens == 1) {
            return {0};
        }
        if (use_mt_decode(tokens)) {
            return {7};
        }
        return {1, 2, 3, 4, 5, 6};
    }

    // 0: grid barrier state (arrivals, generation, error flag), kept across runs and never shared.
    // 1: SwiGLU output [T, F] f16. Multi-token stages: 2 int8 activations [T, F], 3 their scales [T, F / 128],
    // 4 silu(gate) [T, F] f16 (oneDNN GEMM path only).
    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        const size_t tokens = token_count(params.get_output_layout(0));
        const size_t ffn = params.get_input_layout(5).get_partial_shape()[0].get_length();
        return {BufferDescriptor{64, ov::element::i32, false, false}, BufferDescriptor{tokens * ffn, ov::element::f16},
                BufferDescriptor{tokens * ffn, ov::element::i8}, BufferDescriptor{tokens * ffn / group_size, ov::element::f32},
                BufferDescriptor{use_onednn_gemm(tokens) ? tokens * ffn : 1, ov::element::f16}};
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance) override {
        // The barrier counters must start at zero; clear them once per allocation.
        const auto& bar = instance.get_intermediates_memories().at(0);
        // Every shape change reinterprets the buffer into a new object over the same allocation, so compare the
        // allocation: a fill on each prefill after decode left the GPU idle in each layer. Holding the cleared
        // object keeps its allocation alive, so a new allocation can't reuse the address.
        std::vector<cldnn::event::ptr> deps = events;
        if (!m_cleared_barrier || bar->buffer_ptr() != m_cleared_barrier->buffer_ptr()) {
            deps = {bar->fill(instance.get_network().get_stream(), events, false)};
            m_cleared_barrier = bar;
        }
#ifdef ENABLE_ONEDNN_FOR_GPU
        const size_t tokens = token_count(instance.get_impl_params()->get_output_layout(0));
        if (use_onednn_gemm(tokens)) {
            // Refresh kernel arguments and dispatch data like PrimitiveImplOCL::execute(); without it the MK
            // stages kept the buffers of the previous prompt length (GPU page fault in WWB).
            update_rt_params(instance);
            auto& stream = instance.get_network().get_stream();
            const auto& eng = instance.get_network().get_engine().get_onednn_engine();
            const auto& ib = instance.get_intermediates_memories();
            const auto out = instance.output_memory_ptr(0);
            const auto t = static_cast<int64_t>(tokens);
            const auto wo = instance.dep_memory_ptr(2);
            const auto wg = instance.dep_memory_ptr(5);
            const auto wu = instance.dep_memory_ptr(7);
            const auto wd = instance.dep_memory_ptr(9);
            if (!m_o) {
                m_o = std::make_shared<DnnGemm>(dim(wo, 1), dim(wo, 0), DnnPost::residual_add);
                m_gate = std::make_shared<DnnGemm>(dim(wg, 1), dim(wg, 0), DnnPost::swish);
                m_up = std::make_shared<DnnGemm>(dim(wu, 1), dim(wu, 0), DnnPost::mul);
                m_down = std::make_shared<DnnGemm>(dim(wd, 1), dim(wd, 0), DnnPost::sum);
            }
            auto ev = execute_stage(deps, instance, quant_attn);
            m_o->run(stream, eng, t, ib[2], ib[3], wo, instance.dep_memory_ptr(11), out, instance.dep_memory_ptr(1));
            ev = execute_stage({ev}, instance, quant_h);
            m_gate->run(stream, eng, t, ib[2], ib[3], wg, instance.dep_memory_ptr(12), ib[4], nullptr);
            m_up->run(stream, eng, t, ib[2], ib[3], wu, instance.dep_memory_ptr(13), ib[1], ib[4]);
            ev = execute_stage({ev}, instance, quant_act);
            m_down->run(stream, eng, t, ib[2], ib[3], wd, instance.dep_memory_ptr(14), out, nullptr);
            return stream.enqueue_marker({});
        }
#endif
        return PrimitiveImplOCL::execute(deps, instance);
    }

private:
    cldnn::memory::ptr m_cleared_barrier;
#ifdef ENABLE_ONEDNN_FOR_GPU
    std::shared_ptr<DnnGemm> m_o;
    std::shared_ptr<DnnGemm> m_gate;
    std::shared_ptr<DnnGemm> m_up;
    std::shared_ptr<DnnGemm> m_down;
#endif
};

bool plain_inputs(const program_node& node) {
    for (size_t i = 0; i < node.get_dependencies().size(); i++) {
        const auto& l = node.get_input_layout(i);
        if (l.format != format::get_default_format(l.get_rank()) || static_cast<bool>(l.data_padding)) {
            return false;
        }
    }
    return true;
}

in_out_fmts_t default_formats(const program_node& node) {
    std::vector<format::type> in_fmts;
    for (size_t i = 0; i < node.get_dependencies().size(); i++) {
        in_fmts.push_back(format::get_default_format(node.get_input_layout(i).get_rank()));
    }
    std::vector<format::type> out_fmts;
    for (size_t i = 0; i < node.get_outputs_count(); i++) {
        out_fmts.push_back(format::get_default_format(node.get_output_layout(i).get_rank()));
    }
    return {in_fmts, out_fmts};
}

}  // namespace

std::unique_ptr<primitive_impl> DecoderPreAttnOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    OPENVINO_ASSERT(node.is_type<decoder_pre_attn>());
    return std::make_unique<DecoderPreAttnOptImpl>(node, params);
}

in_out_fmts_t DecoderPreAttnOpt::query_formats(const program_node& node) const {
    return default_formats(node);
}

bool DecoderPreAttnOpt::validate_impl(const program_node& node) const {
    return plain_inputs(node);
}

std::unique_ptr<primitive_impl> DecoderPostAttnOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    OPENVINO_ASSERT(node.is_type<decoder_post_attn>());
    return std::make_unique<DecoderPostAttnOptImpl>(node, params);
}

in_out_fmts_t DecoderPostAttnOpt::query_formats(const program_node& node) const {
    return default_formats(node);
}

bool DecoderPostAttnOpt::validate_impl(const program_node& node) const {
    return plain_inputs(node);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::DecoderPreAttnOptImpl)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::DecoderPostAttnOptImpl)
