// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_decoder_attn.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>

#include "fuse_rms_rope.hpp"
#include "intel_gpu/op/decoder_attn.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace ov::intel_gpu {
namespace {

using ov::intel_gpu::op::FullyConnectedCompressed;

constexpr int64_t group_size = 128;

ov::Output<ov::Node> skip_views(ov::Output<ov::Node> out) {
    while (ov::is_type<ov::op::v1::Reshape>(out.get_node())) {
        out = out.get_node()->input_value(0);
    }
    return out;
}

// The only consumer of out, or nullptr.
std::shared_ptr<ov::Node> single_user(const ov::Output<ov::Node>& out) {
    const auto users = out.get_target_inputs();
    return users.size() == 1 ? users.begin()->get_node()->shared_from_this() : nullptr;
}

// Symmetric int4 FC with [N, K] weights, per-128 group scales and no bias / zero point, as the kernels expect.
std::shared_ptr<FullyConnectedCompressed> int4_fc(const std::shared_ptr<ov::Node>& node) {
    auto fc = ov::as_type_ptr<FullyConnectedCompressed>(node);
    if (!fc || fc->get_input_size() != 4 || fc->get_weights_layout() != ov::intel_gpu::op::FcWeightsLayout::NK || !fc->get_transpose_b_scale() ||
        fc->get_input_element_type(0) != ov::element::f16 || fc->get_output_element_type(0) != ov::element::f16 ||
        fc->get_input_element_type(1) != ov::element::i4 || fc->get_input_element_type(3) != ov::element::f16 ||
        !ov::is_type<ov::op::v0::Constant>(fc->get_input_node_ptr(1)) || !ov::is_type<ov::op::v0::Constant>(fc->get_input_node_ptr(3))) {
        return nullptr;
    }
    const auto& w = fc->get_input_partial_shape(1);
    const auto& s = fc->get_input_partial_shape(3);
    if (w.is_dynamic() || s.is_dynamic() || w.size() != 2 || s.size() != 2) {
        return nullptr;
    }
    const auto n = w[0].get_length();
    const auto k = w[1].get_length();
    if (k % 512 != 0 || s[0].get_length() != n || s[1].get_length() != k / group_size) {
        return nullptr;
    }
    return fc;
}

std::shared_ptr<ov::op::internal::RMS> f16_rms(const std::shared_ptr<ov::Node>& node) {
    auto rms = ov::as_type_ptr<ov::op::internal::RMS>(node);
    if (!rms || !rms->get_elementwise_affine() || rms->get_input_size() != 2 || rms->get_input_element_type(0) != ov::element::f16 ||
        rms->get_output_element_type(0) != ov::element::f16) {
        return nullptr;
    }
    return rms;
}

// RotateHalf RoPE over the whole head with the head RMSNorm fused in (FuseRMSRoPE), f16 everywhere.
std::shared_ptr<ov::op::internal::RoPE> fused_norm_rope(const std::shared_ptr<ov::Node>& node, float& eps) {
    auto rope = ov::as_type_ptr<ov::op::internal::RoPE>(node);
    if (!rope || rope->get_input_size() != 4) {
        return nullptr;
    }
    const auto& c = rope->get_config();
    if (c.gather_position_arg_id != 0 || c.is_qwen || c.is_chatglm || c.is_ltx_video || c.is_interleaved || c.input_interleaved || c.input_trans0213 ||
        c.output_trans0213 || c.slice_start != 0 || c.slice_stop != 0 || c.support_2d_rope || c.support_3d_rope || c.use_rope_cache) {
        return nullptr;
    }
    const auto& ps = rope->get_input_partial_shape(0);
    if (ps.rank().is_dynamic() || ps.size() != 4 || ps[3].is_dynamic() || static_cast<size_t>(ps[3].get_length()) != c.rotary_ndims ||
        ps[2].is_dynamic() || ps[2].get_length() != 1) {
        return nullptr;
    }
    const auto& rt = rope->get_rt_info();
    const auto it = rt.find(fuse_rms_rope_epsilon_key);
    if (it == rt.end()) {
        return nullptr;
    }
    eps = it->second.as<float>();
    return rope;
}

// [N, K / G] scales as a [K / G, N] constant: the layout oneDNN expects for grouped weight scales.
ov::Output<ov::Node> transposed_scales(const ov::Output<ov::Node>& scales) {
    auto c = ov::as_type_ptr<ov::op::v0::Constant>(scales.get_node_shared_ptr());
    const auto shape = c->get_shape();
    const auto* src = c->get_data_ptr<ov::float16>();
    std::vector<ov::float16> dst(shape[0] * shape[1]);
    for (size_t n = 0; n < shape[0]; n++) {
        for (size_t g = 0; g < shape[1]; g++) {
            dst[g * shape[0] + n] = src[n * shape[1] + g];
        }
    }
    return std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{shape[1], shape[0]}, dst);
}

// The OCL kernels read the oneDNN [K / G, N] scales too, so the [N, K / G] original is dropped.
// OV_GPU_MK_SCALES_T=0 keeps both copies.
std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> kernel_and_dnn_scales(const ov::Output<ov::Node>& scales) {
    auto t = transposed_scales(scales);
    if (const char* e = std::getenv("OV_GPU_MK_SCALES_T"); e != nullptr && std::string(e) == "0") {
        return {scales, t};
    }
    return {t, t};
}

// The decode kernel also writes the new token into the KV cache when the cache is the 4-bit layout it knows
// (block 16, K by channel: [blocks, kv_heads, 16 / 2 + 4, D] bytes; V by token: [blocks, kv_heads, 16, D / 2 + 4] bytes)
// and a head is one work-group. OV_GPU_MK_KV=0 keeps the update in paged attention.
// Skips Convert / Reshape / Unsqueeze / Squeeze / Transpose (single data input) back from out.
ov::Output<ov::Node> skip_casts(ov::Output<ov::Node> out) {
    while (ov::is_type<ov::op::v0::Convert>(out.get_node()) || ov::is_type<ov::op::v1::Reshape>(out.get_node()) ||
           ov::is_type<ov::op::v0::Unsqueeze>(out.get_node()) || ov::is_type<ov::op::v0::Squeeze>(out.get_node()) ||
           ov::is_type<ov::op::v1::Transpose>(out.get_node())) {
        out = out.get_node()->input_value(0);
    }
    return out;
}

// cos / sin table of RotateHalf RoPE built as cos(concat(f, f)) with f = MatMul(inv_freq, positions), f32, where the
// positions come from a rank-1 integer Parameter through casts / reshapes only. Returns inv_freq [D / 2] as an f32
// constant and that Parameter, so the decode kernel computes the table from the token's own position id (not from
// past_lens, which cache eviction or sparse attention make smaller), or {nullptr, {}} when the table has another form.
std::pair<std::shared_ptr<ov::op::v0::Constant>, ov::Output<ov::Node>> rope_inv_freq(const ov::Output<ov::Node>& cos_in,
                                                                                    const ov::Output<ov::Node>& sin_in,
                                                                                    size_t head_size) {
    auto cos = ov::as_type_ptr<ov::op::v0::Cos>(skip_casts(cos_in).get_node_shared_ptr());
    auto sin = ov::as_type_ptr<ov::op::v0::Sin>(skip_casts(sin_in).get_node_shared_ptr());
    if (!cos || !sin || cos->input_value(0) != sin->input_value(0) || cos->get_input_element_type(0) != ov::element::f32) {
        return {};
    }
    auto concat = ov::as_type_ptr<ov::op::v0::Concat>(cos->get_input_node_shared_ptr(0));
    if (!concat || concat->get_input_size() != 2 || concat->input_value(0) != concat->input_value(1)) {
        return {};
    }
    auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(skip_casts(concat->input_value(0)).get_node_shared_ptr());
    if (!matmul || matmul->get_output_element_type(0) != ov::element::f32) {
        return {};
    }
    for (size_t i = 0; i < 2; i++) {
        auto c = ov::as_type_ptr<ov::op::v0::Constant>(skip_casts(matmul->input_value(i)).get_node_shared_ptr());
        const auto pos = skip_casts(matmul->input_value(1 - i));
        const auto& pos_ps = pos.get_partial_shape();
        if (c && ov::shape_size(c->get_shape()) == head_size / 2 && ov::is_type<ov::op::v0::Parameter>(pos.get_node()) &&
            pos.get_element_type().is_integral_number() && pos_ps.rank().is_static() && pos_ps.size() == 1) {
            return {std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{head_size / 2}, c->cast_vector<float>()), pos};
        }
    }
    return {};
}

bool kv_update_fusable(const std::shared_ptr<ov::op::PagedAttentionExtension>& pa, size_t kv_heads, size_t head_size) {
    if (const char* v = std::getenv("OV_GPU_MK_KV"); v != nullptr && std::string(v) == "0") {
        return false;
    }
    if (const char* v = std::getenv("OV_GPU_MK_PRE_SPLIT"); v != nullptr && *v != '\0' && std::string(v) != "1") {
        return false;
    }
    // A 4-bit cache is stored as 8-bit elements (two values per byte); the shapes below single it out.
    const auto is_u4 = [](const ov::element::Type& t) {
        return t == ov::element::u8 || t == ov::element::i8;
    };
    // Cache rotation runs before the update in paged attention, so it must stay there.
    if (pa->get_input_size() > 14 && ov::is_type<ov::op::v0::Parameter>(pa->get_input_node_ptr(14)) && pa->get_input_partial_shape(14).is_dynamic()) {
        return false;
    }
    const auto& k = pa->get_input_partial_shape(3);
    const auto& v = pa->get_input_partial_shape(4);
    const auto dims_are = [](const ov::PartialShape& ps, std::array<int64_t, 3> d) {
        return ps.rank().is_static() && ps.size() == 4 && ps[1].is_static() && ps[2].is_static() && ps[3].is_static() &&
               ps[1].get_length() == d[0] && ps[2].get_length() == d[1] && ps[3].get_length() == d[2];
    };
    const auto kvh = static_cast<int64_t>(kv_heads);
    const auto d = static_cast<int64_t>(head_size);
    return is_u4(pa->get_input_element_type(3)) && is_u4(pa->get_input_element_type(4)) && dims_are(k, {kvh, 16 / 2 + 4, d}) &&
           dims_are(v, {kvh, 16, d / 2 + 4});
}

ov::Output<ov::Node> other_input(const std::shared_ptr<ov::Node>& add, const ov::Node* known) {
    return add->get_input_node_ptr(0) == known ? add->input_value(1) : add->input_value(0);
}

}  // namespace

bool FuseDecoderPreAttn::run_on_model(const std::shared_ptr<ov::Model>& model) {
    size_t fused = 0;
    size_t fused_kv = 0;
    for (const auto& node : model->get_ordered_ops()) {
        auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node);
        if (!pa) {
            continue;
        }
        float q_eps = 0.0F;
        float k_eps = 0.0F;
        auto q_rope = fused_norm_rope(skip_views(pa->input_value(0)).get_node_shared_ptr(), q_eps);
        auto k_rope = fused_norm_rope(skip_views(pa->input_value(1)).get_node_shared_ptr(), k_eps);
        const auto v_out = skip_views(pa->input_value(2));
        if (!q_rope || !k_rope || q_eps != k_eps) {
            continue;
        }
        auto split = ov::as_type_ptr<ov::op::v1::VariadicSplit>(v_out.get_node_shared_ptr());
        const auto q_src = skip_views(q_rope->input_value(0));
        const auto k_src = skip_views(k_rope->input_value(0));
        if (!split || v_out.get_index() != 2 || q_src.get_node() != split.get() || q_src.get_index() != 0 || k_src.get_node() != split.get() ||
            k_src.get_index() != 1 || q_rope->input_value(1) != k_rope->input_value(1) || q_rope->input_value(2) != k_rope->input_value(2)) {
            continue;
        }
        auto fc = int4_fc(split->get_input_node_shared_ptr(0));
        if (!fc || fc->output(0).get_target_inputs().size() != 1) {
            continue;
        }
        auto rms = f16_rms(fc->get_input_node_shared_ptr(0));
        if (!rms || rms->output(0).get_target_inputs().size() != 1) {
            continue;
        }
        const auto head_size = static_cast<size_t>(q_rope->get_input_partial_shape(0)[3].get_length());
        const auto& q_ps = q_rope->get_input_partial_shape(0);
        const auto& k_ps = k_rope->get_input_partial_shape(0);
        if (q_ps[1].is_dynamic() || k_ps[1].is_dynamic() || head_size != 128) {
            continue;
        }
        const auto q_heads = static_cast<size_t>(q_ps[1].get_length());
        const auto kv_heads = static_cast<size_t>(k_ps[1].get_length());
        const auto& v_ps = split->get_output_partial_shape(2);
        if (v_ps.rank().is_dynamic() || v_ps[v_ps.size() - 1].is_dynamic() ||
            static_cast<size_t>(v_ps[v_ps.size() - 1].get_length()) != kv_heads * head_size ||
            static_cast<size_t>(fc->get_input_partial_shape(1)[0].get_length()) != (q_heads + 2 * kv_heads) * head_size) {
            continue;
        }

        const auto qkv_s = kernel_and_dnn_scales(fc->input_value(3));
        ov::OutputVector args{rms->input_value(0),
                              rms->input_value(1),
                              fc->input_value(1),
                              qkv_s.first,
                              q_rope->input_value(1),
                              q_rope->input_value(2),
                              q_rope->input_value(3),
                              k_rope->input_value(3),
                              qkv_s.second};
        const bool fuse_kv = kv_update_fusable(pa, kv_heads, head_size);
        if (fuse_kv) {
            // key_cache, value_cache, past_lens, block_indices, block_indices_begins
            for (size_t i : {3, 4, 5, 7, 8}) {
                args.push_back(pa->input_value(i));
            }
            pa->get_rt_info()["mk_kv_update_in_decode"] = true;
            // The decode kernel takes the token position from position_ids and computes the cos / sin table itself.
            if (const char* e = std::getenv("OV_GPU_MK_ROPE"); !e || std::string(e) != "0") {
                if (auto [inv_freq, positions] = rope_inv_freq(q_rope->input_value(1), q_rope->input_value(2), head_size); inv_freq) {
                    args.push_back(inv_freq);
                    args.push_back(positions);
                }
            }
        }
        auto pre = std::make_shared<ov::intel_gpu::op::DecoderPreAttn>(args,
                                                                       q_heads,
                                                                       kv_heads,
                                                                       head_size,
                                                                       static_cast<float>(rms->get_epsilon()),
                                                                       q_eps);
        pre->set_friendly_name(fc->get_friendly_name() + "_decoder_pre_attn");
        ov::copy_runtime_info({rms, fc, split, q_rope, k_rope}, pre);
        for (size_t i = 0; i < 3; i++) {
            pa->input(i).replace_source_output(pre->output(i));
        }
        fused++;
        fused_kv += fuse_kv ? 1 : 0;
    }
    std::cout << "[MK] FuseDecoderPreAttn: " << fused << " (kv update fused: " << fused_kv << ")" << std::endl;
    return fused > 0;
}

bool FuseDecoderPostAttn::run_on_model(const std::shared_ptr<ov::Model>& model) {
    size_t fused = 0;
    for (const auto& node : model->get_ordered_ops()) {
        auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node);
        if (!pa) {
            continue;
        }
        // PA -> [Reshape] -> o_proj
        auto o_user = single_user(pa->output(0));
        auto attn = pa->output(0);
        if (o_user && ov::is_type<ov::op::v1::Reshape>(o_user)) {
            attn = o_user->output(0);
            o_user = single_user(attn);
        }
        auto o_fc = int4_fc(o_user);
        if (!o_fc) {
            continue;
        }
        auto add = ov::as_type_ptr<ov::op::v1::Add>(single_user(o_fc->output(0)));
        if (!add || add->get_output_element_type(0) != ov::element::f16) {
            continue;
        }
        const auto residual = other_input(add, o_fc.get());
        if (residual.get_partial_shape() != add->get_output_partial_shape(0)) {
            continue;
        }
        // h_mid = Add feeds exactly the post-attention RMSNorm and the final residual Add.
        std::shared_ptr<ov::op::internal::RMS> rms;
        std::shared_ptr<ov::op::v1::Add> add_1;
        const auto add_users = add->output(0).get_target_inputs();
        if (add_users.size() != 2) {
            continue;
        }
        for (const auto& in : add_users) {
            auto user = in.get_node()->shared_from_this();
            if (auto r = f16_rms(user)) {
                rms = r;
            } else if (auto a = ov::as_type_ptr<ov::op::v1::Add>(user)) {
                add_1 = a;
            }
        }
        if (!rms || !add_1) {
            continue;
        }
        std::shared_ptr<FullyConnectedCompressed> gate_fc;
        std::shared_ptr<FullyConnectedCompressed> up_fc;
        std::shared_ptr<ov::Node> swish;
        const auto rms_users = rms->output(0).get_target_inputs();
        if (rms_users.size() != 2) {
            continue;
        }
        for (const auto& in : rms_users) {
            auto fc = int4_fc(in.get_node()->shared_from_this());
            if (!fc || fc->output(0).get_target_inputs().size() != 1) {
                break;
            }
            auto user = single_user(fc->output(0));
            if (ov::is_type<ov::op::v4::Swish>(user) && user->get_input_size() == 1) {
                gate_fc = fc;
                swish = user;
            } else {
                up_fc = fc;
            }
        }
        if (!gate_fc || !up_fc) {
            continue;
        }
        auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(single_user(swish->output(0)));
        if (!mul || single_user(up_fc->output(0)) != mul) {
            continue;
        }
        auto down_fc = int4_fc(single_user(mul->output(0)));
        if (!down_fc || single_user(down_fc->output(0)) != add_1 || other_input(add_1, down_fc.get()).get_node() != add.get()) {
            continue;
        }

        const auto o_s = kernel_and_dnn_scales(o_fc->input_value(3));
        const auto g_s = kernel_and_dnn_scales(gate_fc->input_value(3));
        const auto u_s = kernel_and_dnn_scales(up_fc->input_value(3));
        const auto d_s = kernel_and_dnn_scales(down_fc->input_value(3));
        auto post = std::make_shared<ov::intel_gpu::op::DecoderPostAttn>(ov::OutputVector{attn,
                                                                                          residual,
                                                                                          o_fc->input_value(1),
                                                                                          o_s.first,
                                                                                          rms->input_value(1),
                                                                                          gate_fc->input_value(1),
                                                                                          g_s.first,
                                                                                          up_fc->input_value(1),
                                                                                          u_s.first,
                                                                                          down_fc->input_value(1),
                                                                                          d_s.first,
                                                                                          o_s.second,
                                                                                          g_s.second,
                                                                                          u_s.second,
                                                                                          d_s.second},
                                                                         static_cast<float>(rms->get_epsilon()));
        post->set_friendly_name(add_1->get_friendly_name());
        ov::copy_runtime_info({o_fc, add, rms, gate_fc, up_fc, swish, mul, down_fc, add_1}, post);
        ov::replace_node(add_1, post);
        fused++;
    }
    std::cout << "[MK] FuseDecoderPostAttn: " << fused << std::endl;
    return fused > 0;
}

}  // namespace ov::intel_gpu
