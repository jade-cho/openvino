// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decoder_attn_inst.h"
#include "json_object.h"
#include "primitive_type_base.h"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(decoder_pre_attn);
GPU_DEFINE_PRIMITIVE_TYPE_ID(decoder_post_attn);

template <typename ShapeType>
std::vector<layout> decoder_pre_attn_inst::calc_output_layouts(const decoder_pre_attn_node& /*node*/, const kernel_impl_params& impl_param) {
    const auto desc = impl_param.typed_desc<decoder_pre_attn>();
    const auto& hidden_layout = impl_param.get_input_layout(0);
    const auto& hidden = hidden_layout.get_partial_shape();
    ov::Dimension tokens = 1;
    for (size_t i = 0; i + 1 < hidden.size(); ++i) {
        tokens *= hidden[i];
    }
    const auto q_width = static_cast<int64_t>(desc->q_heads * desc->head_size);
    const auto kv_width = static_cast<int64_t>(desc->kv_heads * desc->head_size);
    const auto dt = hidden_layout.data_type;
    return {layout{ov::PartialShape{tokens, q_width}, dt, format::bfyx},
            layout{ov::PartialShape{tokens, kv_width}, dt, format::bfyx},
            layout{ov::PartialShape{tokens, kv_width}, dt, format::bfyx}};
}

template std::vector<layout> decoder_pre_attn_inst::calc_output_layouts<ov::PartialShape>(const decoder_pre_attn_node& node,
                                                                                          const kernel_impl_params& impl_param);

std::string decoder_pre_attn_inst::to_string(const decoder_pre_attn_node& node) {
    auto node_info = node.desc_to_json();
    auto desc = node.get_primitive();
    json_composite info;
    info.add("q_heads", desc->q_heads);
    info.add("kv_heads", desc->kv_heads);
    info.add("head_size", desc->head_size);
    info.add("epsilon", desc->epsilon);
    info.add("qk_epsilon", desc->qk_epsilon);
    node_info->add("decoder_pre_attn_info", info);
    std::stringstream primitive_description;
    node_info->dump(primitive_description);
    return primitive_description.str();
}

decoder_pre_attn_inst::typed_primitive_inst(network& network, const decoder_pre_attn_node& node) : parent(network, node) {}

template <typename ShapeType>
std::vector<layout> decoder_post_attn_inst::calc_output_layouts(const decoder_post_attn_node& /*node*/, const kernel_impl_params& impl_param) {
    const auto& residual_layout = impl_param.get_input_layout(1);
    const auto& shape = residual_layout.get_partial_shape();
    return {layout{shape, residual_layout.data_type, format::get_default_format(shape.size())}};
}

template std::vector<layout> decoder_post_attn_inst::calc_output_layouts<ov::PartialShape>(const decoder_post_attn_node& node,
                                                                                            const kernel_impl_params& impl_param);

std::string decoder_post_attn_inst::to_string(const decoder_post_attn_node& node) {
    auto node_info = node.desc_to_json();
    auto desc = node.get_primitive();
    json_composite info;
    info.add("epsilon", desc->epsilon);
    node_info->add("decoder_post_attn_info", info);
    std::stringstream primitive_description;
    node_info->dump(primitive_description);
    return primitive_description.str();
}

decoder_post_attn_inst::typed_primitive_inst(network& network, const decoder_post_attn_node& node) : parent(network, node) {}

}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::decoder_pre_attn)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::decoder_post_attn)
