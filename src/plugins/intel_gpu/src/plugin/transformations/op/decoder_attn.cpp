// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/decoder_attn.hpp"

#include "openvino/core/attribute_visitor.hpp"

namespace ov::intel_gpu::op {

namespace {

// Number of tokens: product of all dims but the last one.
ov::Dimension token_dim(const ov::PartialShape& ps) {
    if (ps.rank().is_dynamic()) {
        return ov::Dimension::dynamic();
    }
    ov::Dimension tokens = 1;
    for (size_t i = 0; i + 1 < ps.size(); ++i) {
        tokens *= ps[i];
    }
    return tokens;
}

}  // namespace

DecoderPreAttn::DecoderPreAttn(const ov::OutputVector& args, size_t q_heads, size_t kv_heads, size_t head_size, float epsilon, float qk_epsilon)
    : Op(args),
      m_q_heads(q_heads),
      m_kv_heads(kv_heads),
      m_head_size(head_size),
      m_epsilon(epsilon),
      m_qk_epsilon(qk_epsilon) {
    validate_and_infer_types();
}

void DecoderPreAttn::validate_and_infer_types() {
    NODE_VALIDATION_CHECK(this, get_input_size() == 9 || get_input_size() == 14 || get_input_size() == 16, "DecoderPreAttn expects 9, 14 or 16 inputs");
    const auto tokens = token_dim(get_input_partial_shape(0));
    const auto type = get_input_element_type(0);
    const auto q_width = static_cast<int64_t>(m_q_heads * m_head_size);
    const auto kv_width = static_cast<int64_t>(m_kv_heads * m_head_size);
    set_output_type(0, type, ov::PartialShape{tokens, q_width});
    set_output_type(1, type, ov::PartialShape{tokens, kv_width});
    set_output_type(2, type, ov::PartialShape{tokens, kv_width});
}

bool DecoderPreAttn::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("q_heads", m_q_heads);
    visitor.on_attribute("kv_heads", m_kv_heads);
    visitor.on_attribute("head_size", m_head_size);
    visitor.on_attribute("epsilon", m_epsilon);
    visitor.on_attribute("qk_epsilon", m_qk_epsilon);
    return true;
}

std::shared_ptr<ov::Node> DecoderPreAttn::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    return std::make_shared<DecoderPreAttn>(new_args, m_q_heads, m_kv_heads, m_head_size, m_epsilon, m_qk_epsilon);
}

DecoderPostAttn::DecoderPostAttn(const ov::OutputVector& args, float epsilon) : Op(args), m_epsilon(epsilon) {
    validate_and_infer_types();
}

void DecoderPostAttn::validate_and_infer_types() {
    NODE_VALIDATION_CHECK(this, get_input_size() == 15, "DecoderPostAttn expects 15 inputs");
    set_output_type(0, get_input_element_type(1), get_input_partial_shape(1));
}

bool DecoderPostAttn::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("epsilon", m_epsilon);
    return true;
}

std::shared_ptr<ov::Node> DecoderPostAttn::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    return std::make_shared<DecoderPostAttn>(new_args, m_epsilon);
}

}  // namespace ov::intel_gpu::op
