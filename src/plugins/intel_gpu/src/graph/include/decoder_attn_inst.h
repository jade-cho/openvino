// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <string>

#include "intel_gpu/primitives/decoder_attn.hpp"
#include "primitive_inst.h"

namespace cldnn {

template <>
struct typed_program_node<decoder_pre_attn> : public typed_program_node_base<decoder_pre_attn> {
    using parent = typed_program_node_base<decoder_pre_attn>;

public:
    using parent::parent;

    std::vector<size_t> get_shape_infer_dependencies() const override {
        return {};
    }
};
using decoder_pre_attn_node = typed_program_node<decoder_pre_attn>;

template <>
class typed_primitive_inst<decoder_pre_attn> : public typed_primitive_inst_base<decoder_pre_attn> {
    using parent = typed_primitive_inst_base<decoder_pre_attn>;
    using parent::parent;

public:
    template <typename ShapeType>
    static std::vector<layout> calc_output_layouts(const decoder_pre_attn_node& /*node*/, const kernel_impl_params& impl_params);
    static layout calc_output_layout(const decoder_pre_attn_node& node, const kernel_impl_params& impl_params) {
        return calc_output_layouts<ov::PartialShape>(node, impl_params)[0];
    }

    static std::string to_string(const decoder_pre_attn_node& node);

    typed_primitive_inst(network& network, const decoder_pre_attn_node& node);
};
using decoder_pre_attn_inst = typed_primitive_inst<decoder_pre_attn>;

template <>
struct typed_program_node<decoder_post_attn> : public typed_program_node_base<decoder_post_attn> {
    using parent = typed_program_node_base<decoder_post_attn>;

public:
    using parent::parent;

    std::vector<size_t> get_shape_infer_dependencies() const override {
        return {};
    }
};
using decoder_post_attn_node = typed_program_node<decoder_post_attn>;

template <>
class typed_primitive_inst<decoder_post_attn> : public typed_primitive_inst_base<decoder_post_attn> {
    using parent = typed_primitive_inst_base<decoder_post_attn>;
    using parent::parent;

public:
    template <typename ShapeType>
    static std::vector<layout> calc_output_layouts(const decoder_post_attn_node& /*node*/, const kernel_impl_params& impl_params);
    static layout calc_output_layout(const decoder_post_attn_node& node, const kernel_impl_params& impl_params) {
        return calc_output_layouts<ov::PartialShape>(node, impl_params)[0];
    }

    static std::string to_string(const decoder_post_attn_node& node);

    typed_primitive_inst(network& network, const decoder_post_attn_node& node);
};
using decoder_post_attn_inst = typed_primitive_inst<decoder_post_attn>;

}  // namespace cldnn
