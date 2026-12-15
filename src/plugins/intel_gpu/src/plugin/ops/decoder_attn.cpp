// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/decoder_attn.hpp"

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/primitives/decoder_attn.hpp"

namespace ov::op::internal {
using ov::intel_gpu::op::DecoderPostAttn;
using ov::intel_gpu::op::DecoderPreAttn;
}  // namespace ov::op::internal

namespace ov::intel_gpu {

static void CreateDecoderPreAttnOp(ProgramBuilder& p, const std::shared_ptr<op::DecoderPreAttn>& op) {
    validate_inputs_count(op, {9, 14, 16});
    cldnn::decoder_pre_attn prim(layer_type_name_ID(op),
                                 p.GetInputInfo(op),
                                 op->get_q_heads(),
                                 op->get_kv_heads(),
                                 op->get_head_size(),
                                 op->get_epsilon(),
                                 op->get_qk_epsilon());
    prim.num_outputs = op->get_output_size();
    prim.output_data_types = get_output_data_types(op);
    p.add_primitive(*op, prim);
}

static void CreateDecoderPostAttnOp(ProgramBuilder& p, const std::shared_ptr<op::DecoderPostAttn>& op) {
    validate_inputs_count(op, {15});
    cldnn::decoder_post_attn prim(layer_type_name_ID(op), p.GetInputInfo(op), op->get_epsilon());
    prim.output_data_types = get_output_data_types(op);
    p.add_primitive(*op, prim);
}

REGISTER_FACTORY_IMPL(internal, DecoderPreAttn);
REGISTER_FACTORY_IMPL(internal, DecoderPostAttn);

}  // namespace ov::intel_gpu
