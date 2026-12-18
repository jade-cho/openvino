// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/manager.hpp"

namespace ov::intel_gpu {

// Megakernel PoC: replaces the decoder layer part before paged attention
// (RMSNorm -> fused QKV int4 FC -> VariadicSplit -> q/k RoPE with fused head RMSNorm) by DecoderPreAttn.
class FuseDecoderPreAttn : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("FuseDecoderPreAttn");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

// Megakernel PoC: replaces the decoder layer part after paged attention
// (o_proj + residual -> RMSNorm -> gate/up + SwiGLU -> down + residual) by DecoderPostAttn.
class FuseDecoderPostAttn : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("FuseDecoderPostAttn");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::intel_gpu
