// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

/// \brief Decoder layer part before attention (megakernel PoC):
/// RMSNorm -> fused QKV int4 FC -> per-head q/k RMSNorm -> RoPE (rotate half).
///
/// Inputs:  0 hidden [T.., H] f16, 1 norm gamma [H], 2 qkv weights i4 [QKV, H], 3 qkv scales f16 [QKV, H / G],
///          4 cos [T, D], 5 sin [T, D], 6 q norm gamma [D], 7 k norm gamma [D],
///          8 qkv scales transposed [H / G, QKV] (oneDNN prefill GEMM)
/// Outputs: 0 q [T, QH * D], 1 k [T, KVH * D], 2 v [T, KVH * D] (the paged attention inputs)
class DecoderPreAttn : public ov::op::Op {
public:
    OPENVINO_OP("DecoderPreAttn", "gpu_opset");

    DecoderPreAttn() = default;
    DecoderPreAttn(const ov::OutputVector& args, size_t q_heads, size_t kv_heads, size_t head_size, float epsilon, float qk_epsilon);

    void validate_and_infer_types() override;
    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    size_t get_q_heads() const {
        return m_q_heads;
    }
    size_t get_kv_heads() const {
        return m_kv_heads;
    }
    size_t get_head_size() const {
        return m_head_size;
    }
    float get_epsilon() const {
        return m_epsilon;
    }
    float get_qk_epsilon() const {
        return m_qk_epsilon;
    }

private:
    size_t m_q_heads = 0;
    size_t m_kv_heads = 0;
    size_t m_head_size = 0;
    float m_epsilon = 0.0F;
    float m_qk_epsilon = 0.0F;
};

/// \brief Decoder layer part after attention (megakernel PoC):
/// int4 o_proj + residual -> RMSNorm -> int4 gate/up + SwiGLU -> int4 down + residual.
///
/// Inputs: 0 attention output [T.., A] f16, 1 residual [T.., H] f16, 2/3 o_proj weights/scales,
///         4 norm gamma [H], 5/6 gate weights/scales, 7/8 up weights/scales, 9/10 down weights/scales,
///         11..14 o / gate / up / down scales transposed [K / G, N] (oneDNN prefill GEMM)
/// Output: 0 layer output, shape of the residual
class DecoderPostAttn : public ov::op::Op {
public:
    OPENVINO_OP("DecoderPostAttn", "gpu_opset");

    DecoderPostAttn() = default;
    DecoderPostAttn(const ov::OutputVector& args, float epsilon);

    void validate_and_infer_types() override;
    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    float get_epsilon() const {
        return m_epsilon;
    }

private:
    float m_epsilon = 0.0F;
};

}  // namespace ov::intel_gpu::op
