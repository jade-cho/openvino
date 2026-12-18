// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "decoder_attn_inst.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

// Megakernel PoC impls. The fusion passes only create these primitives for the shapes the kernels
// support (f16 activations, symmetric int4 weights with group 128), so validation is minimal.
struct DecoderPreAttnOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::decoder_pre_attn::opt")
    explicit DecoderPreAttnOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] in_out_fmts_t query_formats(const program_node& node) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override;
};

struct DecoderPostAttnOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::decoder_post_attn::opt")
    explicit DecoderPostAttnOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] in_out_fmts_t query_formats(const program_node& node) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override;
};

}  // namespace ov::intel_gpu::ocl
