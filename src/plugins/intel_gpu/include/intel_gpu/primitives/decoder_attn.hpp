// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vector>

#include "primitive.hpp"

namespace cldnn {

/// @brief Megakernel PoC: decoder layer part before attention (see ov::intel_gpu::op::DecoderPreAttn).
struct decoder_pre_attn : public primitive_base<decoder_pre_attn> {
    CLDNN_DECLARE_PRIMITIVE(decoder_pre_attn)

    decoder_pre_attn() : primitive_base("", {}) {}

    decoder_pre_attn(const primitive_id& id,
                     const std::vector<input_info>& inputs,
                     size_t q_heads,
                     size_t kv_heads,
                     size_t head_size,
                     float epsilon,
                     float qk_epsilon)
        : primitive_base(id, inputs, 3, std::vector<optional_data_type>(3, optional_data_type()), std::vector<padding>(3, padding())),
          q_heads(q_heads),
          kv_heads(kv_heads),
          head_size(head_size),
          epsilon(epsilon),
          qk_epsilon(qk_epsilon) {}

    size_t q_heads = 0;
    size_t kv_heads = 0;
    size_t head_size = 0;
    float epsilon = 0.0F;
    float qk_epsilon = 0.0F;

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, q_heads);
        seed = hash_combine(seed, kv_heads);
        seed = hash_combine(seed, head_size);
        seed = hash_combine(seed, epsilon);
        seed = hash_combine(seed, qk_epsilon);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }
        auto rhs_casted = downcast<const decoder_pre_attn>(rhs);
        return q_heads == rhs_casted.q_heads && kv_heads == rhs_casted.kv_heads && head_size == rhs_casted.head_size &&
               epsilon == rhs_casted.epsilon && qk_epsilon == rhs_casted.qk_epsilon;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<decoder_pre_attn>::save(ob);
        ob << q_heads;
        ob << kv_heads;
        ob << head_size;
        ob << epsilon;
        ob << qk_epsilon;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<decoder_pre_attn>::load(ib);
        ib >> q_heads;
        ib >> kv_heads;
        ib >> head_size;
        ib >> epsilon;
        ib >> qk_epsilon;
    }
};

/// @brief Megakernel PoC: decoder layer part after attention (see ov::intel_gpu::op::DecoderPostAttn).
struct decoder_post_attn : public primitive_base<decoder_post_attn> {
    CLDNN_DECLARE_PRIMITIVE(decoder_post_attn)

    decoder_post_attn() : primitive_base("", {}) {}

    decoder_post_attn(const primitive_id& id, const std::vector<input_info>& inputs, float epsilon) : primitive_base(id, inputs), epsilon(epsilon) {}

    float epsilon = 0.0F;

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, epsilon);
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }
        auto rhs_casted = downcast<const decoder_post_attn>(rhs);
        return epsilon == rhs_casted.epsilon;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<decoder_post_attn>::save(ob);
        ob << epsilon;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<decoder_post_attn>::load(ib);
        ib >> epsilon;
    }
};

}  // namespace cldnn
