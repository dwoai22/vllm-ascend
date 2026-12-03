#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Ergo attention for Ascend."""

import torch
from vllm.models.ergo.nvidia.attention import ErgoAttention as ErgoAttentionBase

from .ops import apply_qk_norm_rope


class ErgoAttention(ErgoAttentionBase):
    """Upstream's layer with `fused_qk_norm_rope` replaced by its torch form.

    The layer itself is already portable: the projections, the per-head Q/K
    RMSNorms, the RoPE that only the sliding-window layers get, and the platform
    `Attention` that carries their window. Only the fused CUDA op is NVIDIA-only.
    """

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.wqkv(x)
        qkv = apply_qk_norm_rope(
            qkv,
            self.wqkv.num_heads,
            self.wqkv.num_kv_heads,
            self.head_dim,
            self.q_norm,
            self.k_norm,
            self.rotary_emb,
            positions,
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        output, _ = self.wo(self.attn(q, k, v))
        return output
