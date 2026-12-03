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
"""Ergo attention for Ascend: GQA with per-head Q/K RMSNorm; sliding-window
layers use interleaved RoPE, global layers use no position encoding (NoPE)."""

import torch
from torch import nn
from vllm.config import CacheConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.ergo.configs import ErgoConfig

from .ops import apply_qk_norm_rope


class ErgoAttention(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        is_local = config.is_local_layer(layer_id)
        # Ergo checkpoints quantize only the routed experts, so the non-expert
        # linears stay BF16 even though `config.json` lists no `ignored_layers`.
        # `quant_config` is still handed to `Attention` for KV cache quantization.
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            prefix=f"{prefix}.wo",
        )
        self.num_heads = self.wqkv.num_heads
        self.num_kv_heads = self.wqkv.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                max_position=config.max_position_embeddings,
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                dtype=torch.float32,
            )
            if is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            # vLLM's window counts the current token.
            per_layer_sliding_window=config.local_attention_window if is_local else None,
            prefix=f"{prefix}.attn",
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.wqkv(x)
        qkv = apply_qk_norm_rope(
            qkv,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.q_norm,
            self.k_norm,
            self.rotary_emb,
            positions,
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        output, _ = self.wo(self.attn(q, k, v))
        return output
