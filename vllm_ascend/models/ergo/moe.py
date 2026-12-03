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
"""Ergo feed-forward layers for Ascend.

The leading layer is a dense non-gated ReLU² MLP. The MoE layers route with
biased-sigmoid top-k, run non-gated ReLU² experts, RMS-normalize every route
with its own expert scale before the weighted sum, and add a tensor-parallel
shared expert whose own output norm is applied at the block boundary.

Ergo's per-route norm sits between the expert GEMM and the top-k sum, which the
Ascend MoE communication path has no hook for, so the routed experts run here
instead of through ``AscendFusedMoE``, and MXFP8 experts are dequantized to BF16
at load time. Both have a memory cost: the experts are replicated on every rank
and take BF16 space, so only small configurations fit. Serving the released 1.1T
checkpoint needs expert parallelism and the MXFP8 grouped GEMM, i.e. this layer
rebuilt on ``AscendFusedMoE`` with the per-route norm applied to the output of a
``relu2_no_mul`` MoE scheme's ``apply_gmm2``.
"""

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.models.ergo.configs import ErgoConfig
from vllm.models.ergo.nvidia.norm import ErgoNormScale

from . import ops


class ErgoMLP(nn.Module):
    """Dense ReLU² FFN of the leading dense layer."""

    def __init__(self, config: ErgoConfig, prefix: str) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=f"{prefix}.down",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(x)
        output, _ = self.down(ops.relu2(up))
        return output


class ErgoMoE(nn.Module):
    """Biased-sigmoid routed ReLU² experts with a per-route output RMSNorm, plus
    a tensor-parallel shared expert."""

    def __init__(self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str) -> None:
        super().__init__()
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        self.eps = config.rms_norm_eps
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        # Pre-quantized Ergo checkpoints quantize only the routed experts, and
        # store them [E, out, in]; a BF16 checkpoint stores them [E, in, out].
        quant_config = vllm_config.quant_config
        self.mxfp8_experts = isinstance(quant_config, ModelOptMxFp8Config)
        if quant_config is not None and not self.mxfp8_experts:
            raise NotImplementedError(
                f"Ergo on Ascend supports BF16 and MXFP8 checkpoints, not "
                f"{quant_config.get_name()}; use Ergo-mxfp8 or Ergo-bf16."
            )

        # The router bias steers expert selection only, so it is not a bias of
        # the gate projection.
        self.gate = ReplicatedLinear(
            hidden_size,
            num_experts,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(torch.empty(num_experts, dtype=torch.float32), requires_grad=False)

        expert_dtype = torch.float8_e4m3fn if self.mxfp8_experts else torch.bfloat16
        self.up_proj = nn.Parameter(
            torch.empty(num_experts, config.moe_intermediate_size, hidden_size, dtype=expert_dtype),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, hidden_size, config.moe_intermediate_size, dtype=expert_dtype),
            requires_grad=False,
        )
        if self.mxfp8_experts:
            self.up_proj_scale = nn.Parameter(
                torch.empty(
                    num_experts,
                    config.moe_intermediate_size,
                    hidden_size // ops.MXFP8_BLOCK,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            self.down_proj_scale = nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    config.moe_intermediate_size // ops.MXFP8_BLOCK,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
        self.expert_output_norm = ErgoNormScale(num_experts, hidden_size)

        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

    def process_weights_after_loading(self) -> None:
        if not self.mxfp8_experts:
            return
        self.up_proj = nn.Parameter(
            ops.dequant_mxfp8(self.up_proj.data, self.up_proj_scale.data),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            ops.dequant_mxfp8(self.down_proj.data, self.down_proj_scale.data),
            requires_grad=False,
        )
        del self.up_proj_scale
        del self.down_proj_scale
        self.mxfp8_experts = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the routed output and the shared expert's output *before* its
        norm, which the block boundary applies."""
        up, _ = self.shared_up_proj(x)
        shared, _ = self.shared_down_proj(ops.relu2(up))
        router_logits, _ = self.gate(x)
        topk_weights, topk_ids = ops.sigmoid_bias_topk(
            router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
        )
        routed = ops.routed_experts(
            x,
            self.up_proj,
            self.down_proj,
            self.expert_output_norm.scale,
            topk_weights,
            topk_ids,
            self.eps,
        )
        return routed, shared
