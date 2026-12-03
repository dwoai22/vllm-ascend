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
"""Ascend equivalents of Ergo's NVIDIA-only fused kernels.

Plain ``torch``, so the same code runs on CPU (unit tests) and NPU. Each
function names the upstream kernel it stands in for:

* ``apply_qk_norm_rope``   <- ``vllm._custom_ops.fused_qk_norm_rope`` (CUDA)
* ``residual_norm``        <- ``ergo.nvidia.ops.norm.residual_norm`` (Triton)
* ``routed_experts``       <- the MoE runner's ``post_gemm2_hook`` finalize,
  i.e. ``ergo.nvidia.ops.moe.pack_routes`` + ``fused_post_expert_finalize``
  (Triton), fused with the expert GEMMs.
"""

import torch
from vllm.model_executor.layers.layernorm import RMSNorm

# E8M0 scale bias: the stored uint8 is (exponent + 127).
E8M0_BIAS = 127
# MXFP8 micro-block length along the contracted (input) dimension.
MXFP8_BLOCK = 32


def _rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Row-wise RMS normalization in fp32, without a learnable weight."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def relu2(x: torch.Tensor) -> torch.Tensor:
    """Non-gated ReLU-squared activation (``relu2_no_mul``)."""
    return torch.square(torch.relu(x))


def apply_qk_norm_rope(
    qkv: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    rotary_emb: torch.nn.Module | None,
    positions: torch.Tensor | None,
) -> torch.Tensor:
    """Per-head Q/K RMSNorm, then RoPE on Q/K (skipped on NoPE layers).

    Mirrors the reference of the upstream fused kernel
    (``tests/kernels/core/test_fused_qk_norm_rope.py``): ``RMSNorm.forward_native``
    per head, then ``rotary_emb``. ``V`` is left untouched.
    """
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q_norm.forward_native(q.view(*q.shape[:-1], num_heads, head_dim)).view(q.shape)
    k = k_norm.forward_native(k.view(*k.shape[:-1], num_kv_heads, head_dim)).view(k.shape)
    if rotary_emb is not None:
        assert positions is not None
        q, k = rotary_emb(positions, q, k)
    return torch.cat([q, k, v], dim=-1)


def residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    model_dtype: torch.dtype,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Ergo sublayer boundary, per row and in fp32.

    ``branch = rms_norm(dt(branch + dt(shared / rms(shared) * shared_scale)))``
    (the shared term only when given), ``residual = branch_coef * branch *
    post_weight + residual_coef * residual``, and the next projection input
    ``dt(rms_norm(residual) * next_weight)``, where ``dt`` rounds to
    ``model_dtype``.

    Returns the new fp32 residual and the next projection input in
    ``model_dtype``.
    """
    branch = branch.float()
    if shared is not None:
        assert shared_scale is not None
        shared = (_rms_norm(shared, eps) * shared_scale.float()).to(model_dtype)
        branch = (branch + shared.float()).to(model_dtype).float()
    branch = _rms_norm(branch, eps) * post_weight.float()
    residual = branch_coef.float() * branch + residual_coef.float() * residual.float()
    next_input = (_rms_norm(residual, eps) * next_weight.float()).to(model_dtype)
    return residual, next_input


def sigmoid_bias_topk(
    router_logits: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Biased-sigmoid top-k routing, as ``vllm_topk_sigmoid`` with
    ``renormalize=True``: ``router_bias`` steers the selection only, and the
    returned weights are the renormalized unbiased scores times
    ``routed_scaling_factor``.
    """
    scores = torch.sigmoid(router_logits.float())
    topk_ids = torch.topk(scores + router_bias.float(), top_k, dim=-1).indices
    topk_weights = scores.gather(-1, topk_ids)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights * routed_scaling_factor, topk_ids.to(torch.int32)


def _grouped_mm(x: torch.Tensor, weight: torch.Tensor, group_sizes: torch.Tensor) -> torch.Tensor:
    """``out[g] = x[g] @ weight[g].T`` over contiguous expert groups of ``x``.

    ``weight`` is ``[E, out, in]``; ``group_sizes`` is the per-expert row count.
    """
    if x.device.type == "npu":  # pragma: no cover - needs NPU
        import torch_npu

        return torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight.transpose(1, 2)],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=group_sizes,
        )[0]
    out = x.new_empty((x.shape[0], weight.shape[1]))
    start = 0
    for expert, size in enumerate(group_sizes.tolist()):
        end = start + size
        if size:
            out[start:end] = torch.nn.functional.linear(x[start:end], weight[expert])
        start = end
    return out


def routed_experts(
    x: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    expert_output_norm_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Ergo's routed-expert branch: non-gated ReLU² experts, then each route
    RMS-normalized with its own expert's scale and rounded to ``x``'s dtype
    before the top-k weighted sum.

    ``up_proj`` is ``[E, moe_intermediate, hidden]`` and ``down_proj`` is
    ``[E, hidden, moe_intermediate]``.
    """
    num_tokens, top_k = topk_ids.shape
    num_experts = up_proj.shape[0]
    # Sort the routes by expert so each expert's rows are contiguous.
    flat_ids = topk_ids.reshape(-1)
    order = torch.argsort(flat_ids.int(), stable=True)
    route_token = torch.arange(num_tokens, device=x.device).repeat_interleave(top_k)
    sorted_token = route_token[order]
    counts = torch.bincount(flat_ids.long(), minlength=num_experts)

    rows = _grouped_mm(x[sorted_token], up_proj, counts)
    rows = _grouped_mm(relu2(rows), down_proj, counts)

    # Per-route output RMSNorm with the route's own expert scale, rounded to the
    # model dtype, then weighted and accumulated per token.
    rows = _rms_norm(rows, eps) * expert_output_norm_scale[flat_ids[order].long()].float()
    rows = rows.to(x.dtype).float() * topk_weights.reshape(-1)[order].unsqueeze(-1).float()
    out = torch.zeros(num_tokens, x.shape[-1], dtype=torch.float32, device=x.device)
    return out.index_add_(0, sorted_token, rows).to(x.dtype)


def dequant_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize a stacked ``[E, out, in]`` MXFP8 expert weight to BF16.

    ``scale`` is ``[E, out, in // MXFP8_BLOCK]`` E8M0 (biased exponent). This is
    the documented Ascend fallback for an fp8 checkpoint: the routed experts are
    dequantized once at load time rather than run on the MXFP8 grouped matmul,
    which costs BF16 weight memory (see the module docstring of ``moe``).
    """
    num_experts, out_dim, in_dim = weight.shape
    assert in_dim % MXFP8_BLOCK == 0, f"{in_dim} is not a multiple of {MXFP8_BLOCK}"
    blocks = weight.to(torch.float32).view(num_experts, out_dim, -1, MXFP8_BLOCK)
    factor = torch.exp2(scale.to(torch.float32) - E8M0_BIAS).unsqueeze(-1)
    return (blocks * factor).view(num_experts, out_dim, in_dim).to(torch.bfloat16)
