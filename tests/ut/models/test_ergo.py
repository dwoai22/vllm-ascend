# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the Ascend Ergo model.

The Ascend port replaces Ergo's CUDA/Triton kernels (``fused_qk_norm_rope``,
``residual_norm``, ``pack_routes`` + ``fused_post_expert_finalize``) with torch
equivalents, so every test here compares one of them against an independent
reference, and checks that the module parameters line up with the checkpoint
key names.
"""

import types

import pytest
import torch
import vllm.models.ergo.nvidia.attention as upstream_attention
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.models.ergo.configs import ErgoConfig
from vllm.models.ergo.nvidia.moe import ErgoMLP
from vllm.models.ergo.nvidia.norm import ErgoResidual
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_ascend.models.ergo import ops
from vllm_ascend.models.ergo.model import ErgoForCausalLM
from vllm_ascend.models.ergo.moe import ErgoMoE

EPS = 1e-6
HIDDEN = 32
NUM_EXPERTS = 8
TOP_K = 2
MOE_INTERMEDIATE = 64  # a multiple of ops.MXFP8_BLOCK, as the real checkpoint is
SHARED_INTERMEDIATE = 24
ROUTED_SCALING = 2.8284271247461903


def _hf_config(**overrides) -> ErgoConfig:
    kwargs = dict(
        hidden_size=HIDDEN,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
        rms_norm_eps=EPS,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        num_dense_blocks=1,
        first_dense_intermediate_size=48,
        moe_intermediate_size=MOE_INTERMEDIATE,
        shared_intermediate_size=SHARED_INTERMEDIATE,
        moe_routed_scaling_factor=ROUTED_SCALING,
    )
    kwargs.update(overrides)
    return ErgoConfig(**kwargs)


class _StubModelConfig(types.SimpleNamespace):
    """Stands in for `ModelConfig`, which needs a model on disk. Only the fields
    the layers under test read are set; every other one reads as unset."""

    def __getattr__(self, name: str) -> None:
        return None


def _stub_model_config(hf_config: ErgoConfig) -> _StubModelConfig:
    return _StubModelConfig(hf_config=hf_config, dtype=torch.bfloat16, is_moe=True)


@pytest.fixture
def cpu_vllm_config():
    """A CPU vLLM config context with a single-rank TP group.

    These tests only exercise torch math, so they pin the device config to CPU
    instead of relying on the NPU platform. The default dtype is the model dtype,
    as vLLM's loader sets it when it builds a model.
    """
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    config.model_config = _stub_model_config(_hf_config())
    config.quant_config = None
    with set_current_vllm_config(config), torch.device("cpu"):
        if not torch.distributed.is_initialized():
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method="tcp://127.0.0.1:29599",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(1, 1)
        with set_default_torch_dtype(torch.bfloat16):
            yield config


def _rms(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


# --------------------------------------------------------------------- config


def test_layer_typing_matches_the_released_config():
    """Every 4th layer (1-indexed) is global/NoPE; layer 0 is the dense block."""
    config = _hf_config(num_hidden_layers=8, global_attention_every_n_layers=4)
    assert [config.is_local_layer(i) for i in range(8)] == [
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        False,
    ]
    assert [config.is_moe_layer(i) for i in range(4)] == [False, True, True, True]


# ------------------------------------------------------------ qk norm + rope


@pytest.mark.parametrize("with_rope", [True, False])
def test_apply_qk_norm_rope_matches_reference(cpu_vllm_config, with_rope):
    """Per-head Q/K RMSNorm then RoPE, as the upstream fused kernel's own
    reference does it; V is untouched."""
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_dim, num_tokens = 8, 2, 16, 5
    qkv = torch.randn(num_tokens, (num_heads + 2 * num_kv_heads) * head_dim, dtype=torch.bfloat16)
    positions = torch.arange(num_tokens)
    q_norm = RMSNorm(head_dim, eps=EPS, dtype=torch.float32)
    k_norm = RMSNorm(head_dim, eps=EPS, dtype=torch.float32)
    q_norm.weight.data.normal_(1.0, 0.1)
    k_norm.weight.data.normal_(1.0, 0.1)
    rope = (
        RotaryEmbedding(head_dim, head_dim, 4096, 10000.0, is_neox_style=False, dtype=torch.float32)
        if with_rope
        else None
    )

    got = ops.apply_qk_norm_rope(
        qkv.clone(),
        num_heads,
        num_kv_heads,
        head_dim,
        q_norm,
        k_norm,
        rope,
        positions if with_rope else None,
    )

    q, k, v = qkv.split([num_heads * head_dim, num_kv_heads * head_dim, num_kv_heads * head_dim], -1)
    q = q_norm.forward_native(q.view(num_tokens, num_heads, head_dim)).view(q.shape)
    k = k_norm.forward_native(k.view(num_tokens, num_kv_heads, head_dim)).view(k.shape)
    if rope is not None:
        q, k = rope.forward_native(positions, q, k)
    torch.testing.assert_close(got, torch.cat([q, k, v], -1), atol=0, rtol=0)
    # V must be carried through untouched.
    torch.testing.assert_close(got[:, -num_kv_heads * head_dim :], v, atol=0, rtol=0)


# ----------------------------------------------------------- residual_norm


@pytest.mark.parametrize("with_shared", [False, True])
def test_residual_norm_matches_reference(with_shared):
    """The sublayer boundary: optional shared-expert add, post-norm, gated
    residual mix, and the next projection's input norm."""
    torch.manual_seed(0)
    num_tokens, dtype = 5, torch.bfloat16
    branch = torch.randn(num_tokens, HIDDEN, dtype=dtype)
    residual = torch.randn(num_tokens, HIDDEN)
    post_weight = torch.randn(HIDDEN).abs()
    next_weight = torch.randn(HIDDEN).abs()
    scale = torch.randn(HIDDEN)
    branch_coef = torch.sigmoid(scale)
    residual_coef = torch.sqrt(1 - branch_coef * branch_coef)
    shared = torch.randn(num_tokens, HIDDEN, dtype=dtype) if with_shared else None
    shared_scale = torch.randn(HIDDEN).abs() if with_shared else None

    got_residual, got_next = ops.residual_norm(
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        EPS,
        dtype,
        shared=shared,
        shared_scale=shared_scale,
    )

    want_branch = branch.float()
    if with_shared:
        normed_shared = (_rms(shared) * shared_scale).to(dtype)
        want_branch = (want_branch + normed_shared.float()).to(dtype).float()
    want_branch = _rms(want_branch) * post_weight
    want_residual = branch_coef * want_branch + residual_coef * residual.float()
    want_next = (_rms(want_residual) * next_weight).to(dtype)
    torch.testing.assert_close(got_residual, want_residual, atol=0, rtol=0)
    torch.testing.assert_close(got_next, want_next, atol=0, rtol=0)


def test_ergo_residual_coefficients_are_a_unit_mix():
    """`sigmoid(s)` and `sqrt(1 - sigmoid(s)^2)` stay a unit-norm pair, including
    for large scales where the naive form cancels."""
    residual = ErgoResidual(4)
    residual.scale.data = torch.tensor([0.0, 1.0, 20.0, -20.0])
    residual.process_weights_after_loading()
    total = residual.branch_coefficient**2 + residual.residual_coefficient**2
    torch.testing.assert_close(total, torch.ones(4), atol=1e-6, rtol=0)


# ------------------------------------------------------------------- routing


def test_sigmoid_bias_topk_matches_reference():
    """The bias steers selection only; weights are renormalized unbiased scores
    times the routed scaling factor."""
    torch.manual_seed(0)
    logits = torch.randn(5, NUM_EXPERTS)
    bias = torch.randn(NUM_EXPERTS)

    weights, ids = ops.sigmoid_bias_topk(logits, bias, TOP_K, ROUTED_SCALING)

    scores = torch.sigmoid(logits.float())
    want_ids = torch.topk(scores + bias, TOP_K, dim=-1).indices
    want_weights = scores.gather(-1, want_ids)
    want_weights = want_weights / want_weights.sum(-1, keepdim=True) * ROUTED_SCALING
    torch.testing.assert_close(ids.long(), want_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, want_weights, atol=0, rtol=0)
    # The bias must not leak into the weights.
    assert not torch.allclose(weights, scores.gather(-1, want_ids) * ROUTED_SCALING)


# ------------------------------------------------------------ routed experts


def test_routed_experts_matches_per_route_reference():
    """Each route is RMS-normalized with its own expert's scale and rounded to
    the model dtype before the top-k weighted sum."""
    torch.manual_seed(0)
    num_tokens = 6
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16)
    up = torch.randn(NUM_EXPERTS, MOE_INTERMEDIATE, HIDDEN, dtype=torch.bfloat16) * 0.05
    down = torch.randn(NUM_EXPERTS, HIDDEN, MOE_INTERMEDIATE, dtype=torch.bfloat16) * 0.05
    expert_scale = torch.randn(NUM_EXPERTS, HIDDEN).abs() + 0.5
    weights, ids = ops.sigmoid_bias_topk(
        torch.randn(num_tokens, NUM_EXPERTS), torch.randn(NUM_EXPERTS), TOP_K, ROUTED_SCALING
    )

    got = ops.routed_experts(x, up, down, expert_scale, weights, ids, EPS)

    want = torch.zeros(num_tokens, HIDDEN)
    for token in range(num_tokens):
        for slot in range(TOP_K):
            expert = int(ids[token, slot])
            hidden = torch.square(torch.relu(x[token] @ up[expert].t()))
            route = (hidden @ down[expert].t()).float()
            route = _rms(route) * expert_scale[expert]
            want[token] += route.to(x.dtype).float() * float(weights[token, slot])
    torch.testing.assert_close(got, want.to(x.dtype), atol=2e-2, rtol=0)


def test_routed_experts_routes_each_token_to_its_own_experts():
    """A permuted routing table must permute the outputs the same way: catches a
    mismatch between the expert-sorted GEMM rows and the per-token scatter."""
    torch.manual_seed(0)
    x = torch.randn(4, HIDDEN, dtype=torch.bfloat16)
    up = torch.randn(NUM_EXPERTS, MOE_INTERMEDIATE, HIDDEN, dtype=torch.bfloat16) * 0.05
    down = torch.randn(NUM_EXPERTS, HIDDEN, MOE_INTERMEDIATE, dtype=torch.bfloat16) * 0.05
    expert_scale = torch.randn(NUM_EXPERTS, HIDDEN).abs() + 0.5
    weights = torch.rand(4, TOP_K)
    ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32)
    order = torch.tensor([3, 1, 0, 2])

    base = ops.routed_experts(x, up, down, expert_scale, weights, ids, EPS)
    permuted = ops.routed_experts(x[order], up, down, expert_scale, weights[order], ids[order], EPS)
    torch.testing.assert_close(permuted, base[order], atol=0, rtol=0)


# ------------------------------------------------------------- mxfp8 dequant


def test_dequant_mxfp8_applies_one_e8m0_exponent_per_block():
    torch.manual_seed(0)
    num_experts, out_dim, blocks = 2, 4, 3
    in_dim = blocks * ops.MXFP8_BLOCK
    weight = (torch.randn(num_experts, out_dim, in_dim) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 134, (num_experts, out_dim, blocks), dtype=torch.uint8)

    got = ops.dequant_mxfp8(weight, scale)

    want = torch.empty(num_experts, out_dim, in_dim)
    for expert in range(num_experts):
        for row in range(out_dim):
            for block in range(blocks):
                lo = block * ops.MXFP8_BLOCK
                hi = lo + ops.MXFP8_BLOCK
                factor = 2.0 ** (int(scale[expert, row, block]) - ops.E8M0_BIAS)
                want[expert, row, lo:hi] = weight[expert, row, lo:hi].float() * factor
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want.to(torch.bfloat16), atol=0, rtol=0)


# ------------------------------------------------------- module / checkpoint


# One MoE layer and one dense layer of the released checkpoints, with the
# `layers.<i>.` prefix stripped (see model.safetensors.index.json).
MOE_LAYER_KEYS = [
    "feed_forward.down_proj",
    "feed_forward.expert_output_norm.scale",
    "feed_forward.gate_kernel",
    "feed_forward.router_bias",
    "feed_forward.shared_down_proj",
    "feed_forward.shared_expert_output_norm.scale",
    "feed_forward.shared_up_proj",
    "feed_forward.up_proj",
]
MXFP8_ONLY_KEYS = ["feed_forward.down_proj_scale", "feed_forward.up_proj_scale"]
DENSE_LAYER_KEYS = ["feed_forward.down.weight", "feed_forward.up.weight"]


def _mapped_names(keys):
    mapper = ErgoForCausalLM.hf_to_vllm_mapper
    return {name for name, _ in mapper.apply((f"layers.0.{key}", torch.empty(0)) for key in keys)}


def test_moe_parameters_cover_the_checkpoint_keys(cpu_vllm_config):
    layer = ErgoMoE(cpu_vllm_config, _hf_config(), prefix="feed_forward")
    params = {f"model.layers.0.feed_forward.{n}" for n, _ in layer.named_parameters()}
    assert params == _mapped_names(MOE_LAYER_KEYS)


def test_dense_parameters_cover_the_checkpoint_keys(cpu_vllm_config):
    layer = ErgoMLP(_hf_config(), None, prefix="feed_forward")
    params = {f"model.layers.0.feed_forward.{n}" for n, _ in layer.named_parameters()}
    assert params == _mapped_names(DENSE_LAYER_KEYS)


def test_mxfp8_moe_adds_scale_parameters_and_dequantizes_them(cpu_vllm_config):
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    # `quantization_config` of the Ergo-mxfp8 checkpoint, verbatim.
    quant_config = ModelOptMxFp8Config.from_config(
        {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, ops.MXFP8_BLOCK],
        }
    )
    config = cpu_vllm_config
    config.quant_config = quant_config
    layer = ErgoMoE(config, _hf_config(), prefix="feed_forward")
    params = {f"model.layers.0.feed_forward.{n}" for n, _ in layer.named_parameters()}
    assert params == _mapped_names(MOE_LAYER_KEYS + MXFP8_ONLY_KEYS)
    assert layer.up_proj.dtype == torch.float8_e4m3fn

    for param in layer.parameters():
        param.data = torch.zeros_like(param.data)
    layer.up_proj_scale.data.fill_(ops.E8M0_BIAS)
    layer.down_proj_scale.data.fill_(ops.E8M0_BIAS)
    layer.process_weights_after_loading()

    # The fp8 payload and its scales are replaced by BF16 weights.
    assert layer.up_proj.dtype == torch.bfloat16
    assert layer.down_proj.dtype == torch.bfloat16
    assert not hasattr(layer, "up_proj_scale")
    assert not layer.mxfp8_experts


def test_moe_forward_shapes_and_shared_expert_is_pre_norm(cpu_vllm_config):
    """The MoE returns the routed sum and the *un-normalized* shared output; the
    block boundary applies the shared norm."""
    torch.manual_seed(0)
    layer = ErgoMoE(cpu_vllm_config, _hf_config(), prefix="feed_forward")
    for param in layer.parameters():
        param.data = (torch.randn(param.shape) * 0.05).to(param.dtype)
    layer.expert_output_norm.scale.data.abs_().add_(0.5)
    x = torch.randn(5, HIDDEN, dtype=torch.bfloat16)

    routed, shared = layer(x)

    assert routed.shape == shared.shape == (5, HIDDEN)
    assert torch.isfinite(routed.float()).all() and torch.isfinite(shared.float()).all()
    up, _ = layer.shared_up_proj(x)
    want_shared, _ = layer.shared_down_proj(ops.relu2(up))
    torch.testing.assert_close(shared, want_shared, atol=0, rtol=0)


def test_weight_transforms_follow_the_checkpoint_layout(cpu_vllm_config):
    """Router and shared-expert weights are stored `[in, out]`; BF16 stacked
    experts are stored `[E, in, out]` and pre-quantized ones `[E, out, in]`."""
    model = types.SimpleNamespace(mxfp8_experts=False, _transform_weights=ErgoForCausalLM._transform_weights)
    raw = [
        ("layers.1.feed_forward.gate_kernel", torch.empty(HIDDEN, NUM_EXPERTS)),
        ("layers.1.feed_forward.shared_up_proj", torch.empty(HIDDEN, SHARED_INTERMEDIATE)),
        ("layers.1.feed_forward.shared_down_proj", torch.empty(SHARED_INTERMEDIATE, HIDDEN)),
        ("layers.1.feed_forward.up_proj", torch.empty(NUM_EXPERTS, HIDDEN, MOE_INTERMEDIATE)),
        ("layers.1.attention.wo.weight", torch.empty(HIDDEN, HIDDEN)),
    ]
    shapes = {n: tuple(w.shape) for n, w in model._transform_weights(model, raw)}
    assert shapes["layers.1.feed_forward.gate_kernel"] == (NUM_EXPERTS, HIDDEN)
    assert shapes["layers.1.feed_forward.shared_up_proj"] == (SHARED_INTERMEDIATE, HIDDEN)
    assert shapes["layers.1.feed_forward.shared_down_proj"] == (HIDDEN, SHARED_INTERMEDIATE)
    assert shapes["layers.1.feed_forward.up_proj"] == (NUM_EXPERTS, MOE_INTERMEDIATE, HIDDEN)
    # Untouched weights keep their checkpoint shape.
    assert shapes["layers.1.attention.wo.weight"] == (HIDDEN, HIDDEN)

    model.mxfp8_experts = True
    shapes = {n: tuple(w.shape) for n, w in model._transform_weights(model, raw)}
    assert shapes["layers.1.feed_forward.up_proj"] == (NUM_EXPERTS, HIDDEN, MOE_INTERMEDIATE)


def test_dense_only_checkpoints_are_rejected(cpu_vllm_config):
    from vllm_ascend.models.ergo.model import ErgoDecoderLayer

    config = cpu_vllm_config
    config.model_config = _stub_model_config(_hf_config(num_experts=0))
    with pytest.raises(NotImplementedError, match="Dense Ergo"):
        ErgoDecoderLayer(config, 0, prefix="layers.0")


def test_mxfp4_checkpoints_are_rejected_with_a_pointer_to_the_other_repos(
    cpu_vllm_config,
):
    """`Amazon-FMR/Ergo` itself is MXFP4, which Ascend cannot run."""
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config

    cpu_vllm_config.quant_config = Mxfp4Config.from_config({})
    with pytest.raises(NotImplementedError, match="Ergo-mxfp8 or Ergo-bf16"):
        ErgoMoE(cpu_vllm_config, _hf_config(), prefix="feed_forward")


# ------------------------------------------------------------ whole model


class _SDPAAttention(nn.Module):
    """Stand-in for the platform attention layer, so the model can run a forward
    pass without an NPU backend: causal GQA with an optional sliding window."""

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        *,
        num_kv_heads,
        per_layer_sliding_window=None,
        **_,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = scale
        self.sliding_window = per_layer_sliding_window

    def forward(self, q, k, v):
        def heads(x, count):
            return x.view(1, -1, count, self.head_dim).transpose(1, 2)

        q, k, v = heads(q, self.num_heads), heads(k, self.num_kv_heads), heads(v, self.num_kv_heads)
        num_tokens = q.shape[-2]
        rows = torch.arange(num_tokens).unsqueeze(-1)
        cols = torch.arange(num_tokens)
        mask = cols <= rows
        if self.sliding_window is not None:
            mask &= cols > rows - self.sliding_window
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, scale=self.scale, enable_gqa=True
        )
        return out.transpose(1, 2).reshape(num_tokens, -1)


@pytest.fixture
def cpu_model(cpu_vllm_config, monkeypatch):
    monkeypatch.setattr(upstream_attention, "Attention", _SDPAAttention)
    return ErgoForCausalLM(vllm_config=cpu_vllm_config, prefix="")


def _dummy_checkpoint(config: ErgoConfig) -> dict[str, torch.Tensor]:
    """Weights named and shaped like a released BF16 Ergo checkpoint."""
    heads, kv_heads, head_dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    hidden, experts = config.hidden_size, config.num_experts

    def matrix(*shape):
        return torch.randn(shape, dtype=torch.bfloat16) * 0.05

    def norm(*shape):
        return torch.rand(shape, dtype=torch.float32) + 0.5

    weights = {
        "tok_embeddings.weight": matrix(config.vocab_size, hidden),
        "output.weight": matrix(config.vocab_size, hidden),
        "norm.weight": norm(hidden),
    }
    for layer_id in range(config.num_hidden_layers):
        weights |= {
            f"layers.{layer_id}.attention.wqkv.weight": matrix((heads + 2 * kv_heads) * head_dim, hidden),
            f"layers.{layer_id}.attention.wo.weight": matrix(hidden, heads * head_dim),
            f"layers.{layer_id}.attention.q_norm.weight": norm(head_dim),
            f"layers.{layer_id}.attention.k_norm.weight": norm(head_dim),
            f"layers.{layer_id}.attention_norm.weight": norm(hidden),
            f"layers.{layer_id}.post_attention_norm.weight": norm(hidden),
            f"layers.{layer_id}.post_attention_residual.scale": torch.randn(hidden),
            f"layers.{layer_id}.ffn_norm.weight": norm(hidden),
            f"layers.{layer_id}.post_ffn_norm.weight": norm(hidden),
            f"layers.{layer_id}.post_ffn_residual.scale": torch.randn(hidden),
        }
        prefix = f"layers.{layer_id}.feed_forward"
        if config.is_moe_layer(layer_id):
            weights |= {
                f"{prefix}.gate_kernel": matrix(hidden, experts),
                f"{prefix}.router_bias": torch.randn(experts),
                f"{prefix}.up_proj": matrix(experts, hidden, MOE_INTERMEDIATE),
                f"{prefix}.down_proj": matrix(experts, MOE_INTERMEDIATE, hidden),
                f"{prefix}.expert_output_norm.scale": norm(experts, hidden),
                f"{prefix}.shared_up_proj": matrix(hidden, SHARED_INTERMEDIATE),
                f"{prefix}.shared_down_proj": matrix(SHARED_INTERMEDIATE, hidden),
                f"{prefix}.shared_expert_output_norm.scale": norm(hidden),
            }
        else:
            dense = config.first_dense_intermediate_size
            weights |= {
                f"{prefix}.up.weight": matrix(dense, hidden),
                f"{prefix}.down.weight": matrix(hidden, dense),
            }
    return weights


def test_model_loads_every_checkpoint_weight_into_every_parameter(cpu_model):
    """The checkpoint key names and layouts cover the model exactly."""
    torch.manual_seed(0)
    checkpoint = _dummy_checkpoint(cpu_model.config)

    loaded = cpu_model.load_weights(list(checkpoint.items()))

    assert loaded == {name for name, _ in cpu_model.named_parameters()}


def test_model_forward_runs_in_fp32_residual_and_yields_finite_logits(cpu_model):
    torch.manual_seed(0)
    cpu_model.load_weights(list(_dummy_checkpoint(cpu_model.config).items()))
    finalize_model_weights(cpu_model)
    input_ids = torch.tensor([3, 17, 42, 8, 99])
    positions = torch.arange(input_ids.numel())

    hidden_states = cpu_model(input_ids, positions)
    logits = cpu_model.compute_logits(hidden_states)

    # The last sublayer boundary rounds the residual to the model dtype for the
    # head, so the hidden states come out in the model dtype.
    assert hidden_states.shape == (5, HIDDEN)
    assert hidden_states.dtype == torch.bfloat16
    assert logits.shape == (5, cpu_model.config.vocab_size)
    assert torch.isfinite(logits.float()).all()
    # Different tokens give different logits, i.e. the layers do carry signal.
    assert logits[0].float().std() > 0
    assert not torch.allclose(logits[0].float(), logits[-1].float())


def test_model_attention_layers_alternate_local_rope_and_global_nope(cpu_model):
    """Every 4th layer (1-indexed) is global: no RoPE, no sliding window."""
    config = cpu_model.config
    for layer_id, layer in enumerate(cpu_model.model.layers):
        is_local = config.is_local_layer(layer_id)
        assert (layer.attention.rotary_emb is not None) is is_local
        window = layer.attention.attn.sliding_window
        assert window == (config.local_attention_window if is_local else None)
