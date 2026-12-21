# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch.nn import functional as F
from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, MoERunner, RoutedScaleMode
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.ergo.configs import ErgoConfig
from vllm.models.ergo.nvidia import model as ergo_model
from vllm.models.ergo.nvidia.attention import ErgoAttention
from vllm.models.ergo.nvidia.moe import ErgoMLP, ErgoMoE, ErgoSharedExpert, non_expert_linear_quant_config
from vllm.models.ergo.nvidia.norm import ErgoNormScale, ErgoResidual
from vllm.models.ergo.nvidia.specialized_decode import specialized_decode_config
from vllm.platforms import current_platform
from vllm.utils.torch_utils import aux_stream

from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


class AscendErgoAttention(ErgoAttention):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Our forward passes K/V to the attention layer for cache insertion.
        self.fuse_kv_insert = False
        self.attn.kv_cache_update_bypass = False

    def forward(self, positions: torch.Tensor, x: torch.Tensor, sequence_parallel: bool = False) -> torch.Tensor:
        if sequence_parallel:
            raise NotImplementedError("Ascend Ergo does not support sequence-parallel attention.")
        qkv, _ = self.wqkv(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.reshape(-1, self.wqkv.num_heads, self.head_dim).float())
        k = self.k_norm(k.reshape(-1, self.wqkv.num_kv_heads, self.head_dim).float())
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        q = q.flatten(1).to(qkv.dtype)
        k = k.flatten(1).to(qkv.dtype)
        output, _ = self.wo(self.attn(q, k, v.contiguous()))
        return output


class AscendErgoMoEConfig(FusedMoEConfig):
    def __post_init__(self):
        try:
            super().__post_init__()
        except NotImplementedError as exc:
            # The final upstream platform guard excludes Ascend's ReLU-squared
            # experts. Remove this workaround when upstream supports them.
            if (
                current_platform.device_type != "npu"
                or self.activation != MoEActivation.RELU2_NO_MUL
                or str(exc) != "is_act_and_mul=False is supported only for CUDA, XPU, ROCm and CPU for now"
            ):
                raise


class AscendErgoMoE(ErgoMoE):
    def __init__(self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str) -> None:
        # Mirror upstream construction to pass the Ascend-specific MoE config.
        torch.nn.Module.__init__(self)
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        self.eps = config.rms_norm_eps
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        enable_eplb = parallel_config.enable_eplb
        if parallel_config.enable_elastic_ep:
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.n_logical_experts = num_experts
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        is_prequant_experts = isinstance(vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config))

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = torch.nn.Parameter(torch.empty(num_experts, dtype=torch.float32), requires_grad=False)
        self.experts: MoERunner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.ROUTER,
            activation="relu2_no_mul",
            is_sequence_parallel=self.is_sequence_parallel,
            ckpt_names=("up_proj", "down_proj", None),
            router_logits_dtype=torch.float32,
            enable_eplb=enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            qat_activation_key=kMxfp8Dynamic if is_prequant_experts else None,
            is_fused_checkpoint_transposed=not is_prequant_experts,
            moe_config_cls=AscendErgoMoEConfig,
        )
        routed_experts = self.experts.routed_experts
        moe_parallel = routed_experts.moe_config.moe_parallel_config
        self.tp_experts = moe_parallel.tp_size > 1
        if self.tp_experts:
            if moe_parallel.dp_size > 1 or self.is_sequence_parallel:
                raise NotImplementedError(
                    "Ergo's TP-sharded experts need DP=1 without sequence parallelism; "
                    "enable expert parallelism instead."
                )
            routed_experts.moe_config.skip_final_all_reduce = True
        self.partial_outputs = (
            moe_parallel.use_ep and not moe_parallel.use_all2all_kernels and not self.is_sequence_parallel
        )
        if self.partial_outputs:
            routed_experts.moe_config.skip_final_all_reduce = True
        self._tp_shared: torch.Tensor | None = None
        self.n_local_physical_experts = routed_experts.local_num_experts
        physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(
            num_experts, self.n_redundant_experts
        )
        expert_map = routed_experts.expert_map
        local_physical = (
            range(self.n_physical_experts)
            if expert_map is None
            else expert_map.argsort()[-self.n_local_physical_experts :].tolist()
        )
        local_logical = [physical_to_logical[p] for p in local_physical]
        expert_output_norm_scale = torch.nn.Parameter(
            torch.empty(self.n_local_physical_experts, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(
            expert_output_norm_scale,
            {"weight_loader": lambda param, weight: default_weight_loader(param, weight[local_logical])},
        )
        routed_experts.register_parameter("expert_output_norm_scale", expert_output_norm_scale)
        self.shared_expert = ErgoSharedExpert(
            config,
            non_expert_linear_quant_config(vllm_config.quant_config),
            prefix=f"{prefix}.shared_expert",
            reduce_results=False,
        )
        self._aux_stream = None if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM else aux_stream()
        self._events = (torch.cuda.Event(), torch.cuda.Event())
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

    def process_weights_after_loading(self) -> None:
        routed_experts = self.experts.routed_experts
        method = routed_experts.quant_method
        if not isinstance(method, AscendFusedMoEMethod) or not isinstance(
            method.quant_method, AscendW8A8MXFP8DynamicFusedMoEMethod
        ):
            raise RuntimeError("Ergo requires the Ascend MXFP8 MoE backend for per-expert output normalization.")
        routed_experts.post_gemm2_hook = self._finalize_routes


def _residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
    *,
    reduce_results: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if reduce_results:
        if shared is None:
            branch = tensor_model_parallel_all_reduce(branch)
        else:
            branch, shared = tensor_model_parallel_all_reduce(torch.cat((branch, shared))).chunk(2)
    hidden_shape = (branch.size(-1),)
    if shared is not None:
        shared = F.rms_norm(shared.float(), hidden_shape, shared_scale, eps).to(branch.dtype)
        branch = branch + shared
    branch_norm = F.rms_norm(branch.float(), hidden_shape, post_weight, eps)
    residual = branch_coef * branch_norm + residual_coef * residual
    next_input = F.rms_norm(residual, hidden_shape, next_weight, eps).to(branch.dtype)
    return residual, next_input


class AscendErgoDecoderLayer(torch.nn.Module):
    def __init__(self, vllm_config: VllmConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self.attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.attention = AscendErgoAttention(
            config,
            layer_id,
            vllm_config.cache_config,
            linear_quant_config,
            prefix=f"{prefix}.attention",
        )
        self.post_attention_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        if config.is_moe_layer(layer_id):
            self.feed_forward = AscendErgoMoE(vllm_config, config, prefix=f"{prefix}.feed_forward")
        else:
            self.feed_forward = ErgoMLP(config, linear_quant_config, prefix=f"{prefix}.feed_forward")
        self.post_ffn_norm = RMSNorm(hidden_size, eps, dtype=torch.float32)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: RMSNorm,
        sequence_parallel: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention_output = self.attention(positions, attention_input, sequence_parallel)
        residual, ffn_input = _residual_norm(
            attention_output,
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.variance_epsilon,
            reduce_results=True,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(ffn_input)
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
            partial_outputs = self.feed_forward.partial_outputs
        else:
            ffn_output = self.feed_forward(ffn_input, sequence_parallel)
            partial_outputs = True
        return _residual_norm(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.variance_epsilon,
            shared=shared,
            shared_scale=shared_scale,
            reduce_results=partial_outputs,
        )


class AscendErgoModel(ergo_model.ErgoModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        torch.nn.Module.__init__(self)
        if vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe":
            raise NotImplementedError("Ascend Ergo requires staged MoE execution.")
        config: ErgoConfig = vllm_config.model_config.hf_config
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet")
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.sequence_parallel = False
        self.sp_min_tokens = 1
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = torch.nn.ModuleList(
            AscendErgoDecoderLayer(vllm_config, layer_id, prefix=f"{prefix}.layers.{layer_id}")
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=torch.float32)


class AscendErgoForCausalLM(ergo_model.ErgoForCausalLM):
    # Each expert's projected rows are normalized before the router-weighted combine.
    requires_per_route_post_gemm2 = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if not isinstance(vllm_config.quant_config, AscendModelOptMxFp8Config):
            raise NotImplementedError("Ascend Ergo requires the Ergo-mxfp8 checkpoint.")
        parallel = vllm_config.parallel_config
        if parallel.world_size_across_dp > 1 and not parallel.enable_expert_parallel:
            raise ValueError("Use --enable-expert-parallel for multi-rank Ascend Ergo.")
        if parallel.enable_eplb:
            raise NotImplementedError("Ascend Ergo currently requires fixed expert placement.")
        vllm_config.model_config.dynamic_mx_quant_scale_alg = DynamicMXQuantScaleAlg.CEIL  # type: ignore[attr-defined]
        torch.nn.Module.__init__(self)
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model = AscendErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, prefix=f"{prefix}lm_head")
        self.logits_processor = LogitsProcessor(config.vocab_size)

        moe_ffns = [m for m in self.modules() if isinstance(m, AscendErgoMoE)]
        self.moe_layers = [m.experts for m in moe_ffns]
        example = moe_ffns[0]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_logical_experts
        self.num_shared_experts = 0
        self.num_redundant_experts = example.n_redundant_experts
        self.specialized_decode_config = specialized_decode_config(vllm_config)
        self.specialized_decode = None

    def get_model_state_cls(self):
        from vllm_ascend.worker.v2.model_states.default import AscendModelState

        return AscendModelState
