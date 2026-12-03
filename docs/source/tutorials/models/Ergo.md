# Ergo

## 1 Introduction

Amazon Ergo is an open-weights Mixture-of-Experts model for software engineering and
agentic workflows: 1.1 trillion total parameters, 55 billion active per token, and a
1M-token context window. Its text decoder interleaves sliding-window attention (window
512, interleaved RoPE) with full-causal layers without position encoding (NoPE); every
fourth layer is global. Routing is biased-sigmoid top-8 over 256 non-gated ReLU² experts,
and each selected route is RMS-normalized with its own expert scale before the weighted
sum. A tensor-parallel shared expert runs on every token.

!!! warning

    This adaptation is **unverified on Ascend hardware**. The code is complete and covered
    by CPU unit tests, but no startup, accuracy or performance result has been produced on
    an NPU, and the routed experts are not expert-parallel (see
    [Section 9](#9-known-limitations)), so the released 1.1T checkpoints do not fit today.
    Treat it as a correctness reference and a starting point for hardware bring-up, not as
    a deployable configuration.

Ergo is implemented in upstream vLLM (architecture `ErgoForCausalLM`). The upstream
implementation builds its sublayer boundaries, its fused Q/K-norm-plus-RoPE and its
per-route expert norm from CUDA and Triton kernels; vLLM Ascend registers an Ascend
implementation of the same architecture that uses the NPU attention and linear layers with
torch equivalents of those kernels.

## 2 Supported Features

Please refer to the [Supported Features List](../../user_guide/support_matrix/supported_models.md)
for the model support matrix.

Please refer to the [Feature Guide](../../user_guide/feature_guide/index.md) for feature
configuration information.

## 3 Prerequisites

### 3.1 Model Weight

| Weight Version | Weight Size | Supported | Download Links |
|----------------|-------------|-----------|----------------|
| MXFP8 | 1.06 TiB | yes, dequantized to BF16 on load | [Hugging Face](https://huggingface.co/Amazon-FMR/Ergo-mxfp8) |
| BF16 | 2.02 TiB | yes | [Hugging Face](https://huggingface.co/Amazon-FMR/Ergo-bf16) |
| MXFP4 | 583 GiB | no | [Hugging Face](https://huggingface.co/Amazon-FMR/Ergo) |

`Amazon-FMR/Ergo` — the repository without a precision suffix — holds the MXFP4
checkpoint, which Ascend cannot run; the server rejects it with a pointer to the other two.
Only the routed experts are quantized in the MXFP8 and MXFP4 checkpoints: attention, the
dense FFN and the shared experts are BF16 in all three.

Download the weights to a directory that is accessible from the deployment environment.
For multi-node deployments, use a shared directory; for example, `/root/.cache/`.

### 3.2 Hardware

The weights alone are 2.02 TiB once loaded, because MXFP8 routed experts are dequantized
to BF16 (see [Section 9](#9-known-limitations)), and the routed experts are replicated on
every rank. A single-node configuration therefore cannot hold the released checkpoints;
only reduced configurations (fewer layers or fewer experts) run today.

## 4 Installation

### 4.1 Docker Image Installation

{% include "getting_started/installation/ascend_docker_runtime.inc.md" %}

=== "Atlas A2 inference products"

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}

    docker run --rm \
        -e ASCEND_VISIBLE_DEVICES=0 \
        --name vllm-ascend \
        --shm-size=1g \
        --net host \
        -v /root/.cache:/root/.cache \
        -it -d $IMAGE bash
    ```

=== "Atlas A3 inference products"

    ```bash
    export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}

    docker run --rm \
        -e ASCEND_VISIBLE_DEVICES=0 \
        --name vllm-ascend \
        --shm-size=1g \
        --net host \
        -v /root/.cache:/root/.cache \
        -it -d $IMAGE bash
    ```

Verify that the container is running and that the installed package version matches the
image tag:

```bash
docker ps --filter name=vllm-ascend
pip show vllm vllm-ascend
```

### 4.2 Source Code Installation

If you prefer to build from source instead of using the Docker image, install vLLM-Ascend
following the [Installation Guide](../../getting_started/installation.md#installation-existing-cann-install).

## 5 Online Service Deployment

Start the server from `/workspace`:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1

vllm serve /root/.cache/Ergo-mxfp8 \
  --served-model-name ergo \
  --tensor-parallel-size 8 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --host 0.0.0.0 \
  --port 8000
```

!!! note

    - `--dtype bfloat16` is required: the residual stream is kept in FP32 internally and
      rounded to the model dtype at projection inputs, and the MXFP8 experts dequantize to
      BF16.
    - `--max-model-len` defaults to the configured 1,048,576 tokens. Set it explicitly to a
      value that fits the KV cache budget; raise it only after confirming free NPU memory.
    - Sliding-window layers (window 512) and global layers share one KV cache budget, so
      the practical maximum context is set by the global layers.
    - Do not pass `--enable-expert-parallel`: the routed experts of this implementation are
      not expert-parallel, and the flag has no effect on them.

When the service starts successfully, the log contains `Application startup complete`. If
startup fails, see the [Public FAQs](../../faqs.md).

Use `--enforce-eager` to isolate graph-mode problems, and `TORCHDYNAMO_DISABLE=1` to
isolate compilation problems:

```bash
vllm serve /root/.cache/Ergo-mxfp8 --served-model-name ergo --tensor-parallel-size 8 --enforce-eager --port 8000
```

## 6 Functional Verification

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ergo",
        "messages": [{"role": "user", "content": "Write a Python function that reverses a linked list."}],
        "max_tokens": 128,
        "temperature": 0
    }'
```

Expected result: HTTP 200 and a JSON response whose `choices` field contains the
completion. Check `/v1/models` first if the request fails.

## 7 Accuracy Evaluation

Accuracy has not been measured on Ascend hardware. The evaluation configuration lives in
`tests/e2e/models/configs/Ergo-mxfp8.yaml`; its metric values are placeholders and must be
replaced with the results of the first NPU run before the file is added to
`tests/e2e/models/configs/accuracy.txt`.

Run the evaluation with:

```bash
pytest -sv tests/e2e/models/test_lm_eval_correctness.py --config tests/e2e/models/configs/Ergo-mxfp8.yaml
```

## 8 Performance

Performance has not been measured on Ascend hardware. Measure throughput and latency with
`vllm bench serve` against the deployed endpoint, and report the model, workload and
hardware together with the numbers.

## 9 Known Limitations {: #9-known-limitations }

| Limitation | Effect | Path forward |
| --- | --- | --- |
| Routed experts are not expert-parallel | The full expert stack is replicated on every rank, so the released checkpoints do not fit | Rebuild the routed experts on `AscendFusedMoE`, which needs a `relu2_no_mul` branch in `vllm_ascend/ops/fused_moe/moe_mlp.py` and a MoE scheme whose `apply_gmm2` applies the per-route norm |
| MXFP8 experts are dequantized to BF16 on load | Weight memory doubles relative to the checkpoint | Run the experts on `torch_npu.npu_grouped_matmul` with `scale_dtype=torch_npu.float8_e8m0fnu`, as `AscendW8A8MXFP8DynamicFusedMoEMethod` does |
| MXFP4 checkpoints are rejected | `Amazon-FMR/Ergo` cannot be served | Use `Ergo-mxfp8` or `Ergo-bf16` |
| No ACLGraph, EPLB, MTP or flashcomm1 validation | Unknown behavior under those features | Bring up on hardware and record the results |

## 10 FAQ

For common environment, installation, and general parameter issues, see the
[Public FAQs](../../faqs.md).

### The server rejects the checkpoint with "Ergo on Ascend supports BF16 and MXFP8 checkpoints"

**Cause:** The checkpoint is the MXFP4 one from `Amazon-FMR/Ergo`.

**Solution:** Serve `Amazon-FMR/Ergo-mxfp8` or `Amazon-FMR/Ergo-bf16`.

### The server runs out of memory while loading weights

**Cause:** The routed experts are replicated on every rank and held in BF16, so the per-rank
weight footprint is the whole 2.02 TiB expert stack.

**Solution:** There is no configuration flag that avoids this; see
[Section 9](#9-known-limitations).
