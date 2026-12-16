# Profiling Output Interpretation Guide

[Service Profiling Guide](service_profiling_guide.md) tells you how to **collect** profiling data. [Optimization and Tuning](optimization_and_tuning.md) tells you which **knobs** to turn. This guide covers the step in between: you have an `ASCEND_PROFILER_OUTPUT` directory in front of you, and you need to decide what is actually slow and what to do about it.

It is written for someone who has never read an Ascend profile before. Sections 1 to 4 are reference. Sections 5 to 7 are the part that matters — the bottleneck classes, worked examples from merged vLLM-Ascend kernel work, and the mistakes that cost us the most time.

!!! note "On numbers in this guide"
    Every measurement is labelled with where it came from: **[documented]** for values from Ascend's own documentation, **[code]** for values committed in this repository, **[dev]** for measurements recorded during development that are not reproduced in CI. Treat **[dev]** numbers as illustrations of a shape, not as targets. Where something was never measured, this guide says so instead of estimating.

## 1. Reading order

Work outside in. Most time lost on profiling is spent zoomed in on a kernel that was never on the critical path.

1. **`step_trace_time.csv`** — is the step time where you expect it? If not, stop here and fix the deployment, not the kernels.
2. **`op_statistic.csv`** — which operator *types* dominate aggregate time. This is your shortlist, nothing more.
3. **`kernel_details.csv`** — per-kernel durations, start times, task types, and (at the right collection level) shapes and utilization ratios. Most findings come from here.
4. **`trace_view.json`** — only when you need adjacency, attribution, or cross-stream overlap. Open it in [MindStudio Insight](https://www.hiascend.com/document/detail/zh/mindstudio/81RC1/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0002.html); do not try to read it as text.

In a PD-disaggregated deployment, remember that Prefiller and Decoder are separate instances with separate profiles. A decode-side bottleneck will not appear in the prefill profile at all.

## 2. Which file answers which question

The aggregate CSVs are cheap and will mislead you about fusion. Fusability is fundamentally an **adjacency and attribution** question — "do these kernels always run back to back, and what launched them" — and aggregation destroys exactly that information.

| Signal you need | `op_statistic.csv` | `kernel_details.csv` | `trace_view.json` |
|---|:---:|:---:|:---:|
| Per-op aggregate time | yes | yes | yes |
| Kernel order / adjacency | no (aggregated away) | yes (has start time) | yes |
| Device gaps and bubbles | no | yes | yes |
| Host→device attribution (which `aten::` op launched this kernel) | no | no | yes (flow events) |
| Cross-stream overlap, HCCL versus compute | no | partial | yes |
| Host launch gap (dispatch-bound detection) | no | no | yes |

Practical consequence: run a cheap pass over `kernel_details.csv` first. It gets you most fusion candidates. Reach for `trace_view.json` when you need to say "and it lives in `Qwen2MLP.forward`", which is what makes a finding actionable rather than interesting.

!!! warning "`kernel_details.csv` column coverage is version-dependent"
    The shape, data-type and utilization columns described in section 4 are documented for `op_summary`, the profiler's operator-details table. Whether your `kernel_details.csv` carries all of them depends on your CANN and `torch_npu` version and on the collection level. **Print the header of your own file before relying on any column name in this guide.**

```bash
head -1 ASCEND_PROFILER_OUTPUT/kernel_details.csv | tr ',' '\n' | nl
```

## 3. Before you trust a number

Most "the profiler doesn't show X" reports are collection-configuration problems. Check these first.

**Collection level gates most columns.** Shapes, data types, formats, operator type, task type and all AI Core metric columns are populated only when `--task-time` is `l1`. At `l0` they are collected as `N/A` **[documented]**. The utilization ratio columns additionally require `--aic-mode` to be `task-based` **[documented]**.

**Which metric group you asked for.** vLLM-Ascend requests `PipeUtilization` — see `aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization` in `vllm_ascend/profiler/torch_npu_profiler.py` **[code]**. That choice determines which ratio columns exist. `ArithmeticUtilization` gives the per-dtype breakdown instead, and the two are mutually exclusive in one capture. The `*_active_bw(GB/s)` bandwidth fields need `--aic-metrics=MemoryDetail` on A2/A3 products **[documented]**.

**Your product family changes the column set.** On Atlas A2 and A3 products the cube core and vector core report separately, as `aic_*` and `aiv_*`. On Atlas Inference Products there is a single AI Core: there are **no `aiv_` columns at all**, and vector instruction time appears as `aic_vec_ratio` **[documented]**. A script that greps for `aiv_vec_ratio` silently finds nothing on those parts.

**Python stack inflates traces.** vLLM enables it by default; `torch_profiler_with_stack=false` turns it off. Large traces are often large for this reason alone.

**Frequency changes invalidate `aicore_time(us)`.** If the AI Core frequency changed during capture — manual adjustment, or dynamic adjustment when power exceeds threshold — the documentation states the data is inaccurate and not recommended for reference **[documented]**.

## 4. Kernel utilization metrics

These are cycle ratios: the share of total cycles on that core spent issuing a given instruction class. They tell you *which unit inside the core is busy*, which is how you distinguish "this kernel is slow because it moves too much memory" from "this kernel is slow because it launches too many programs".

### 4.1 The naming trap

The same physical counter has **different column names in different files**. This is the single most common way to waste an afternoon.

| Counter | In `PipeUtilization.csv` (`msprof op`) | In `op_summary` / profiler output |
|---|---|---|
| Cube instruction cycle ratio | `aic_cube_ratio` | `*_mac_ratio` |
| Cube fp16 cycle ratio | `aic_cube_fp16_ratio` | `*_mac_fp16_ratio` |
| Cube int8 cycle ratio | `aic_cube_int8_ratio` | `*_mac_int8_ratio` |
| Vector FLOPs | `aiv_vec_fops` | `*_vector_fops` |

`ai*` and `*` are documented placeholders meaning `aic` (cube core) or `aiv` (vector core) **[documented]**. There is no `aic_mac_ratio` in `PipeUtilization.csv` and no `aic_cube_ratio` in `op_summary`. Match against your own header, not against memory.

### 4.2 The two derived metrics

Ascend documents formulas and interpretation for exactly two metrics. These are the most useful things in the whole table, because everything else ships without thresholds.

```text
memory_bound = mte2_ratio / max(mac_ratio, vec_ratio)
```

> If the value is less than 1, no memory bound exists. If the value is greater than 1, the AI Core is mostly engaged in memory transfer instead of computation when executing tasks. A greater value indicates a more severe bound. **[documented]**

```text
cube_utilization(%) = total_cycles / (freq * core_num * task_duration)
```

> Check whether the number of operations of the Cube operator in a unit time reaches the theoretical upper limit. A value closer to 100% indicates a value closer to the theoretical upper limit. **[documented]**

If you compute only one number from a profile, compute `memory_bound`. It separates the two optimization strategies — a memory-bound kernel wants fusion or a better layout, a compute-bound one wants a better algorithm or dtype — and it needs no judgement call.

### 4.3 Reading the ratios

The only interpretation Ascend documents for the remaining fields is that `icache_miss_rate` is better when smaller **[documented]**. Everything below is **our own heuristic**, derived from the cases in section 6. It is a starting point for where to look, not a pass/fail gate.

| What you see | Usually means | Lever |
|---|---|---|
| High `*_scalar_ratio` | Per-program fixed cost dominates: too many small programs | Increase work per program; flatten the iteration space |
| `memory_bound > 1`, low `mac`/`vec` | Kernel is moving bytes, not computing | Fuse the chain; remove round trips through GM |
| High `*_mte2_ratio`, low `*_mte3_ratio` | Read-heavy; re-reading the same operand | Tile for reuse; check layout and format |
| High `*_mte3_ratio` | Write-heavy; materialising intermediates | Fuse consumers so intermediates stay in UB |
| Low `aic_cube_ratio` on a GEMM | Not reaching the cube unit | Check dtype, alignment, and whether it fell back to vector |
| High `*_icache_miss_rate` | Instruction stream too large for iCache | Reduce unrolling and specialisation |
| Non-zero `*_scalar_wait_id*_time` | Inter-core synchronisation stalls | See section 5.2 |

The scalar stall fields are worth knowing by name, because they are the clearest synchronisation evidence the profiler gives you: `*_scalar_wait_time` (intra-core waits), `*_scalar_wait_id0_time` through `*_scalar_wait_id15_time` (inter-core waits, per core ID), `*_scalar_mte2_stall_time` and `*_scalar_mte3_stall_time` (blocked on a full transfer queue), `aic_scalar_cube_stall_time` and `aic_scalar_vector_stall_time` (blocked on a full compute queue) **[documented]**.

## 5. The five bottleneck classes

### 5.1 Communication bottlenecks

**Where to look.** The `HCCL` lane in `trace_view.json`, and the `Overlap Analysis` lane, which separates `Computing`, `Communication`, `Communication(Not Overlapped)` and `Free`.

**What it means.** `Communication(Not Overlapped)` is the number that matters. Total communication time is not a bottleneck if it hides behind compute. Only the un-overlapped part is on the critical path.

**Levers.** FlashComm and MC2 move communication into the operator so it overlaps by construction; see [Optimization and Tuning](optimization_and_tuning.md) for the HCCL environment knobs and the `enable_fused_mc2` / `mc2_comm_alg` settings. Before reaching for any of them, confirm the un-overlapped share is actually large.

!!! note "AI CPU communication launch cost"
    A large `HcclLaunchAicpuKernel` contribution means communication is being launched through AI CPU rather than dispatched on device. In one Mistral Large 4 profile this accounted for 1.07 s, or 11.9% of the captured window **[dev]**. This is a dispatch-path problem, not a bandwidth problem, and the levers are different.

### 5.2 Unwanted synchronisation

**Where to look.** Three places, in order of how often they are the answer:

1. **Host-side device syncs.** `tensor.item()` on a device tensor forces a device-to-host transfer and blocks the host. `AGENTS.md` calls this out as a review requirement for a reason: in the async scheduler the host must stay ahead of the device, and one `item()` in a hot path serialises the whole step.
2. **Device-side waits**, via the `*_scalar_wait_id*_time` fields from section 4.3.
3. **Gaps on the compute stream** with no kernel on any other stream — the host failed to keep the device fed.

**How to tell the difference.** A host-side sync shows as a gap on the device stream that lines up with a long host-side `aten::` or `Runtime` event. A device-side wait shows as cycles inside the kernel. A dispatch problem shows as many small gaps, each roughly the per-launch cost, with no corresponding host event.

**The non-obvious failure.** A sync-free path is a precondition for async scheduling to pay off at all. The target-side sampler in vLLM-Ascend is deliberately sync-free — all host decisions read pre-staged numpy mirrors rather than device tensors — and that is what lets step N's sampling overlap step N+1's scheduling.

### 5.3 Fusable op chains

**Where to look.** Kernel order on one stream, from `kernel_details.csv` start times.

**What qualifies.** A chain is a real candidate when the adjacency is *deterministic* — the same kernels appear back to back in nearly every occurrence, with no foreign kernel ever interleaved. Deterministic adjacency is the trace-level proxy for a true data dependency with no scheduling slack. A pair that is sometimes adjacent is a scheduling coincidence, not a fusion opportunity.

**How to rank them.** By recoverable time, not by count:

```text
recoverable ≈ occurrences × (Σ kernel_dur + Σ inter-kernel gaps − ideal_fused_time)
ideal_fused_time ≈ (bytes(first_input) + bytes(last_output)) / HBM_bandwidth
```

The intuition: an N-kernel elementwise chain pays N round trips to global memory plus N launches; the fused version pays one. If your CSV carries the shape and data-type columns, `bytes` comes for free and this is a real number rather than a guess.

**Classify before you act.** Not every chain wants a kernel:

- All vector-core elementwise names (`Add`, `Mul`, `Cast`, `Rsqrt`, `Sigmoid`, `Silu`) — a genuine fusion candidate.
- Contains `TransData`, `Cast`, `Memcpy`, `Contiguous`, `AsStrided` — a layout or format-propagation problem. Usually cheaper to fix than to fuse.
- Contains an `AI_CPU` task type — not a fusion problem. Getting the op off AI CPU is a bigger win than fusing around it.
- Small kernels where the gap before each exceeds its duration — dispatch-bound. Fusion helps, but so does graph mode.

Before writing anything, check whether an existing fused operator already covers the chain: `npu_add_rms_norm`, `npu_swiglu`, `npu_rotary_mul`, `npu_fused_infer_attention_score`, `npu_grouped_matmul` and friends. The existing kernels under `vllm_ascend/ops/triton/` and their documentation in `vllm_ascend/ops/triton/docs/` are the second place to look.

### 5.4 Kernel utilization alerts

Covered in section 4. The workflow: shortlist by aggregate time, compute `memory_bound` per kernel, then use the ratio table to pick which lever to pull. Do not start from the ratios — a kernel with terrible ratios and 0.1% of step time is not worth your afternoon.

### 5.5 Overlap analysis

**Where to look.** The `Overlap Analysis` lane, and stream occupancy across all streams in `trace_view.json`.

**What it means.** Overlap is concurrency, not launch cost. This distinction decides which tool applies:

- **Graph capture** (`aclgraph`, torchair) removes *host launch* cost. It does not create concurrency and does not reduce device time.
- **Multi-stream and fused communication operators** create concurrency.
- **Async scheduling** overlaps host work with device work.

A profile that shows the device busy end to end with small gaps is launch-bound: graph mode helps. A profile that shows one stream busy and others idle while total device time is the problem needs fusion or a better algorithm; graph mode will do nothing. See [Graph Mode](../../user_guide/feature_guide/graph_mode.md) for the configuration.

## 6. Worked examples

Four cases from vLLM-Ascend kernel work, each illustrating a different reading of the same kind of data.

### 6.1 Scalar-bound at high load — `_penalties_kernel`

*vllm-project/vllm-ascend#18613, `vllm_ascend/worker/v2/sample/penalties.py`*

The sampling penalties kernel was launched on a 2-D grid of `(num_tokens, vocab_grid_size)`. At high decode batch sizes it became scalar-bound: the kernel was spending its cycles on per-program setup rather than on the vector work it existed to do.

The reasoning, from the commit itself:

> The per-program fixed cost is scalar and the per-block cost is vector, so total cost tracks how many programs are launched rather than how many bytes move, which is also why this choice moves the bottleneck.

That sentence is the general lesson. When the fixed cost per program is scalar and the real work is vector, the thing to minimise is **program count**, not bytes moved — and `*_scalar_ratio` is the column that tells you which regime you are in.

The first fix modelled the trade-off explicitly, choosing a grid size that minimised `waves × (fixed_cost + blocks_per_program)` with the fixed cost calibrated at 4 block-equivalents on A2 **[code]**. The follow-up refactor removed the model entirely: launch **one program per vector core** and give each a contiguous run of the flattened `(token, vocab_block)` space. Same amortisation, no calibration constant, less code.

```python
num_workers = max(1, get_vectorcore_num())
total_tiles = num_tokens * num_vocab_blocks
tiles_per_worker = triton.cdiv(total_tiles, num_workers)
_penalties_kernel[(num_workers,)](...)
```

**Two things to take from this.** First, flattening the iteration space and sizing the grid to the hardware is usually better than computing a clever grid. Second, the investigation surfaced a latent bug the profile had been hiding: the old `min(num_vocab_blocks, 65535 // num_tokens)` silently evaluated to **zero** once `num_tokens` exceeded the Triton-Ascend `coreDim` limit of 65535. Profiling work finds correctness bugs; check for them rather than only chasing the time.

### 6.2 Grid sizing can make things catastrophically worse — SISO RoPE

*vllm-project/vllm-ascend#23844, `vllm_ascend/ops/triton/rope.py`*

The single-head sparse-indexer RoPE kernel was tiled over tokens so that one program handles `BLOCK_M` token rows instead of one. The committed documentation records the resulting bounds: `BLOCK_M` is a power of two chosen from the ratio of tokens to vector cores, floored at 16 and capped at 128, measured on a 64-vector-core Ascend 950DT at rotary width 64 in BF16 **[code]**.

The floor is the interesting part. An early version of the heuristic handed out `BLOCK_M = 1` for small batches, on the assumption that maximising program count would maximise parallelism. One row per program is catastrophic:

| `BLOCK_M` | Kernel time (8192 tokens, interleaved) |
|---|---|
| 1 | 863.87 µs |
| 2 | 24.46 µs |
| 128 | 4.25 µs |

**[dev]** — microbenchmark on Ascend 950DT recorded during development; not reproduced in CI.

Worse, the heuristic caused a **regression on the shape that matters most**: at 32 tokens — the sparse-decode verify shape, hit on every decode step — time went from 1.99 µs to 10.10 µs, five times slower **[dev]**. The optimisation made the common case worse while improving the long-prefill case.

The root cause was not a tuning miss. The heuristic had been written to fix an under-parallelisation problem that was *assumed rather than measured*. It is the same error as 6.1 in the opposite direction: maximising program count without checking which regime the kernel is in.

!!! warning "Nothing currently guards the floor"
    If `_siso_token_block_size` is changed back toward 1, the test suite still passes and the decode regression returns silently. A CPU-runnable assertion in `tests/ut/` that `_siso_token_block_size(32, 64) >= 16` would catch it. This is the highest-value test for this kernel, because it guards the mistake that actually happened.

### 6.3 Dtype is a utilization decision — Mistral Indexer Q

*`vllm_ascend/ops/triton/mistral/indexer_q.py`*

The fused indexer-query kernel originally emulated BF16 rounding by computing in FP32 and rounding after each step. Switching the SSMax and query scaling to native BF16 arithmetic removed the emulation entirely, while RoPE kept its FP32 rotation and interleaved BF16 store.

This is where `ArithmeticUtilization` earns its place: `*_vec_fp32_ratio` versus `*_vec_fp16_ratio` tells you which precision the vector unit is actually issuing. An "FP32 for safety" choice inside a kernel is invisible in aggregate timing and obvious in these columns.

The accuracy obligation is real, and the committed test criteria show the shape of it: the non-RoPE tail must match the BF16 reference exactly, while the complete query is held to at least 99% of elements within `atol=rtol=2**-6` and a maximum absolute error of 1 **[code]**. Precision changes need a reference and a documented tolerance, not a spot check.

### 6.4 Measure before you reach for graph capture — the sampler

*Analysis only; no change was made.*

The question was whether to capture the target-model sampler in an ACL graph. The answer was no, and the reasoning generalises.

The sampler's existing performance strategy is host-side branch elision — it skips kernel launches entirely when no request in the batch uses a feature:

```python
if np.all((temp_np == 0.0) | (temp_np == 1.0)):
    return            # "Skip the kernel launch."
```

A static graph must fix one branch at capture time. So capture forces a choice between combinatorial capture (branches × shape buckets, re-triggered whenever batch composition changes) or dropping every skip and always paying the kernels — which *adds* device work.

And the payoff would have been small for a structural reason: on a decode step the sampler is roughly 5 to 10 launches, while its device cost is dominated by repeated full passes over the `[num_tokens, vocab]` FP32 logits tensor. Capture removes launch cost; it removes none of that memory traffic.

The conclusion was to **fuse rather than capture** — collapse temperature, min-p, top-k/top-p and categorical sampling into one pass, keeping the early-outs inside the kernel. That addresses both launch count and memory traffic, and needs no shape bucketing.

!!! note
    These were magnitude estimates read off the code, not measurements. The recommendation that came with them was to profile the post-forward region at a real batch size *first*, and confirm it is on the critical path at all — under async scheduling much of its host cost is already hidden behind the next step's scheduling.

## 7. How to not fool yourself

Every item here is a mistake that was actually made during the work in section 6, and each one produced a confident, wrong number.

**Time the device, not the wrapper.** Comparing a direct kernel launch against a full Python wrapper call measures Python dispatch overhead and reports it as a kernel regression. During the RoPE work this produced a false alarm that the optimisation was making things slower. Compare like with like, and prefer device time.

**Check what your name filter matched.** A device-time query that matched kernels by name prefix returned `nan`, because the baseline's shorter name was a prefix of the new kernel's. Assert that your filter matched a plausible number of kernels before you trust the aggregate.

**Verify the code path is the one the model takes.** The RoPE kernel was dispatched on `n_head == 1 and is_neox_style`. The target model set `is_rope_neox_style = False`, so it never reached the new kernel — and every benchmark script passed `is_neox_style=True` explicitly. The result was a genuine 11.4× measurement of a branch the model never executes. Before trusting any speedup, confirm the dispatch condition is true for the real configuration.

**In-situ and isolated numbers are not comparable.** The same shape measured 58.689 µs in a full-model profile and 40.49 µs in a microbenchmark. That 45% gap was not an error to reconcile: the in-situ kernel competes for HBM bandwidth with MoE GEMMs and communication streams, and the isolated one has the device to itself. Both numbers were correct. If you want the in-situ effect of a change, re-profile the full model with the change applied — do not scale a microbenchmark result.

**One number is not a measurement.** Shapes differing by a factor of two can differ in optimal configuration by a factor of two hundred, as in 6.2. Sweep the shapes the model actually runs, including the small decode shapes, before concluding anything.

**Mine in eager, verify in graph.** Under graph replay the host side is a single launch, so host→device correlation collapses and module-level attribution is mostly gone. Find candidates in eager mode where attribution is rich; confirm the gain under the graph mode you will actually ship. Graph capture mode can also be silently lowered, so confirm the mode you asked for is the mode you got.

## 8. Scaling past eyeballing

`trace_view.json` is Chrome Trace Event Format — a flat array of `ph:"X"` duration events, `ph:"M"` metadata, and `ph:"s"`/`ph:"f"` flow events. It is entirely machine-readable; the only problem is that it is 50 MB to 1 GB.

The structural observation that makes automation tractable: an LLM decode trace is **extremely periodic**. L identical layers × N steps means the whole timeline collapses to one canonical period plus variance — a few hundred rows. Everything you do by eye in MindStudio Insight is mechanically computable on that reduced form.

A workable pipeline:

1. **Classify lanes** from the `ph:"M"` metadata first, building `pid → process_name` and `(pid, tid) → thread_name`. This gives you `Ascend Hardware` (tid is the stream id), `CANN`, the Python process, `Overlap Analysis` and `HCCL` without guessing.
2. **Link host to device** through the flow events, falling back to correlation id, falling back to timestamp containment. The spelling drifts between CANN and `torch_npu` versions, so detect and fall back rather than hardcoding.
3. **Segment into periods** by autocorrelating the device kernel-name sequence. The smallest lag with a high self-match score is one decoder layer; L times that is one model step. This needs nothing from the host side and survives graph replay.
4. **Fold and compare.** Median-fold the repeats into a canonical sequence with p50 and p95 per slot. Per-slot outliers are themselves a finding. Aligning two canonical sequences by slot gives you a per-kernel before/after delta, which is the mode you will use most once the first report exists.

Two notes before building any of this. `msprof-analyze advisor all -d <dir>` from Ascend's `mstt` toolkit already does AI-CPU detection, dispatch-bound analysis and affinity-API suggestions — run it and treat its output as one input rather than re-implementing it. And if your `torch_npu` accepts a list for `export_type`, exporting the database alongside the text output turns this entire analysis into SQL over indexed tables instead of streaming a large JSON.

The natural integration point in this repository is `tools/profiling/parse.py`, which already calls `analyse()` per rank and publishes `ASCEND_PROFILER_OUTPUT` before upload. A digest generated there would travel with the archive and be readable without downloading the trace.

!!! note "Not yet implemented"
    No part of section 8 is implemented in this repository today. It is recorded here as a design, and because the reasoning behind steps 1 to 3 is useful even if you only ever do this once by hand.

## 9. Field reference

Retrieved 2026-12-16 from CANN documentation. **Field names and availability vary by CANN version and product family — verify against your own file headers.**

### 9.1 `PipeUtilization.csv` (`msprof op`)

A2 / A3 products. `ai*` is `aic` (cube core) or `aiv` (vector core).

| Field | Description (verbatim) |
|---|---|
| `block_id` | Number of running task blocks, which corresponds to the number of cores configured during task running. |
| `sub_block_id` | Name and sequence number of each block used for task running. |
| `aic_time(us)` | Execution time of each AI Cube Core compute unit after the task is allocated to the unit, in μs. |
| `aic_total_cycles` | Total number of cycles executed on each AI Cube Core compute unit after the task is allocated to the unit. |
| `aiv_time(us)` | Execution time of each AI Vector Core compute unit after the task is allocated to the unit, in μs. |
| `aiv_total_cycles` | Total number of cycles executed on each AI Vector Core compute unit after the task is allocated to the unit. |
| `aiv_vec_time(us)` | Time taken to execute Vector instructions |
| `aiv_vec_ratio` | Ratio of cycles taken to execute Vector instructions to the total cycles. |
| `aic_cube_time(us)` | Time taken to execute Cube instructions (fp16 and s16). |
| `aic_cube_ratio` | Ratio of cycles taken to execute Cube instructions (fp16 and s16) to the total cycles. |
| `ai*_scalar_time(us)` | Time taken to execute Scalar instructions |
| `ai*_scalar_ratio` | Ratio of cycles taken to execute Scalar instructions to the total cycles. |
| `aic_fixpipe_time(us)` | Time taken to execute fixpipe instructions (L0C-to-GM/L1 movement) |
| `aic_fixpipe_ratio` | Ratio of cycles taken to execute fixpipe instructions (L0C-to-GM/L1 movement) to the total cycles. |
| `aic_mte1_time(us)` | Time taken to execute MTE1 instructions (L1-to-L0A/L0B movement), excluding the movement wait time. |
| `aic_mte1_ratio` | Ratio of cycles taken to execute MTE1 instructions (L1-to-L0A/L0B movement) to the total cycles. |
| `ai*_mte2_time(us)` | Time taken to execute MTE2 instructions (GM-to-AI Core movement). |
| `ai*_mte2_ratio` | Ratio of cycles taken to execute MTE2 instructions (GM-to-AI Core movement) to the total cycles. |
| `ai*_mte3_time(us)` | Time taken to execute MTE3 instructions (AI Core-to-GM movement). |
| `ai*_mte3_ratio` | Ratio of cycles taken to execute MTE3 instructions (AI Core-to-GM movement) to the total cycles. |
| `ai*_icache_miss_rate` | iCache miss rate, that is, L1 cache that does not hit instructions. The smaller the value, the better. |
| `aic_mte3_active_bw(GB/s)` | Active bandwidth of MTE3 instructions (AI Core-to-DDR Cube movement) corresponding to the active cycles. |
| `aiv_mte3_active_bw(GB/s)` | Active bandwidth of MTE3 instructions (AI Core-to-DDR AIV movement) corresponding to the active cycles. |
| `aic_fixpipe_active_bw(GB/s)` | Active bandwidth of fixpipe instructions (L0C-to-OUT/L1 movement) corresponding to the active cycles. |
| `aiv_mte2_active_bw(GB/s)` | Active bandwidth of MTE2 instructions (DDR-to-AI Core AIV movement) corresponding to the active cycles. |
| `aic_mte1_active_bw(GB/s)` | Active bandwidth of MTE1 instructions in the Cube unit (L1-to-L0A, L1-to-L0B). Requires `--aic-metrics=MemoryDetail`. |
| `aic_mte2_active_bw(GB/s)` | Active bandwidth of MTE2 instructions in the Cube unit (GM-to-L1, GM-to-L0A, GM-to-L0B). Requires `--aic-metrics=MemoryDetail`. |

Scalar issue and stall fields:

| Field | Description (verbatim) |
|---|---|
| `ai*_scalar_single_time(us)` | Instruction time for single-issue Scalar instructions (one instruction issued per cycle). |
| `ai*_scalar_dual_time(us)` | Instruction time for dual-issue Scalar instructions (two instructions issued per cycle). |
| `ai*_scalar_wait_time(us)` | Blockage time caused by intra-core wait instructions within Scalar operations. |
| `ai*_scalar_wait_id*_time(us)` | Blockage time caused by inter-core wait instructions for IDs within Scalar operations. `id*` is any core ID from ID0 to ID15; shown only when data is available. |
| `aic_scalar_mte1_stall_time(us)` | Scalar instruction blockage time caused by a full MTE1 IQ queue. |
| `ai*_scalar_mte2_stall_time(us)` | Scalar instruction blockage time caused by a full MTE2 IQ queue. |
| `ai*_scalar_mte3_stall_time(us)` | Scalar instruction blockage time caused by a full MTE3 IQ queue. |
| `aic_scalar_cube_stall_time(us)` | Scalar instruction blockage time caused by a full Cube IQ queue. |
| `aic_scalar_vector_stall_time(us)` | Scalar instruction blockage time caused by a full Vector IQ queue. |
| `ai*_scalar_wait_ib_time(us)` | Time spent by Scalar instructions waiting for iCache via the IB. |
| `aic_scalar_stall_by_ub_time(us)` | Scalar instruction blockage time caused by the UB. |

On **Atlas Inference Products** the set is reduced and single-core: `aic_time(us)`, `aic_total_cycles`, `aic_cube_time(us)`, `aic_cube_ratio`, `aic_scalar_time(us)`, `aic_scalar_ratio`, `aic_mte1_time(us)`, `aic_mte1_ratio`, `aic_mte2_time(us)`, `aic_mte2_ratio`, `aic_mte3_time(us)`, `aic_mte3_ratio`, `aic_icache_miss_rate`, `aic_vec_time(us)`, `aic_vec_ratio`.

### 9.2 `op_summary` — identification and timing columns

`Device_id`, `Model Name`, `Model ID`, `Task ID`, `Stream ID`, `Infer ID`, `Op Name`, `OP Type`, `OP State`, `Task Type`, `Task Start Time(us)`, `Task Duration(us)`, `Task Wait Time(us)`, `Block Num`, `HF32 Eligible`, `Mix Block Num`, `Input Shapes`, `Input Data Types`, `Input Formats`, `Output Shapes`, `Output Data Types`, `Output Formats`, `Context ID`, `aiv_time(us)`, `aicore_time(us)`, `total_cycles`.

Three of these are easy to overlook and immediately useful:

- `Task Wait Time(us)` — "Interval between tasks". This is your inter-kernel gap, straight from the CSV, without touching the trace.
- `Task Duration(us)` — includes scheduling time to the accelerator and response end time, not just execution.
- `Mix Block Num` — block count of the secondary accelerator for operators that run on both AI Core and Vector Core.

### 9.3 `op_summary` — PipeUtilization columns

`*_vec_time(us)`, `*_vec_ratio`, `*_mac_time(us)`, `*_mac_ratio`, `*_scalar_time(us)`, `*_scalar_ratio`, `aic_fixpipe_time(us)`, `aic_fixpipe_ratio`, `*_mte1_time(us)`, `*_mte1_ratio`, `*_mte2_time(us)`, `*_mte2_ratio`, `*_mte3_time(us)`, `*_mte3_ratio`, `*_icache_miss_rate`, `memory_bound`, `cube_utilization(%)`.

### 9.4 `op_summary` — ArithmeticUtilization columns

`*_mac_fp16_ratio`, `*_mac_int8_ratio`, `*_vec_fp32_ratio`, `*_vec_fp16_ratio`, `*_vec_int32_ratio`, `*_vec_misc_ratio`, `*_cube_fops`, `*_vector_fops`.

The standalone `ArithmeticUtilization.csv` from `msprof op` uses cube-prefixed spellings instead: `aic_cube_ratio`, `aic_cube_fp16_ratio`, `aic_cube_int8_ratio`, `aic_cube_fops`, `aic_cube_total_instr_number`, `aic_cube_fp_instr_number`, `aic_cube_int_instr_number`, `aiv_vec_ratio`, `aiv_vec_fp32_ratio`, `aiv_vec_fp16_ratio`, `aiv_vec_int32_ratio`, `aiv_vec_int16_ratio`, `aiv_vec_misc_ratio`, `aiv_vec_fops`.

### 9.5 Sources

- [PipeUtilization (Percentages of Time Taken by Compute Units and MTEs)](https://www.hiascend.com/document/detail/en/canncommercial/850/devaids/optool/atlasopdev_16_0099.html) — CANN Commercial Edition 8.5.0
- [op_summary (Operator Details)](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/devaids/Profiling/atlasprofiling_16_0067.html) — CANN Community Edition 9.0.0
- [ArithmeticUtilization (Time Consumptions and Percentages of Cube and Vector Instructions)](https://www.hiascend.com/document/detail/en/canncommercial/800/devaids/optool/atlasopdev_16_0092.html) — CANN Commercial Edition 8.0.0

## See also

- [Service Profiling Guide](service_profiling_guide.md) — collecting the data
- [Optimization and Tuning](optimization_and_tuning.md) — environment and runtime knobs
- [Performance Benchmark](performance_benchmark.md) — end-to-end benchmarking
- [msprobe Guide](msprobe_guide.md) — accuracy debugging
- `vllm_ascend/ops/triton/docs/` — per-kernel documentation, including measured validation results
