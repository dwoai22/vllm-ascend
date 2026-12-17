# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["num_rows"])
def _expert_output_rms_norm(
    output,
    scale,
    group_ends,
    num_rows,
    eps: tl.constexpr,
    num_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    block_experts: tl.constexpr,
    block_hidden: tl.constexpr,
    block_zero: tl.constexpr,
):
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    experts = tl.arange(0, block_experts)
    ends = tl.load(group_ends + experts, experts < num_experts, other=0).to(tl.int32)
    valid_rows = tl.minimum(tl.load(group_ends + num_experts - 1).to(tl.int32), num_rows)
    rows_per_program = tl.cdiv(valid_rows, programs)
    first = program * rows_per_program
    last = tl.minimum(first + rows_per_program, valid_rows)
    columns = tl.arange(0, block_hidden)

    for row in tl.range(first, last):
        expert = tl.sum(((experts < num_experts) & (row >= ends)).to(tl.int32), 0)
        offset = row.to(tl.int64) * hidden_size + columns
        x = tl.load(output + offset, columns < hidden_size, other=0).to(tl.float32)
        weight = tl.load(scale + expert * hidden_size + columns, columns < hidden_size, other=0)
        mean_square = tl.sum(x * x, 0) / hidden_size
        normalized = x * tl.rsqrt(mean_square + eps)
        tl.store(output + offset, normalized * weight, columns < hidden_size)

    # The combine receives a dense buffer with its unused rows zeroed.
    tail = valid_rows.to(tl.int64) * hidden_size
    end = num_rows.to(tl.int64) * hidden_size
    zero_offsets = tl.arange(0, block_zero)
    for tile in tl.range(program, tl.cdiv(end - tail, block_zero), programs):
        offsets = tail + tile * block_zero + zero_offsets
        tl.store(output + offsets, 0, offsets < end)


def expert_output_rms_norm_(
    output: torch.Tensor, scale: torch.Tensor, group_ends: torch.Tensor, eps: float
) -> None:
    """Normalize the routed rows in place and zero the unused output rows."""
    num_rows, hidden_size = output.shape
    if num_rows == 0:
        return
    init_device_properties_triton()
    num_experts = scale.size(0)
    _expert_output_rms_norm[(min(num_rows, get_vectorcore_num()),)](
        output,
        scale,
        group_ends,
        num_rows,
        eps,
        num_experts,
        hidden_size,
        triton.next_power_of_2(num_experts),
        triton.next_power_of_2(hidden_size),
        16_384,
    )
