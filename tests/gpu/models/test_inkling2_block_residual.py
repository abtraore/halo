#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's forward, on the attention residual kernels and as matmuls,
matches upstream's residual, which transformers 5.24 runs as the eager attention, and peaks no higher in its forward
and backward."""

import os
import time
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.models.families.inkling2 import UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192
KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone()), seconds, peak


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward, kernels in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, "0"),
        ("matmuls", _block_attention_residual_forward, "0"),
        ("kernels", _block_attention_residual_forward, "1"),
    ):
        with mock.patch.dict(os.environ, {KNOB: kernels}):
            _scored(forward, module, block_states, partial, probe)
            runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream = runs.pop("upstream")
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        "GiB peak, " + ", ".join(f"{name} {run[2] * 1e3:.1f} ms / {run[3]:.2f} GiB peak" for name, run in runs.items())
    )
    for name, toolkit in runs.items():
        torch.testing.assert_close(
            toolkit[0], upstream[0], rtol=1e-4, atol=1e-4, msg=lambda m, name=name: f"{name}: {m}"
        )
        # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
        torch.testing.assert_close(
            toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2, msg=lambda m, name=name: f"{name}: {m}"
        )
        torch.testing.assert_close(
            toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4, msg=lambda m, name=name: f"{name}: {m}"
        )
        assert toolkit[3] <= upstream[3], (
            f"the {name} residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"
        )


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    return {"checks": checks}


if __name__ == "__main__":
    run()
