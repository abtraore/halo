"""Inkling 2's attention output gate, ``sigmoid(gate_proj(hidden)) * attention``, on the CPU, where the fused GLU
kernels' sigmoid combine runs its eager form: the patched forward against upstream's on both modeling modules, the
calls that keep upstream's computation, and the load-time warm-up's registration and layouts. The combine's kernels
run in ``tests/gpu/kernels/test_fused_glu.py``."""

from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import (
    UPSTREAM_GATED_OUTPUT_PROJECTION_FORWARD,
    UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD,
    apply_inkling2_patches,
    gated_output_projection_layouts,
    warm_gated_output_projections,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

HIDDEN, HEADS, HEAD_DIM = 32, 4, 8
UPSTREAM = {
    inkling2_modeling.Inkling2GatedOutputProjection: UPSTREAM_GATED_OUTPUT_PROJECTION_FORWARD,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection: UPSTREAM_LOOP_GATED_OUTPUT_PROJECTION_FORWARD,
}


class _Subclass(torch.Tensor):
    """A tensor subclass in place of a DTensor, whose local shards the kernels would read as the whole tensor."""


@pytest.fixture(autouse=True)
def _installed():
    apply_inkling2_patches()


@pytest.fixture
def combine_calls(monkeypatch) -> list:
    """The sigmoid combine's calls, each passed on to it."""
    calls = []
    combine = family._SIGMOID_GATE

    def recorded(gate: torch.Tensor, attn_output: torch.Tensor) -> torch.Tensor:
        calls.append((gate.dtype, attn_output.dtype))
        return combine(gate, attn_output)

    monkeypatch.setattr(family, "_SIGMOID_GATE", recorded)
    return calls


def _projection(cls: type, dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    return cls(SimpleNamespace(hidden_size=HIDDEN), HEADS, HEAD_DIM).to(dtype)


def _inputs(dtype: torch.dtype, attn_tokens: int = 5):
    generator = torch.Generator().manual_seed(1)
    hidden_states = torch.randn(2, 5, HIDDEN, generator=generator).to(dtype).requires_grad_()
    attn_output = torch.randn(2, attn_tokens, HEADS * HEAD_DIM, generator=generator).to(dtype)
    return attn_output.requires_grad_(), hidden_states


def _run(forward, module, attn_output, hidden_states):
    """The output and the gradients of the inputs and the weights, for one cotangent."""
    module.zero_grad(set_to_none=True)
    attn_output.grad = hidden_states.grad = None
    out = forward(module, attn_output, hidden_states)
    out.backward(torch.ones_like(out) / 3)
    weights = [param.grad.clone() for param in module.parameters()]
    return out.detach().clone(), attn_output.grad.clone(), hidden_states.grad.clone(), *weights


def _assert_upstream(module, attn_output, hidden_states) -> None:
    patched = _run(type(module).forward, module, attn_output, hidden_states)
    upstream = _run(UPSTREAM[type(module)], module, attn_output, hidden_states)
    assert all(torch.equal(got, expected) for got, expected in zip(patched, upstream, strict=True))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("cls", list(UPSTREAM), ids=lambda cls: cls.__name__)
def test_the_combine_computes_upstreams_forward(cls, dtype, combine_calls):
    module = _projection(cls, dtype)
    _assert_upstream(module, *_inputs(dtype))
    assert combine_calls == [(dtype, dtype)]


def test_a_broadcast_attention_output_keeps_upstreams_computation(combine_calls):
    """Upstream's product broadcasts an attention output of one position over the gate, which the kernels would not."""
    module = _projection(inkling2_loop_modeling.Inkling2LoopGatedOutputProjection, torch.bfloat16)
    _assert_upstream(module, *_inputs(torch.bfloat16, attn_tokens=1))
    assert combine_calls == []


def test_a_gate_in_another_dtype_keeps_upstreams_computation(combine_calls):
    """Under autocast the gate projection runs in bf16 while an fp32 attention output stays fp32, and upstream rounds
    the product to the attention output's dtype, where the combine would round it to the gate's."""
    module = _projection(inkling2_loop_modeling.Inkling2LoopGatedOutputProjection, torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _assert_upstream(module, *_inputs(torch.float32))
    assert combine_calls == []


def test_a_tensor_subclass_keeps_upstreams_computation(combine_calls):
    module = _projection(inkling2_loop_modeling.Inkling2LoopGatedOutputProjection, torch.bfloat16)
    attn_output, hidden_states = _inputs(torch.bfloat16)
    wrapped = attn_output.detach().as_subclass(_Subclass).requires_grad_()
    assert torch.equal(module(wrapped, hidden_states), UPSTREAM[type(module)](module, wrapped, hidden_states))
    assert combine_calls == []


@pytest.mark.parametrize("family_name", ["inkling2_text", "inkling2_loop_text"])
def test_the_layouts_are_each_attention_width_in_each_run_dtype(family_name):
    model = tiny_family_model(TINY_MOE_FAMILIES[family_name]).to(torch.bfloat16)
    config = model.config
    widths = {
        config.num_attention_heads * config.head_dim,
        config.swa_num_attention_heads * config.swa_head_dim,
    }
    cpu = torch.device("cpu")
    assert gated_output_projection_layouts(model) == {(cpu, torch.bfloat16, width) for width in widths}
    # fp32 masters of a model loaded in bf16, as FSDP2 runs them: the warm-up covers both dtypes a step can hand it.
    model.float()
    model.config.dtype = torch.bfloat16
    expected = {(cpu, dtype, width) for dtype in (torch.float32, torch.bfloat16) for width in widths}
    assert gated_output_projection_layouts(model) == expected


def test_the_family_patches_register_the_warm_up():
    assert warm_gated_output_projections in kernel_warmups._warmups


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
