#!/usr/bin/env python
"""When Inkling 2's attention residuals run on their kernels and what the kernel path computes, with the kernels
replaced by an eager form: the knob, the truth table of modules and calls that stay on the matmuls and the reason each
logs, the wiring of every residual class against the matmul forward, and the load-time warm-up's layouts. The kernels
themselves run in ``tests/gpu/kernels/test_attention_residual_kernels.py``."""

import logging
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.model_loading.liger.fused_modules import _native_rms_norm_class
from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import (
    apply_inkling2_patches,
    attention_residual_layouts,
    is_attention_residual_fusable,
    uses_attention_residual_kernels,
    warm_attention_residuals,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_ATTENTION_RESIDUAL_KERNELS"
HIDDEN = 24
CUDA = torch.device("cuda", 0)
# Off the release's 1e-6, so a path that drops the norm's own eps shows.
EPS = 1e-3


@pytest.fixture(autouse=True)
def _installed():
    apply_inkling2_patches()


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=HIDDEN, _attn_implementation="eager", loop_layer_index_start=2, loop_layer_index_end=6
    )


def _residual(kind: str) -> tuple[torch.nn.Module, tuple, int]:
    """A residual of each class with its queries drawn: the module, its extra forward arguments, its query count."""
    torch.manual_seed(0)
    module, extra, queries = {
        "block-1": (inkling2_modeling.Inkling2BlockAttentionResidual(_config()), (), 1),
        "block-3": (inkling2_modeling.Inkling2BlockAttentionResidual(_config(), num_queries=3), (), 3),
        "loop-3": (inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual(_config(), num_queries=3), (), 3),
        "message": (inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual(_config()), (1,), 4),
    }[kind]
    torch.nn.init.normal_(module.query)
    module.norm.eps = EPS
    return module, extra, queries


@pytest.fixture
def module() -> torch.nn.Module:
    return _residual("block-3")[0]


def _states(blocks: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(2, 5, blocks, HIDDEN, generator=generator), torch.randn(2, 5, HIDDEN, generator=generator)


def _reason(module) -> str | None:
    blocks, partial = _states()
    return family._residual_unfusable_reason(module, blocks, partial)


def test_the_knob_is_on_by_default_and_read_per_call(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert uses_attention_residual_kernels()
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_attention_residual_kernels() is expected


def _hooked(module):
    module.norm.register_forward_hook(lambda *_: None)


def _prehooked(module):
    module.norm.register_forward_pre_hook(lambda *_: None)


def _backward_hooked(module):
    module.norm.register_full_backward_hook(lambda *_: None)


def _backward_prehooked(module):
    module.norm.register_full_backward_pre_hook(lambda *_: None)


def _weighted(module):
    module.norm = inkling2_modeling.Inkling2RMSNorm(HIDDEN)


def _holding_a_weight(module):
    module.norm.weight = torch.nn.Parameter(torch.ones(HIDDEN))


def _native(module):
    """The Liger role's subclass, as the loader swaps it in before the model is built."""
    module.norm.__class__ = _native_rms_norm_class(type(module.norm), casting_mode="gemma")


def _sharded(module):
    class _Sharded(torch.nn.Parameter):
        """Stands in for a DTensor parameter, which this host cannot build without a process group."""

    module.query = _Sharded(module.query.detach())


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_hooked, "forward or backward hook"),
        (_prehooked, "forward or backward hook"),
        (_backward_hooked, "forward or backward hook"),
        (_backward_prehooked, "forward or backward hook"),
        (_weighted, "the norm Inkling2RMSNorm in place of the release's weightless one"),
        (_holding_a_weight, "a weightless norm that holds a parameter or buffer"),
        (_sharded, "a query that is not a plain tensor"),
        # Past every check of the module, to the call's own: the Liger role's norm is the release's.
        (_native, "off CUDA"),
        (lambda module: None, "off CUDA"),
    ],
    ids=[
        "hook",
        "pre-hook",
        "backward-hook",
        "backward-pre-hook",
        "weighted-norm",
        "norm-weight",
        "dtensor",
        "liger-native-norm",
        "cpu",
    ],
)
def test_every_unservable_module_names_its_reason(module, mutate, reason):
    mutate(module)
    assert reason in _reason(module)


def test_a_servable_call_with_the_knob_off_stays_on_the_matmuls(module, monkeypatch):
    monkeypatch.setattr(family, "_residual_unfusable_reason", lambda *_: None)
    blocks, partial = _states()
    monkeypatch.setenv(KNOB, "0")
    assert not is_attention_residual_fusable(module, blocks, partial)
    monkeypatch.setenv(KNOB, "1")
    assert is_attention_residual_fusable(module, blocks, partial)


def test_a_fallback_logs_its_reason_once_and_a_cpu_call_never(module, monkeypatch, caplog):
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    blocks, partial = _states()
    with caplog.at_level(logging.WARNING, logger=family.logger.name):
        assert not is_attention_residual_fusable(module, blocks, partial)
        _hooked(module)
        for _ in range(2):
            assert not is_attention_residual_fusable(module, blocks, partial)
    assert [record.getMessage() for record in caplog.records if record.name == family.logger.name] == [
        "Inkling 2's attention residuals run as matmuls where they have a forward or backward hook on the norm."
    ]


def _eager_residual(block_states, partial, query, eps):
    """The kernels' contract in torch: fp32 ``[..., queries, hidden]``."""
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (stacked @ query.T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


@pytest.fixture
def eager_kernels(monkeypatch):
    """The kernel entry point as its eager form, recording the query shape and eps of each call, with every call
    deemed servable."""
    calls = []

    def run(block_states, partial, query, eps):
        calls.append((tuple(query.shape), eps))
        return _eager_residual(block_states, partial, query, eps)

    monkeypatch.setattr(family, "_residual_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "attention_residual", run)
    return calls


def _outputs_and_grads(module, extra, monkeypatch) -> dict[str, tuple]:
    """Output and gradients with the knob off and on."""
    blocks, partial = _states()
    runs = {}
    for mode in ("0", "1"):
        monkeypatch.setenv(KNOB, mode)
        module.zero_grad(set_to_none=True)
        leaves = [t.clone().requires_grad_() for t in (blocks, partial)]
        out = module(*leaves, *extra)
        out = torch.stack(out, dim=-2) if isinstance(out, tuple) else out
        (out * torch.linspace(-1.0, 1.0, HIDDEN)).sum().backward()
        runs[mode] = (out.detach(), *(leaf.grad for leaf in leaves), module.query.grad)
    return runs


@pytest.mark.parametrize("kind", ["block-1", "block-3", "loop-3", "message"])
def test_the_kernel_path_computes_the_matmul_forward(kind, eager_kernels, monkeypatch):
    module, extra, queries = _residual(kind)
    runs = _outputs_and_grads(module, extra, monkeypatch)
    assert eager_kernels == [((queries, HIDDEN), EPS)]
    for kernel_value, matmul_value in zip(runs["1"], runs["0"], strict=True):
        torch.testing.assert_close(kernel_value, matmul_value, rtol=1e-5, atol=1e-6)


def test_a_wrongly_wired_kernel_path_fails_the_comparison(eager_kernels, monkeypatch):
    monkeypatch.setattr(family, "attention_residual", lambda b, p, q, eps: _eager_residual(b, p, q.flip(0), eps))
    module, extra, _ = _residual("block-3")
    runs = _outputs_and_grads(module, extra, monkeypatch)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(runs["1"][0], runs["0"][0], rtol=1e-5, atol=1e-6)


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])


def test_the_family_patches_register_the_warm_up_once(registered):
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(warm_attention_residuals) == 1


def _tiny(family_name: str) -> torch.nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES[family_name]).to(torch.bfloat16)


@pytest.mark.parametrize(
    ("family_name", "expected"),
    [
        # Two blocks of three layers; one-query residuals before attention, before each MLP and at the end, three
        # queries before the full-attention layer's attention.
        ("inkling2_text", {(3, 1, torch.bfloat16), (3, 1, torch.float32), (3, 3, torch.bfloat16)}),
        # Four blocks of two layers, and the message residual's four queries.
        (
            "inkling2_loop_text",
            {(5, 1, torch.bfloat16), (5, 1, torch.float32), (5, 3, torch.bfloat16), (5, 4, torch.bfloat16)},
        ),
    ],
)
def test_the_layouts_are_read_off_the_model(family_name, expected):
    cpu, width = torch.device("cpu"), TINY_MOE_FAMILIES[family_name].build({}).config.hidden_size
    layouts = attention_residual_layouts(_tiny(family_name))
    assert layouts == {(cpu, torch.bfloat16, partial, width, states, queries) for states, queries, partial in expected}


def test_fp32_masters_also_warm_the_dtype_the_model_loaded_in():
    """fp32 master weights keep the embeddings in fp32 while FSDP2 computes in the dtype the model was loaded in, which
    the config records; a tiny model's config records none."""
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"])
    assert {layout[1] for layout in attention_residual_layouts(model)} == {torch.float32}
    model.config.dtype = torch.bfloat16
    assert {layout[1] for layout in attention_residual_layouts(model)} == {torch.float32, torch.bfloat16}


def test_the_warm_up_runs_once_per_cuda_layout_and_only_with_the_knob_on(monkeypatch):
    model = _tiny("inkling2_loop_text")
    real = attention_residual_layouts(model)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(family, "warm_attention_residual_kernels", lambda *arguments: calls.append(arguments))
    monkeypatch.setenv(KNOB, "1")
    warm_attention_residuals(model)
    assert calls == [], "a CPU layout was warmed"
    monkeypatch.setattr(family, "attention_residual_layouts", lambda m: {(CUDA, *layout[1:]) for layout in real})
    warm_attention_residuals(model)
    assert sorted(calls, key=str) == sorted(((CUDA, *layout[1:]) for layout in real), key=str)
    calls.clear()
    monkeypatch.setenv(KNOB, "0")
    warm_attention_residuals(model)
    assert calls == [], "the knob off still warmed"


def test_a_model_without_residuals_warms_nothing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(family, "warm_attention_residual_kernels", lambda *arguments: pytest.fail("warmed"))
    assert attention_residual_layouts(torch.nn.Linear(2, 2)) == set()
    warm_attention_residuals(torch.nn.Linear(2, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
