#!/usr/bin/env python
"""When Inkling-2-Mini's message gates run on their kernels and what the kernel path computes, with the kernels
replaced by an eager form: the knob, the modules that stay eager and the reason each logs, the wiring of the gate
against its eager forward, and the load-time warm-up's registration and layouts. The kernels themselves run in
``tests/gpu/kernels/test_message_gate_kernels.py``."""

import logging
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.message_gate import MAX_RANK
from halo.model_loading.liger.fused_modules import _native_rms_norm_class
from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import (
    apply_inkling2_patches,
    is_message_gate_fusable,
    message_gate_layouts,
    uses_message_gate_kernels,
    warm_message_gates,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_MESSAGE_GATE_KERNELS"
HIDDEN = 32
RANK = 8
CUDA = torch.device("cuda", 0)
# Off the release's 1e-6, so a path that drops the norm's own eps shows.
EPS = 1e-3


@pytest.fixture(autouse=True)
def _installed():
    apply_inkling2_patches()


def _gate(hidden: int = HIDDEN, rank: int = RANK, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    """A frozen gate with every projection drawn, in ``dtype``: bf16 by default, the projections the family runs on the
    kernels. The release starts the two gate projections at zero, which keeps the message out."""
    torch.manual_seed(0)
    module = inkling2_loop_modeling.Inkling2LoopMessageGate(
        SimpleNamespace(hidden_size=hidden, loop_gate_rank=rank, rms_norm_eps=EPS)
    )
    with torch.no_grad():
        for param in module.parameters():
            param.normal_(std=0.3)
    return module.to(dtype).requires_grad_(False)


@pytest.fixture
def module() -> torch.nn.Module:
    return _gate()


@pytest.fixture
def fp32_module() -> torch.nn.Module:
    """In fp32, so the kernels' eager stand-in matches the eager forward to fp32 rounding; the wiring tests patch the
    dispatch to take every call."""
    return _gate(dtype=torch.float32)


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(2, 5, HIDDEN, generator=generator), torch.randn(2, 5, HIDDEN, generator=generator)


def _reason(module) -> str | None:
    return family._gate_unfusable_reason(module, *_inputs())


def test_the_knob_is_on_by_default_and_read_per_call(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert uses_message_gate_kernels()
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_message_gate_kernels() is expected


def _hooked(module):
    module.norm.register_forward_hook(lambda *_: None)


def _prehooked(module):
    module.norm.register_forward_pre_hook(lambda *_: None)


def _backward_hooked(module):
    module.norm.register_full_backward_hook(lambda *_: None)


def _weighted(module):
    module.norm = inkling2_loop_modeling.Inkling2LoopRMSNorm(HIDDEN)


def _holding_a_weight(module):
    module.norm.weight = torch.nn.Parameter(torch.ones(HIDDEN))


def _native(module):
    """The Liger role's subclass, as the loader swaps it in before the model is built."""
    module.norm.__class__ = _native_rms_norm_class(type(module.norm), casting_mode="gemma")


def _projection_hooked(module):
    module.down_proj.register_forward_hook(lambda *_: None)


def _adapted(module):
    """A PEFT adapter puts its own module in the linear's place."""

    class _Adapted(torch.nn.Linear):
        pass

    module.forget_gate_proj.__class__ = _Adapted


def _biased(module):
    module.message_gate_proj.bias = torch.nn.Parameter(torch.zeros(HIDDEN), requires_grad=False)


def _sharded(module):
    class _Sharded(torch.nn.Parameter):
        """Stands in for a DTensor parameter, which this host cannot build without a process group."""

    module.down_proj.weight = _Sharded(module.down_proj.weight.detach(), requires_grad=False)


def _trained(module):
    module.message_gate_proj.weight.requires_grad_(True)


def _half(module):
    module.down_proj.half()


def _release_pins(module):
    """Upstream's fp32 gate projections, which a load that casts to nothing keeps."""
    module.forget_gate_proj.float()
    module.message_gate_proj.float()


def _fp32(module):
    module.float()


def _wide(module):
    """Projections past the kernels' rank."""
    wide = _gate(rank=MAX_RANK + 1)
    module.down_proj, module.forget_gate_proj, module.message_gate_proj = (
        wide.down_proj,
        wide.forget_gate_proj,
        wide.message_gate_proj,
    )


def _off_sixteen(module):
    """Projections for a hidden size the kernels do not take, which upstream's forward would reject for these inputs
    anyway: the module's own sizes are read first."""
    narrow = _gate(hidden=HIDDEN - 8)
    module.down_proj, module.forget_gate_proj, module.message_gate_proj = (
        narrow.down_proj,
        narrow.forget_gate_proj,
        narrow.message_gate_proj,
    )


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_hooked, "a forward or backward hook on the norm"),
        (_prehooked, "a forward or backward hook on the norm"),
        (_backward_hooked, "a forward or backward hook on the norm"),
        (_weighted, "the norm Inkling2LoopRMSNorm in place of the release's weightless one"),
        (_holding_a_weight, "a weightless norm that holds a parameter or buffer"),
        (_projection_hooked, "a projection that is not a plain linear without bias or hooks"),
        (_adapted, "a projection that is not a plain linear without bias or hooks"),
        (_biased, "a projection that is not a plain linear without bias or hooks"),
        (_sharded, "a projection weight that is not a plain tensor"),
        (_trained, "a trained projection"),
        (_half, "projections in torch.float16, torch.bfloat16 and torch.bfloat16"),
        (_release_pins, "projections in torch.bfloat16, torch.float32 and torch.float32"),
        (_fp32, "projections in torch.float32, torch.float32 and torch.float32"),
        (_wide, f"a rank of {MAX_RANK + 1}"),
        (_off_sixteen, f"a hidden size of {HIDDEN - 8}"),
        # Past every check of the module, to the call's own: the Liger role's norm is the release's.
        (_native, "off CUDA"),
        (lambda module: None, "off CUDA"),
    ],
    ids=[
        "hook",
        "pre-hook",
        "backward-hook",
        "weighted-norm",
        "norm-weight",
        "projection-hook",
        "adapter",
        "bias",
        "dtensor",
        "trained",
        "fp16",
        "release-pins",
        "fp32",
        "rank",
        "hidden-size",
        "liger-native-norm",
        "cpu",
    ],
)
def test_every_unservable_module_names_its_reason(module, mutate, reason):
    mutate(module)
    assert reason in _reason(module)


def test_a_servable_call_with_the_knob_off_stays_eager(module, monkeypatch):
    monkeypatch.setattr(family, "_gate_unfusable_reason", lambda *_: None)
    hidden_states, message = _inputs()
    monkeypatch.setenv(KNOB, "0")
    assert not is_message_gate_fusable(module, hidden_states, message)
    monkeypatch.setenv(KNOB, "1")
    assert is_message_gate_fusable(module, hidden_states, message)


def test_a_fallback_logs_its_reason_once_and_a_cpu_call_never(module, monkeypatch, caplog):
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    hidden_states, message = _inputs()
    with caplog.at_level(logging.WARNING, logger=family.logger.name):
        assert not is_message_gate_fusable(module, hidden_states, message)
        _hooked(module)
        for _ in range(2):
            assert not is_message_gate_fusable(module, hidden_states, message)
    assert [record.getMessage() for record in caplog.records if record.name == family.logger.name] == [
        "Inkling-2-Mini's message gates run eagerly where they have a forward or backward hook on the norm."
    ]


def test_a_reason_the_residuals_logged_still_logs_for_the_gates(module, monkeypatch, caplog):
    """Both dispatches share one record of logged fallbacks, keyed by message and reason."""
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setenv("HALO_ATTENTION_RESIDUAL_KERNELS", "1")
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual(
        SimpleNamespace(hidden_size=HIDDEN, loop_layer_index_start=2, loop_layer_index_end=6)
    )
    _hooked(residual)
    _hooked(module)
    hidden_states, message = _inputs()
    with caplog.at_level(logging.WARNING, logger=family.logger.name):
        assert not family.is_attention_residual_fusable(residual, hidden_states.unsqueeze(-2), message)
        assert not is_message_gate_fusable(module, hidden_states, message)
    assert [record.getMessage() for record in caplog.records if record.name == family.logger.name] == [
        "Inkling 2's attention residuals run as matmuls where they have a forward or backward hook on the norm.",
        "Inkling-2-Mini's message gates run eagerly where they have a forward or backward hook on the norm.",
    ]


def _eager_gate(hidden_states, message, down, forget, gain, eps):
    """The kernels' contract in torch: fp32 ``[..., hidden]``."""

    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)

    hidden_states, message = hidden_states.float(), message.float()
    gate = torch.cat([norm(hidden_states), norm(message)], dim=-1) @ down.float().T
    return (1 - torch.tanh(gate @ forget.float().T)) * hidden_states + torch.tanh(gate @ gain.float().T) * message


@pytest.fixture
def eager_kernels(monkeypatch):
    """The kernel entry point as its eager form, recording the eps of each call, with every call deemed servable."""
    calls = []

    def run(hidden_states, message, down, forget, gain, eps):
        calls.append(eps)
        return _eager_gate(hidden_states, message, down, forget, gain, eps)

    monkeypatch.setattr(family, "_gate_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "message_gate", run)
    return calls


def _outputs_and_grads(module, monkeypatch) -> dict[str, tuple]:
    """Output and input gradients with the knob off and on."""
    hidden_states, message = _inputs()
    runs = {}
    for mode in ("0", "1"):
        monkeypatch.setenv(KNOB, mode)
        leaves = [t.clone().requires_grad_() for t in (hidden_states, message)]
        out = module(*leaves)
        (out * torch.linspace(-1.0, 1.0, HIDDEN)).sum().backward()
        runs[mode] = (out.detach(), *(leaf.grad for leaf in leaves))
    return runs


def test_the_kernel_path_computes_the_eager_forward(fp32_module, eager_kernels, monkeypatch):
    runs = _outputs_and_grads(fp32_module, monkeypatch)
    assert eager_kernels == [EPS]
    for kernel_value, eager_value in zip(runs["1"], runs["0"], strict=True):
        torch.testing.assert_close(kernel_value, eager_value, rtol=1e-5, atol=1e-6)


def test_a_wrongly_wired_kernel_path_fails_the_comparison(fp32_module, eager_kernels, monkeypatch):
    monkeypatch.setattr(family, "message_gate", lambda h, m, d, f, g, eps: _eager_gate(h, m, d, g, f, eps))
    runs = _outputs_and_grads(fp32_module, monkeypatch)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(runs["1"][0], runs["0"][0], rtol=1e-5, atol=1e-6)


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])


def test_the_family_patches_register_the_warm_up_once(registered):
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(warm_message_gates) == 1


def _tiny(family_name: str = "inkling2_loop_text") -> torch.nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES[family_name])


def test_the_layouts_are_read_off_the_model():
    model = _tiny().to(torch.bfloat16)
    config = model.config.get_text_config()
    assert message_gate_layouts(model) == {
        (
            torch.device("cpu"),
            torch.float32,
            torch.float32,
            torch.bfloat16,
            torch.bfloat16,
            config.hidden_size,
            config.loop_gate_rank,
        )
    }


def test_fp32_masters_warm_the_bf16_the_model_loaded_in():
    """fp32 master weights keep the projections in fp32, which run eagerly, while FSDP2 computes all three in the dtype
    the model was loaded in, which the config records; a tiny model's config records none."""
    model = _tiny()
    assert message_gate_layouts(model) == set()
    model.config.dtype = torch.bfloat16
    assert {layout[3:5] for layout in message_gate_layouts(model)} == {(torch.bfloat16, torch.bfloat16)}


def test_the_release_pins_warm_only_the_bf16_cast():
    """Upstream builds the two gate projections in fp32 whatever the model's dtype, a mix the gates run eagerly. The
    warm-up compiles the all-bf16 layout FSDP2 casts them to in a bf16 run."""
    model = _tiny().to(torch.bfloat16)
    for module in model.modules():
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            module.forget_gate_proj.float()
            module.message_gate_proj.float()
    assert {layout[3:5] for layout in message_gate_layouts(model)} == {(torch.bfloat16, torch.bfloat16)}


def test_the_warm_up_runs_once_per_cuda_layout_and_only_with_the_knob_on(monkeypatch):
    model = _tiny().to(torch.bfloat16)
    real = message_gate_layouts(model)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(family, "warm_message_gate_kernels", lambda *arguments: calls.append(arguments))
    monkeypatch.setenv(KNOB, "1")
    warm_message_gates(model)
    assert calls == [], "a CPU layout was warmed"
    monkeypatch.setattr(family, "message_gate_layouts", lambda m: {(CUDA, *layout[1:]) for layout in real})
    warm_message_gates(model)
    assert sorted(calls, key=str) == sorted(((CUDA, *layout[1:]) for layout in real), key=str)
    calls.clear()
    monkeypatch.setenv(KNOB, "0")
    warm_message_gates(model)
    assert calls == [], "the knob off still warmed"


def test_a_model_without_gates_warms_nothing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(family, "warm_message_gate_kernels", lambda *arguments: pytest.fail("warmed"))
    assert message_gate_layouts(_tiny("inkling2_text")) == set()
    warm_message_gates(torch.nn.Linear(2, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
