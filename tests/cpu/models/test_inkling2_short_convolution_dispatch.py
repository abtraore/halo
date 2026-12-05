#!/usr/bin/env python
"""When Inkling 2's static and dynamic short convolutions run on their kernels and what the kernel path computes, with
the kernels replaced by an eager form: the knob, the modules and per-token weights that stay eager and the reason each
logs, the wiring of both Inkling 2 modeling modules' convolutions against upstream's forward on each document alone,
with a padding mask and on packed rows, and the load-time warm-up's registration and layouts. The kernels themselves
run in ``tests/gpu/kernels/test_short_convolution_kernels.py`` and
``tests/gpu/kernels/test_dynamic_short_convolution_kernels.py``."""

import contextlib
import logging
import os

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import (
    apply_inkling2_patches,
    dynamic_short_convolution_layouts,
    is_dynamic_short_convolution_fusable,
    is_short_convolution_fusable,
    short_convolution_layouts,
    uses_short_convolution_kernels,
    warm_short_convolutions,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_SHORT_CONVOLUTION_KERNELS"
CHANNELS, TOKENS, KERNEL_SIZE = 6, 11, 4
# A dynamic convolution's heads, each of 3 channels, and the width its per-token weights are projected from.
HEADS, INPUT_SIZE = 2, 5
CUDA = torch.device("cuda", 0)
MODELING = {"inkling2": inkling2_modeling, "inkling2_loop": inkling2_loop_modeling}
# Two packed documents, the second shorter than the taps, and the padding mask of a left-padded second row.
PACKED = (7, 2, 2)
PADDING = 3


@pytest.fixture(autouse=True)
def _installed():
    apply_inkling2_patches()


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _convolution(modeling=inkling2_loop_modeling, dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """A frozen static short convolution from ``modeling``, its taps drawn, with the position ids of one document per
    row set as the decoder layer sets them."""
    prefix = "Inkling2Loop" if modeling is inkling2_loop_modeling else "Inkling2"
    module = getattr(modeling, f"{prefix}ShortConvolution")(CHANNELS, KERNEL_SIZE, layer_idx=0, conv_idx=0)
    with torch.no_grad():
        module.conv1d.weight.normal_(0.0, 0.5, generator=torch.Generator().manual_seed(0))
    module = module.to(dtype).requires_grad_(False)
    module.document_positions = torch.arange(TOKENS).unsqueeze(0)
    return module


@pytest.fixture
def module() -> torch.nn.Module:
    return _convolution()


def _states(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(2, TOKENS, CHANNELS, generator=torch.Generator().manual_seed(1)).to(dtype)


def _reason(module, seq_idx=None) -> str | None:
    return family._convolution_unfusable_reason(module, _states(), None, seq_idx)


def test_the_knob_is_on_by_default_and_read_per_call(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert uses_short_convolution_kernels()
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_short_convolution_kernels() is expected


class _Sharded(torch.nn.Parameter):
    """Stands in for a DTensor parameter, which this host cannot build without a process group."""


def _sharded(module):
    module.conv1d.weight = _Sharded(module.conv1d.weight.detach(), requires_grad=False)


def _trained(module):
    module.conv1d.weight.requires_grad_(True)


def _biased(module):
    module.conv1d.bias = torch.nn.Parameter(torch.zeros(CHANNELS), requires_grad=False)


def _fp64(module):
    module.double()


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_sharded, "a weight that is not a plain tensor"),
        (_trained, "a trained weight"),
        (_biased, "a bias"),
        (_fp64, "a weight in torch.float64"),
        # Past every check of the module, to the call's own.
        (lambda module: None, "off CUDA"),
    ],
    ids=["dtensor", "trained", "bias", "fp64", "cpu"],
)
def test_every_unservable_module_names_its_reason(module, mutate, reason):
    mutate(module)
    assert reason in _reason(module)


@pytest.mark.parametrize("modeling", MODELING.values(), ids=MODELING.keys())
def test_a_trained_weight_stays_eager_without_grad_too(modeling):
    """So a reentrant checkpoint's forward, which runs without grad, convolves as its recompute does."""
    convolution = _convolution(modeling)
    _trained(convolution)
    with torch.no_grad():
        assert "a trained weight" in _reason(convolution)


def test_a_call_with_seq_idx_names_it(module):
    assert "seq_idx" in _reason(module, seq_idx=torch.zeros(1, TOKENS, dtype=torch.int32))


def test_a_servable_call_with_the_knob_off_stays_eager(module, monkeypatch):
    monkeypatch.setattr(family, "_convolution_unfusable_reason", lambda *_: None)
    monkeypatch.setenv(KNOB, "0")
    assert not is_short_convolution_fusable(module, _states())
    monkeypatch.setenv(KNOB, "1")
    assert is_short_convolution_fusable(module, _states())


def test_a_fallback_logs_its_reason_once_and_a_cpu_call_never(module, monkeypatch, caplog):
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    with caplog.at_level(logging.WARNING, logger=family.logger.name):
        assert not is_short_convolution_fusable(module, _states())
        _trained(module)
        for _ in range(2):
            assert not is_short_convolution_fusable(module, _states())
    assert [record.getMessage() for record in caplog.records if record.name == family.logger.name] == [
        "Inkling 2's static short convolutions run eagerly where they have a trained weight, whose gradient the "
        "kernels do not compute."
    ]


def _starts(positions: torch.Tensor) -> list[int]:
    """Where each document of a row of position ids starts: the row's first token, and each token at position 0."""
    return sorted({0, *(positions == 0).nonzero().flatten().tolist()})


def _documents_alone(states, weight, positions, keep=None) -> torch.Tensor:
    """The kernels' contract through upstream's forward: each document of each row convolved alone, the padding mask's
    zeros feeding no tap, in the states' dtype."""
    module = inkling2_modeling.Inkling2ShortConvolution(states.shape[-1], weight.shape[1], layer_idx=0, conv_idx=0)
    module.conv1d.weight = torch.nn.Parameter(weight.unsqueeze(1), requires_grad=False)
    positions = positions.expand(states.shape[:2])
    rows = []
    with knob("0"):
        for row in range(states.shape[0]):
            bounds = [*_starts(positions[row]), states.shape[1]]
            pieces = []
            for start, end in zip(bounds, bounds[1:], strict=False):
                mask = None if keep is None else keep[row : row + 1, start:end]
                pieces.append(module(states[row : row + 1, start:end], conv_mask=mask))
            rows.append(torch.cat(pieces, dim=1))
    return torch.cat(rows)


@pytest.fixture
def eager_kernels(monkeypatch):
    """The kernel entry point as its eager form, recording each call, with every call deemed servable."""
    calls = []

    def run(*arguments):
        calls.append(arguments)
        return _documents_alone(*arguments)

    monkeypatch.setattr(family, "_convolution_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "short_convolution", run)
    return calls


def _call(module, states: torch.Tensor, conv_mask, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Output and states gradient of one call, with the knob at ``mode``."""
    leaf = states.clone().requires_grad_()
    with knob(mode):
        out = module(leaf, conv_mask=conv_mask)
    (out.float() * torch.linspace(-1.0, 1.0, CHANNELS)).sum().backward()
    return out.detach(), leaf.grad


def _layout(name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The position ids and padding mask of each row: one document, a left-padded second row, or packed documents."""
    if name == "packed":
        positions = torch.cat([torch.arange(length) for length in PACKED]).unsqueeze(0)
        return positions, None
    positions = torch.arange(TOKENS).unsqueeze(0)
    if name == "padded":
        conv_mask = torch.ones(2, TOKENS, dtype=torch.long)
        conv_mask[1, :PADDING] = 0
        return positions, conv_mask
    return positions, None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("layout", ["one document", "padded", "packed"])
@pytest.mark.parametrize("modeling", MODELING.values(), ids=MODELING.keys())
def test_the_kernel_path_convolves_each_document_alone(modeling, layout, dtype, eager_kernels):
    """Bit for bit: the stand-in runs upstream's forward on each document it is handed, so the patch must hand it the
    states, upstream's taps, the layer's position ids and the padding mask. Where a row holds one document that is
    upstream's forward on the row, which the knob off runs too."""
    module = _convolution(modeling, dtype)
    positions, conv_mask = _layout(layout)
    module.document_positions = positions
    states = _states(dtype)
    if layout == "packed":
        states = states[:1]
    out, dstates = _call(module, states, conv_mask, "1")
    assert len(eager_kernels) == 1, f"{len(eager_kernels)} kernel calls"
    leaf = states.clone().requires_grad_()
    expected = _documents_alone(leaf, module.conv1d.weight.squeeze(1), positions, conv_mask)
    (expected.float() * torch.linspace(-1.0, 1.0, CHANNELS)).sum().backward()
    assert torch.equal(out, expected.detach()) and torch.equal(dstates, leaf.grad)
    if layout == "packed":
        whole = _documents_alone(states, module.conv1d.weight.squeeze(1), torch.arange(TOKENS).unsqueeze(0))
        assert not torch.equal(whole, out), "premise: the documents convolve differently as one"
    else:
        eager_out, eager_dstates = _call(module, states, conv_mask, "0")
        assert torch.equal(out, eager_out) and torch.equal(dstates, eager_dstates)
    if conv_mask is not None:
        unmasked = _documents_alone(states, module.conv1d.weight.squeeze(1), positions)
        assert not torch.equal(unmasked, out), "premise: the padding mask changes the output"


def _dynamic_convolution(modeling=inkling2_loop_modeling, dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """A dynamic short convolution from ``modeling``, its static taps drawn and frozen and its projection drawn, with
    the position ids of one document per row set as the decoder layer sets them."""
    prefix = "Inkling2Loop" if modeling is inkling2_loop_modeling else "Inkling2"
    convolution = getattr(modeling, f"{prefix}DynamicShortConvolution")
    module = convolution(CHANNELS, INPUT_SIZE, HEADS, KERNEL_SIZE, layer_idx=0, conv_idx=0)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        module.static_weight.normal_(0.0, 0.5, generator=generator)
        module.weight_proj.weight.normal_(0.0, 0.5, generator=generator)
    module = module.to(dtype)
    module.static_weight.requires_grad_(False)
    module.document_positions = torch.arange(TOKENS).unsqueeze(0)
    return module


def _dynamic_input(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(2, TOKENS, INPUT_SIZE, generator=torch.Generator().manual_seed(2)).to(dtype)


def _dynamic_reason(module, seq_idx=None) -> str | None:
    return family._dynamic_convolution_unfusable_reason(module, _states(), None, seq_idx)


def _sharded_static(module):
    module.static_weight = _Sharded(module.static_weight.detach(), requires_grad=False)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_sharded_static, "a weight that is not a plain tensor"),
        (lambda module: module.static_weight.requires_grad_(True), "a trained weight"),
        (lambda module: module.double(), "a weight in torch.float64"),
        # Past every check of the module, to the call's own.
        (lambda module: None, "off CUDA"),
    ],
    ids=["dtensor", "trained", "fp64", "cpu"],
)
def test_every_unservable_dynamic_module_names_its_reason(mutate, reason):
    module = _dynamic_convolution()
    mutate(module)
    assert reason in _dynamic_reason(module)


def test_a_dynamic_call_with_seq_idx_names_it():
    assert "seq_idx" in _dynamic_reason(_dynamic_convolution(), seq_idx=torch.zeros(1, TOKENS, dtype=torch.int32))


class _Subclass(torch.Tensor):
    """A tensor subclass in place of a DTensor."""


_NOT_PLAIN = "per-token weights that are not plain bf16, fp16 or fp32 tensors"


@pytest.mark.parametrize(
    ("weights", "reason"),
    [
        (torch.zeros(2, TOKENS, HEADS * KERNEL_SIZE), None),
        (torch.zeros(2, TOKENS + 1, HEADS * KERNEL_SIZE), family._EXPECTED_FALLBACK),
        (torch.zeros(2, TOKENS, HEADS * KERNEL_SIZE).as_subclass(_Subclass), _NOT_PLAIN),
        (torch.zeros(2, TOKENS, HEADS * KERNEL_SIZE, dtype=torch.float64), _NOT_PLAIN),
        (torch.zeros(2, TOKENS, HEADS * KERNEL_SIZE, device="meta"), family._EXPECTED_FALLBACK),
    ],
    ids=["served", "other tokens", "subclass", "fp64", "other device"],
)
def test_the_per_token_weights_are_checked_once_projected(weights, reason):
    assert family._dynamic_weights_unfusable_reason(_dynamic_convolution(), _states(), weights) == reason


def test_a_servable_dynamic_call_with_the_knob_off_stays_eager(monkeypatch):
    module = _dynamic_convolution()
    monkeypatch.setattr(family, "_dynamic_convolution_unfusable_reason", lambda *_: None)
    monkeypatch.setenv(KNOB, "0")
    assert not is_dynamic_short_convolution_fusable(module, _states())
    monkeypatch.setenv(KNOB, "1")
    assert is_dynamic_short_convolution_fusable(module, _states())


def test_a_dynamic_fallback_logs_its_reason_once_and_a_cpu_call_never(monkeypatch, caplog):
    module = _dynamic_convolution()
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    with caplog.at_level(logging.WARNING, logger=family.logger.name):
        assert not is_dynamic_short_convolution_fusable(module, _states())
        module.static_weight.requires_grad_(True)
        for _ in range(2):
            assert not is_dynamic_short_convolution_fusable(module, _states())
    assert [record.getMessage() for record in caplog.records if record.name == family.logger.name] == [
        "Inkling 2's dynamic short convolutions run eagerly where they have a trained weight, whose gradient the "
        "kernels do not compute."
    ]


def _dynamic_documents_alone(states, dynamic_weights, static_weight, positions, keep=None) -> torch.Tensor:
    """The dynamic kernels' contract through upstream's forward: each document of each row convolved alone with the
    per-token weights handed in, the padding mask's zeros feeding no tap, in the states' dtype."""
    heads = dynamic_weights.shape[-1] // static_weight.shape[0]
    module = inkling2_modeling.Inkling2DynamicShortConvolution(
        states.shape[-1], 1, heads, static_weight.shape[0], layer_idx=0, conv_idx=0
    )
    module.static_weight = torch.nn.Parameter(static_weight, requires_grad=False)
    module.weight_proj = torch.nn.Identity()
    positions = positions.expand(states.shape[:2])
    rows = []
    with knob("0"):
        for row in range(states.shape[0]):
            bounds = [*_starts(positions[row]), states.shape[1]]
            pieces = []
            for start, end in zip(bounds, bounds[1:], strict=False):
                piece = (slice(row, row + 1), slice(start, end))
                mask = None if keep is None else keep[piece]
                pieces.append(module(states[piece], dynamic_weights[piece], conv_mask=mask))
            rows.append(torch.cat(pieces, dim=1))
    return torch.cat(rows)


def _dynamic_call(module, states, dynamic_input, conv_mask, mode: str) -> dict:
    """Output and gradients of one call, with the knob at ``mode``: the states', the projection input's and the
    projection weight's."""
    leaf, dynamic_leaf = states.clone().requires_grad_(), dynamic_input.clone().requires_grad_()
    module.weight_proj.weight.grad = None
    with knob(mode):
        out = module(leaf, dynamic_leaf, conv_mask=conv_mask)
    (out.float() * torch.linspace(-1.0, 1.0, CHANNELS)).sum().backward()
    return {
        "out": out.detach(),
        "dstates": leaf.grad,
        "dinput": dynamic_leaf.grad,
        "dproj": module.weight_proj.weight.grad,
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("layout", ["one document", "padded", "packed"])
@pytest.mark.parametrize("modeling", MODELING.values(), ids=MODELING.keys())
def test_the_dynamic_kernel_path_convolves_each_document_alone(modeling, layout, dtype, monkeypatch):
    """Bit for bit: the stand-in runs upstream's forward on each document it is handed, so the patch must hand it the
    states, the module's own projection of the call's input, the static taps, the layer's position ids and the
    padding mask. Where a row holds one document that is upstream's forward on the row, which the knob off runs too."""
    calls = []

    def run(*arguments):
        calls.append(arguments)
        return _dynamic_documents_alone(*arguments)

    monkeypatch.setattr(family, "_dynamic_convolution_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "dynamic_short_convolution", run)
    module = _dynamic_convolution(modeling, dtype)
    positions, conv_mask = _layout(layout)
    module.document_positions = positions
    states, dynamic_input = _states(dtype), _dynamic_input(dtype)
    if layout == "packed":
        states, dynamic_input = states[:1], dynamic_input[:1]
    got = _dynamic_call(module, states, dynamic_input, conv_mask, "1")
    assert len(calls) == 1, f"{len(calls)} kernel calls"
    leaf, dynamic_leaf = states.clone().requires_grad_(), dynamic_input.clone().requires_grad_()
    module.weight_proj.weight.grad = None
    expected = _dynamic_documents_alone(
        leaf, module.weight_proj(dynamic_leaf), module.static_weight, positions, conv_mask
    )
    (expected.float() * torch.linspace(-1.0, 1.0, CHANNELS)).sum().backward()
    want = {
        "out": expected.detach(),
        "dstates": leaf.grad,
        "dinput": dynamic_leaf.grad,
        "dproj": module.weight_proj.weight.grad,
    }
    assert all(torch.equal(got[name], value) for name, value in want.items()), (
        "the patch handed the stand-in other operands"
    )
    if layout == "packed":
        weights = module.weight_proj(dynamic_input)
        whole = _dynamic_documents_alone(states, weights, module.static_weight, torch.arange(TOKENS).unsqueeze(0))
        assert not torch.equal(whole, got["out"]), "premise: the documents convolve differently as one"
    else:
        eager = _dynamic_call(module, states, dynamic_input, conv_mask, "0")
        assert all(torch.equal(got[name], value) for name, value in eager.items()), "the knob off differs"


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])


def test_the_family_patches_register_the_warm_up_once(registered):
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(warm_short_convolutions) == 1


def _tiny(family_name: str = "inkling2_loop_text") -> torch.nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES[family_name])


@pytest.mark.parametrize("family_name", ["inkling2_text", "inkling2_loop_text"])
def test_the_layouts_are_read_off_the_model(family_name):
    model = _tiny(family_name).to(torch.bfloat16)
    convolutions = [module for module in model.modules() if isinstance(module, family._SHORT_CONVOLUTIONS)]
    assert convolutions, "premise: the model has static short convolutions"
    sizes = {module.conv_kernel_size for module in convolutions}
    cpu, bf16 = torch.device("cpu"), torch.bfloat16
    assert short_convolution_layouts(model) == {(cpu, bf16, bf16, size) for size in sizes}


@pytest.mark.parametrize("family_name", ["inkling2_text", "inkling2_loop_text"])
def test_the_dynamic_layouts_are_read_off_the_model(family_name):
    model = _tiny(family_name).to(torch.bfloat16)
    convolutions = [module for module in model.modules() if isinstance(module, family._DYNAMIC_SHORT_CONVOLUTIONS)]
    assert convolutions, "premise: the model has dynamic short convolutions"
    sizes = {module.conv_kernel_size for module in convolutions}
    cpu, bf16 = torch.device("cpu"), torch.bfloat16
    assert dynamic_short_convolution_layouts(model) == {(cpu, bf16, bf16, bf16, size) for size in sizes}


def test_fp32_masters_warm_the_bf16_the_model_was_loaded_in():
    """fp32 master weights keep the taps in fp32, while FSDP2 computes the states, and casts the taps, in the dtype the
    model was loaded in, which the config records; a tiny model's config records none."""
    model = _tiny()
    fp32, bf16 = torch.float32, torch.bfloat16
    assert {layout[1:3] for layout in short_convolution_layouts(model)} == {(fp32, fp32)}
    model.config.dtype = bf16
    assert {layout[1:3] for layout in short_convolution_layouts(model)} == {
        (fp32, fp32),
        (fp32, bf16),
        (bf16, fp32),
        (bf16, bf16),
    }
    # The per-token weights come in the states' dtype, whatever the projection's weight is stored in.
    assert {layout[1:4] for layout in dynamic_short_convolution_layouts(model)} == {
        (fp32, fp32, fp32),
        (fp32, fp32, bf16),
        (bf16, bf16, fp32),
        (bf16, bf16, bf16),
    }


def test_a_weight_kept_in_fp32_warms_its_own_dtype():
    """Loading a bf16 model keeps the static convolutions' weights in fp32 (upstream's ``_keep_in_fp32_modules_strict``),
    and without FSDP2 they reach the kernels in fp32 beside bf16 states. Upstream's list leaves the dynamic
    convolutions in the model's dtype, and the warm-up reads each static weight's stored dtype rather than that list:
    one kept in fp32 warms fp32 beside per-token weights in the states' dtype."""
    model = _tiny().to(torch.bfloat16)
    for module in model.modules():
        if isinstance(module, family._SHORT_CONVOLUTIONS):
            module.conv1d.float()
        elif isinstance(module, family._DYNAMIC_SHORT_CONVOLUTIONS):
            module.static_weight.data = module.static_weight.data.float()
    fp32, bf16 = torch.float32, torch.bfloat16
    assert {layout[1:3] for layout in short_convolution_layouts(model)} == {(bf16, fp32), (bf16, bf16)}
    assert {layout[1:4] for layout in dynamic_short_convolution_layouts(model)} == {
        (bf16, bf16, fp32),
        (bf16, bf16, bf16),
    }


def test_the_warm_up_runs_once_per_cuda_layout_and_only_with_the_knob_on(monkeypatch):
    model = _tiny().to(torch.bfloat16)
    real = {"static": short_convolution_layouts(model), "dynamic": dynamic_short_convolution_layouts(model)}
    assert real["dynamic"], "premise: the model has dynamic short convolutions"
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for kind, warm in (
        ("static", "warm_short_convolution_kernels"),
        ("dynamic", "warm_dynamic_short_convolution_kernels"),
    ):
        monkeypatch.setattr(family, warm, lambda *arguments, kind=kind: calls.append((kind, *arguments)))
    monkeypatch.setenv(KNOB, "1")
    warm_short_convolutions(model)
    assert calls == [], "a CPU layout was warmed"
    on_cuda = {kind: {(CUDA, *layout[1:]) for layout in layouts} for kind, layouts in real.items()}
    # A dynamic convolution of 5 taps runs eagerly, and the entry point would refuse it, so nothing warms it.
    five_taps = {(*layout[:-1], 5) for layout in on_cuda["dynamic"]}
    monkeypatch.setattr(family, "short_convolution_layouts", lambda m: on_cuda["static"])
    monkeypatch.setattr(family, "dynamic_short_convolution_layouts", lambda m: on_cuda["dynamic"] | five_taps)
    warm_short_convolutions(model)
    expected = [(kind, *layout) for kind, layouts in on_cuda.items() for layout in layouts]
    assert sorted(calls, key=str) == sorted(expected, key=str)
    calls.clear()
    monkeypatch.setenv(KNOB, "0")
    warm_short_convolutions(model)
    assert calls == [], "the knob off still warmed"


def test_a_model_without_convolutions_warms_nothing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(family, "warm_short_convolution_kernels", lambda *arguments: pytest.fail("warmed"))
    monkeypatch.setattr(family, "warm_dynamic_short_convolution_kernels", lambda *arguments: pytest.fail("warmed"))
    linear = torch.nn.Linear(2, 2)
    assert short_convolution_layouts(linear) == set() and dynamic_short_convolution_layouts(linear) == set()
    warm_short_convolutions(linear)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
