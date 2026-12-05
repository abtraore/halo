#!/usr/bin/env python
"""When Inkling 2's L2 clips run on their kernels and what the kernel path computes, with the kernels replaced by an
eager form: the knob, the modules that stay eager and the reason each logs, the wiring of each clip class of both
Inkling 2 modeling modules against its eager forward, and the load-time warm-up's registration and layouts. The kernels
themselves run in ``tests/gpu/kernels/test_l2_clip_kernels.py``."""

import logging
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import (
    apply_inkling2_patches,
    is_l2_clip_fusable,
    l2_clip_layouts,
    uses_l2_clip_kernels,
    warm_l2_clips,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_L2_CLIP_KERNELS"
HEADS, WIDTH, TOKENS = 4, 8, 9
THRESHOLD = 2.0
CUDA = torch.device("cuda", 0)
# A log scale past which most of ``TOKENS`` positions grow, off the release's alpha and floor.
ALPHA, FLOOR = 0.3, 4
MODELING = {"inkling2": inkling2_modeling, "inkling2_loop": inkling2_loop_modeling}


@pytest.fixture(autouse=True)
def _installed():
    apply_inkling2_patches()


def _clip(modeling, kind: str) -> torch.nn.Module:
    """A frozen clip of ``kind`` (``key``, ``scaled`` or ``log-scaled``) from ``modeling``, its scale drawn."""
    prefix = "Inkling2Loop" if modeling is inkling2_loop_modeling else "Inkling2"
    if kind == "key":
        module = getattr(modeling, f"{prefix}L2Clip")(THRESHOLD)
    elif kind == "scaled":
        module = getattr(modeling, f"{prefix}ScaledL2Clip")(HEADS, WIDTH, THRESHOLD)
    else:
        config = SimpleNamespace(log_scaling_alpha=ALPHA, log_scaling_n_floor=FLOOR)
        module = getattr(modeling, f"{prefix}LogScaledL2Clip")(config, HEADS, WIDTH, THRESHOLD)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in module.parameters():
            param.uniform_(0.5, 1.5, generator=generator)
    return module.requires_grad_(False)


@pytest.fixture
def module() -> torch.nn.Module:
    return _clip(inkling2_loop_modeling, "log-scaled")


def _inputs(dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """States whose rows mostly clip at ``THRESHOLD``, and the position ids of two packed documents."""
    generator = torch.Generator().manual_seed(1)
    states = torch.randn(2, TOKENS, HEADS, WIDTH, generator=generator)
    return states.to(dtype), (torch.arange(TOKENS) % 7).unsqueeze(0)


def _reason(module) -> str | None:
    return family._clip_unfusable_reason(module, *_inputs())


def test_the_knob_is_on_by_default_and_read_per_call(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert uses_l2_clip_kernels()
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_l2_clip_kernels() is expected


class _OwnClip(inkling2_loop_modeling.Inkling2LoopL2Clip):
    pass


class _Sharded(torch.nn.Parameter):
    """Stands in for a DTensor parameter, which this host cannot build without a process group."""


def _hooked(module):
    module.l2_clip.register_forward_hook(lambda *_: None)


def _prehooked(module):
    module.log_scale.register_forward_pre_hook(lambda *_: None)


def _backward_hooked(module):
    module.log_scale.register_full_backward_hook(lambda *_: None)


def _own_clip(module):
    module.l2_clip.__class__ = _OwnClip


def _own_log_scale(module):
    module.log_scale = torch.nn.Identity()


def _sharded(module):
    module.scale = _Sharded(module.scale.detach(), requires_grad=False)


def _trained(module):
    module.scale.requires_grad_(True)


def _fp64(module):
    module.double()


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (_hooked, "a forward or backward hook on the clip or the log scale"),
        (_prehooked, "a forward or backward hook on the clip or the log scale"),
        (_backward_hooked, "a forward or backward hook on the clip or the log scale"),
        (_own_clip, "the _OwnClip and Inkling2LoopLogScale in place of the release's clip and log scale"),
        (_own_log_scale, "the Inkling2LoopL2Clip and Identity in place of the release's clip and log scale"),
        (_sharded, "a scale that is not a plain tensor"),
        (_trained, "a trained scale"),
        (_fp64, "a scale in torch.float64"),
        # Past every check of the module, to the call's own.
        (lambda module: None, "off CUDA"),
    ],
    ids=["hook", "pre-hook", "backward-hook", "own-clip", "own-log-scale", "dtensor", "trained", "fp64", "cpu"],
)
def test_every_unservable_module_names_its_reason(module, mutate, reason):
    mutate(module)
    assert reason in _reason(module)


@pytest.mark.parametrize("modeling", MODELING.values(), ids=MODELING.keys())
def test_both_scaled_clips_name_a_trained_scale(modeling):
    for kind in ("scaled", "log-scaled"):
        clip = _clip(modeling, kind)
        clip.scale.requires_grad_(True)
        assert "a trained scale" in _reason(clip), kind


def test_a_log_scaled_clip_without_position_ids_runs_upstreams_forward(module):
    """Which raises, as the scaled clip, which takes no position, does not."""
    states, _ = _inputs()
    assert family._clip_unfusable_reason(module, states, None) == family._EXPECTED_FALLBACK


def test_a_servable_call_with_the_knob_off_stays_eager(module, monkeypatch):
    monkeypatch.setattr(family, "_clip_unfusable_reason", lambda *_: None)
    states, position_ids = _inputs()
    monkeypatch.setenv(KNOB, "0")
    assert not is_l2_clip_fusable(module, states, position_ids)
    monkeypatch.setenv(KNOB, "1")
    assert is_l2_clip_fusable(module, states, position_ids)


def test_a_fallback_logs_its_reason_once_and_a_cpu_call_never(module, monkeypatch, caplog):
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setattr(family, "_warned_fallbacks", set())
    states, position_ids = _inputs()
    with caplog.at_level(logging.WARNING, logger=family.logger.name):
        assert not is_l2_clip_fusable(module, states, position_ids)
        _trained(module)
        for _ in range(2):
            assert not is_l2_clip_fusable(module, states, position_ids)
    assert [record.getMessage() for record in caplog.records if record.name == family.logger.name] == [
        "Inkling 2's L2 clips run eagerly where they have a trained scale, whose gradient the kernels do not compute."
    ]


def _eager_clip(states, threshold, scale=None, token_scales=None):
    """The kernels' contract in torch: the clip in fp32, rounded to the states' dtype, then each token's scale in fp32,
    rounded again."""
    dtype = states.dtype
    scaled = states.float() * scale.float() if scale is not None else states.float()
    norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    out = (scaled * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(dtype)
    if token_scales is not None:
        out = (out.float() * token_scales.float()[..., None, None]).to(dtype)
    return out


@pytest.fixture
def eager_kernels(monkeypatch):
    """The kernel entry point as its eager form, recording each call, with every call deemed servable."""
    calls = []

    def run(*arguments):
        calls.append(arguments)
        return _eager_clip(*arguments)

    monkeypatch.setattr(family, "_clip_unfusable_reason", lambda *_: None)
    monkeypatch.setattr(family, "l2_clip", run)
    return calls


def _outputs_and_grads(module, monkeypatch, dtype: torch.dtype) -> dict[str, tuple]:
    """Output and states gradient with the knob off and on."""
    states, position_ids = _inputs(dtype)
    runs = {}
    for mode in ("0", "1"):
        monkeypatch.setenv(KNOB, mode)
        leaf = states.clone().requires_grad_()
        out = module(leaf) if isinstance(module, family._L2_CLIPS) else module(leaf, position_ids)
        (out.float() * torch.linspace(-1.0, 1.0, WIDTH)).sum().backward()
        runs[mode] = (out.detach(), leaf.grad)
    return runs


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("kind", ["key", "scaled", "log-scaled"])
@pytest.mark.parametrize("modeling", MODELING.values(), ids=MODELING.keys())
def test_the_kernel_path_computes_the_eager_forward(modeling, kind, dtype, eager_kernels, monkeypatch):
    """Bit for bit: the stand-in runs upstream's operations, so the patch must hand it upstream's threshold, scale and
    log scale, the last past ``FLOOR`` positions where it is not 1."""
    clip = _clip(modeling, kind).to(dtype)
    runs = _outputs_and_grads(clip, monkeypatch, dtype)
    assert len(eager_kernels) == 1, f"{len(eager_kernels)} kernel calls"
    for kernel_value, eager_value in zip(runs["1"], runs["0"], strict=True):
        assert torch.equal(kernel_value, eager_value)


def test_a_wrongly_wired_kernel_path_fails_the_comparison(module, eager_kernels, monkeypatch):
    monkeypatch.setattr(family, "_log_scales", lambda log_scale, position_ids: torch.ones(position_ids.shape))
    runs = _outputs_and_grads(module, monkeypatch, torch.float32)
    assert not torch.equal(runs["1"][0], runs["0"][0])


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])


def test_the_family_patches_register_the_warm_up_once(registered):
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert kernel_warmups._warmups.count(warm_l2_clips) == 1


def _tiny(family_name: str = "inkling2_loop_text") -> torch.nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES[family_name])


@pytest.mark.parametrize("family_name", ["inkling2_text", "inkling2_loop_text"])
def test_the_layouts_are_read_off_the_model(family_name):
    """The queries' and relative states' clips, scaled on the sliding layers and log-scaled on the others, the keys'
    clip, and a log-scaled clip's own clip, which a trained scale sends fp32 states without a scale."""
    model = _tiny(family_name).to(torch.bfloat16)
    config = model.config.get_text_config()
    assert config.head_dim == config.swa_head_dim, "premise: one head width"
    assert set(config.layer_types) == {"hybrid", "hybrid_sliding"}, "premise: both kinds of layer"
    cpu, bf16 = torch.device("cpu"), torch.bfloat16
    assert l2_clip_layouts(model) == {
        (cpu, bf16, bf16, config.head_dim, False),
        (cpu, bf16, bf16, config.head_dim, True),
        (cpu, bf16, bf16, config.d_rel, False),
        (cpu, bf16, bf16, config.d_rel, True),
        (cpu, bf16, None, config.head_dim, False),
        (cpu, torch.float32, None, config.head_dim, False),
        (cpu, torch.float32, None, config.d_rel, False),
    }


def test_fp32_masters_warm_the_bf16_the_model_was_loaded_in():
    """fp32 master weights keep the scales in fp32, while FSDP2 computes the states, and casts the scales, in the dtype
    the model was loaded in, which the config records; a tiny model's config records none."""
    model = _tiny()
    fp32, bf16 = torch.float32, torch.bfloat16
    assert {layout[1:3] for layout in l2_clip_layouts(model)} == {(fp32, fp32), (fp32, None)}
    model.config.dtype = bf16
    assert {layout[1:3] for layout in l2_clip_layouts(model)} == {
        (fp32, fp32),
        (fp32, bf16),
        (bf16, fp32),
        (bf16, bf16),
        (fp32, None),
        (bf16, None),
    }


def test_the_warm_up_runs_once_per_cuda_layout_and_only_with_the_knob_on(monkeypatch):
    model = _tiny().to(torch.bfloat16)
    real = l2_clip_layouts(model)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(family, "warm_l2_clip_kernels", lambda *arguments: calls.append(arguments))
    monkeypatch.setenv(KNOB, "1")
    warm_l2_clips(model)
    assert calls == [], "a CPU layout was warmed"
    monkeypatch.setattr(family, "l2_clip_layouts", lambda m: {(CUDA, *layout[1:]) for layout in real})
    warm_l2_clips(model)
    assert sorted(calls, key=str) == sorted(((CUDA, *layout[1:]) for layout in real), key=str)
    calls.clear()
    monkeypatch.setenv(KNOB, "0")
    warm_l2_clips(model)
    assert calls == [], "the knob off still warmed"


def test_a_model_without_clips_warms_nothing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(family, "warm_l2_clip_kernels", lambda *arguments: pytest.fail("warmed"))
    linear = torch.nn.Linear(2, 2)
    assert l2_clip_layouts(linear) == set()
    warm_l2_clips(linear)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
