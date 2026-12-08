"""Inkling 2's weightless norm patch: torch's fused ``rms_norm`` without a weight, at the norm's own epsilon, on both
modeling modules' copies of the release's class, and within the rounding of the release's fp32 chain."""

import importlib.util

import pytest
import torch
import torch.nn.functional as F
from transformers.models.inkling2.modeling_inkling2 import Inkling2UnweightedRMSNorm
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopUnweightedRMSNorm

from halo.models.families.inkling2 import _weightless_norm_forward, apply_inkling2_patches

NORMS = (Inkling2UnweightedRMSNorm, Inkling2LoopUnweightedRMSNorm)
# Off the release's 1e-6, so a path that drops the norm's own eps shows.
EPS = 1e-2


def _upstream_forward(cls):
    """The forward transformers ships, off a second execution of its module: the patch replaces the imported class's
    forward process-wide, so an earlier test in the session may have installed it."""
    spec = importlib.util.find_spec(cls.__module__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return getattr(pristine, cls.__name__).forward


UPSTREAM_FORWARDS = {cls: _upstream_forward(cls) for cls in NORMS}


def _hidden(dtype: torch.dtype) -> torch.Tensor:
    # Small enough per row that the epsilon moves the result.
    return (0.05 * torch.randn((2, 7, 64), generator=torch.Generator().manual_seed(0))).to(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
@pytest.mark.parametrize("cls", NORMS, ids=lambda cls: cls.__name__)
def test_the_patch_is_torchs_rms_norm_at_the_norms_epsilon(cls, dtype):
    hidden = _hidden(dtype)
    actual = _weightless_norm_forward(cls(eps=EPS), hidden)
    assert actual.dtype == dtype
    assert torch.equal(actual, F.rms_norm(hidden, (hidden.shape[-1],), eps=EPS))
    assert not torch.allclose(actual, F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6))
    torch.testing.assert_close(actual, UPSTREAM_FORWARDS[cls](cls(eps=EPS), hidden))


@pytest.mark.parametrize("cls", NORMS, ids=lambda cls: cls.__name__)
def test_apply_installs_the_patch(cls):
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert cls.forward is _weightless_norm_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
