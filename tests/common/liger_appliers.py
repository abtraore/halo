"""The Liger applier a model type resolves to, as the toolkit's dispatch resolves one, and a spec's norm class built
the way its modeling code builds it."""

import inspect

from torch import nn

from halo.model_loading.liger.dispatch import _resolve_applier


def liger_applier(model_type: str):
    """The Liger applier claiming ``model_type``, toolkit first, or None."""
    return _resolve_applier(model_type, None)[1]


def build_norm(cls: type, hidden: int, eps: float) -> nn.Module:
    """``cls(hidden, eps)``, or ``cls(eps=eps)`` for a weightless class, whose constructor takes no size and opens on
    the epsilon."""
    if next(iter(inspect.signature(cls).parameters), None) == "eps":
        return cls(eps=eps)
    return cls(hidden, eps)
