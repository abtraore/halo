"""Triton kernels for Inkling 2's static short convolution, ``(conv(x) + x) / sqrt(K + 1)`` per channel over its last
``K`` tokens, fp32 inside and the states' dtype outside: one launch forward and one backward, which returns the states'
gradient. The taps sum in the order of the causal convolution kernel upstream calls, and stop at their token's document
start, so a packed row convolves each document alone. A program owns a tile of tokens and channels and takes no atomic,
so a run is repeatable."""

from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.lowp.fake_quant_triton import mul_rn

# A tile of tokens by channels per program, on 4 warps.
_BLOCK_TOKENS = 32
_BLOCK_CHANNELS = 128


@triton.jit
def _reach(positions_ptr, at, in_row, lag: tl.constexpr):
    """Where the tap ``lag`` tokens back from each token of ``at`` reads a token of its row and document: the position,
    which restarts at each document start, is at least ``lag``. A token's own tap always reads it, as on the eager
    path, whatever its position."""
    if lag == 0:
        reach = in_row
    else:
        positions = tl.load(positions_ptr + at, mask=in_row, other=0)
        reach = in_row & (at >= lag) & (positions >= lag)
    return reach


# Triton specializes ``channels`` on its divisibility by 16, where each thread moves 16 bytes at a time along a row.
# The token count and the positions' row stride stay unspecialized, so a call's length never picks a variant.
@triton.jit(do_not_specialize=["tokens", "positions_stride"])
def _fwd_kernel(
    states_ptr, weight_ptr, keep_ptr, positions_ptr, out_ptr, tokens, channels, positions_stride, scale,
    KERNEL: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr, MASKED: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_t = t < tokens
    in_c = c < channels
    states_ptr += row * tokens * channels
    positions_ptr += row * positions_stride
    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    # The oldest token's tap first, each in one rounding, as upstream's kernel sums them.
    for tap in tl.static_range(KERNEL):
        lag = KERNEL - 1 - tap
        reach = _reach(positions_ptr, t, in_t, lag)
        sources = states_ptr + (t - lag)[:, None] * channels + c[None, :]
        source = tl.load(sources, mask=reach[:, None] & in_c[None, :], other=0.0).to(tl.float32)
        if MASKED:
            keep = tl.load(keep_ptr + row * tokens + t - lag, mask=reach, other=0.0)
            source = source * keep[:, None]
        weight = tl.load(weight_ptr + c * KERNEL + tap, mask=in_c, other=0.0).to(tl.float32)
        acc = tl.fma(weight[None, :], source, acc)
    cells = t[:, None] * channels + c[None, :]
    tile = in_t[:, None] & in_c[None, :]
    residual = tl.load(states_ptr + cells, mask=tile, other=0.0).to(tl.float32)
    out = (acc + residual) * scale
    tl.store(out_ptr + row * tokens * channels + cells, out.to(out_ptr.dtype.element_ty), mask=tile)


@triton.jit(do_not_specialize=["tokens", "positions_stride"])
def _bwd_kernel(
    grad_ptr, weight_ptr, keep_ptr, positions_ptr, dstates_ptr, tokens, channels, positions_stride, scale,
    KERNEL: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr, MASKED: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_t = t < tokens
    in_c = c < channels
    grad_ptr += row * tokens * channels
    positions_ptr += row * positions_stride
    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    # Each token's gradient through the taps that read it, from the output ``lag`` tokens later: its own output's tap
    # first, each in one rounding, as upstream's backward kernel sums them.
    for lag in tl.static_range(KERNEL):
        target = t + lag
        reach = _reach(positions_ptr, target, target < tokens, lag)
        grads = grad_ptr + target[:, None] * channels + c[None, :]
        grad = tl.load(grads, mask=reach[:, None] & in_c[None, :], other=0.0).to(tl.float32) * scale
        weight = tl.load(weight_ptr + c * KERNEL + KERNEL - 1 - lag, mask=in_c, other=0.0).to(tl.float32)
        acc = tl.fma(weight[None, :], grad, acc)
    if MASKED:
        keep = tl.load(keep_ptr + row * tokens + t, mask=in_t, other=0.0)
        acc = mul_rn(acc, keep[:, None])
    cells = t[:, None] * channels + c[None, :]
    tile = in_t[:, None] & in_c[None, :]
    residual = mul_rn(tl.load(grad_ptr + cells, mask=tile, other=0.0).to(tl.float32), scale)
    dstates = (residual + acc).to(dstates_ptr.dtype.element_ty)
    tl.store(dstates_ptr + row * tokens * channels + cells, dstates, mask=tile)


@functools.cache
def _reciprocal_root(n: int) -> float:
    """``1 / sqrt(n)`` as torch's CUDA division by the Python number ``sqrt(n)`` multiplies by: the reciprocal in
    double precision, rounded once to fp32."""
    return torch.tensor(1.0 / math.sqrt(n), dtype=torch.float32).item()


def _aligned(x: torch.Tensor) -> torch.Tensor:
    """``x`` where it is contiguous and starts 16-byte aligned, the layout the warm-up compiles the kernels for, else a
    contiguous copy, which a fresh allocation aligns."""
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    return x


def _launch(states: torch.Tensor, weight: torch.Tensor, keep) -> tuple[tuple[int, int, int], dict]:
    """The grid and the compile options for ``states`` of ``[batch, tokens, channels]``."""
    batch, tokens, channels = states.shape
    grid = (triton.cdiv(tokens, _BLOCK_TOKENS), triton.cdiv(channels, _BLOCK_CHANNELS), batch)
    options = {
        "KERNEL": weight.shape[1],
        "BLOCK_T": _BLOCK_TOKENS,
        "BLOCK_C": _BLOCK_CHANNELS,
        "MASKED": keep is not None,
        # The taps' explicit FMAs are the fused operations of upstream's kernel; every other product rounds before its
        # sum, as in torch's kernels. The ptxas 12.9 that Triton 3.6's pip wheel bundles for Blackwell still fuses a
        # packed fp32 multiply into the add that reads it (the image's CUDA 13.2 ptxas did not), so each product the
        # backward adds goes through ``mul_rn``'s explicit PTX, which neither fuses.
        "enable_fp_fusion": False,
    }
    return grid, options


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, weight, positions, keep) -> torch.Tensor:
        states = _aligned(states)
        _, tokens, channels = states.shape
        positions_stride = positions.stride(0) if positions.shape[0] > 1 else 0
        scale = _reciprocal_root(weight.shape[1] + 1)
        out = torch.empty_like(states)
        grid, options = _launch(states, weight, keep)
        _fwd_kernel[grid](states, weight, keep, positions, out, tokens, channels, positions_stride, scale, **options)
        ctx.save_for_backward(weight, positions, keep)
        ctx.arguments = (states.shape, states.dtype, positions_stride, scale)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        weight, positions, keep = ctx.saved_tensors
        shape, dtype, positions_stride, scale = ctx.arguments
        grad = _aligned(grad_out)
        dstates = torch.empty(shape, dtype=dtype, device=grad.device)
        grid, options = _launch(grad, weight, keep)
        _bwd_kernel[grid](
            grad, weight, keep, positions, dstates, shape[1], shape[2], positions_stride, scale, **options
        )
        return dstates, None, None, None


def short_convolution(
    states: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    keep: torch.Tensor | None = None,
) -> torch.Tensor:
    """``(conv(x) + x) / sqrt(K + 1)`` of the ``[batch, tokens, channels]`` ``states`` in fp32, each channel over the
    ``K`` taps of its row of the frozen ``[channels, K]`` ``weight`` (the oldest token's first), returned in the
    states' dtype: Inkling 2's static short convolution. The tap ``lag`` tokens back reads only where the token's
    position in ``positions`` (``[batch, tokens]`` or ``[1, tokens]``) is at least ``lag``, so each document of a
    packed row convolves alone. Tokens where ``keep`` (``[batch, tokens]``, 0 or 1) is 0 feed no tap and keep their
    residual, upstream's padding mask. The gradient reaches the states in their own dtype. On CUDA."""
    if weight.requires_grad:
        raise ValueError("the kernels leave the weight without a gradient; run the eager convolution to train it")
    weight = _aligned(weight.detach())
    positions = _aligned(positions.to(torch.int64))
    if keep is not None:
        keep = _aligned(keep.to(torch.float32).expand(states.shape[:2]))
    return _ShortConvolution.apply(states, weight, positions, keep)


def warm_short_convolution_kernels(
    device: torch.device, states_dtype: torch.dtype, weight_dtype: torch.dtype, kernel_size: int
) -> None:
    """Compile the forward and backward that convolutions of ``kernel_size`` taps run on states in ``states_dtype``
    with a weight in ``weight_dtype``, with a padding mask and without, at a width that is a multiple of 16 and at one
    that is not. Every call of more than one channel runs one of the variants this compiles: the kernels take any
    batch, token and channel count and copy states the variants do not cover. Rank-local."""
    positions = torch.zeros(1, 1, device=device, dtype=torch.int64)
    for channels in (16, 8):
        states = torch.zeros(1, 1, channels, device=device, dtype=states_dtype, requires_grad=True)
        weight = torch.zeros(channels, kernel_size, device=device, dtype=weight_dtype)
        for keep in (None, torch.ones(1, 1, device=device)):
            out = short_convolution(states, weight, positions, keep)
            torch.autograd.grad(out, states, torch.ones_like(out))
