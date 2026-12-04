"""``torch.nn.functional.grouped_mm`` for the expert GEMMs. Where torch has no grouped kernel for a bf16 product
(``has_native_grouped_mm``), it runs on two Triton kernels instead of torch's loop, which copies the offsets to the host
and launches one matmul per group. The backward materializes the broadcast (zero-stride) grads SM100+ rejects
(``"Invalid strides/sizes, got [0, 0, 0]"``), and the offsets take the int32 every kernel requires."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.hardware import has_native_grouped_mm

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128
# The Triton kernels' one tile for every receive, so the EP warm-up compiles each layout's only binary.
_TILE_ROWS = 64
_TILE_COLS = 128
_TILE_INNER = 64
# ``tl.dot``'s smallest operand dimension; a narrower one (an expert LoRA rank) is masked up to it.
_MIN_TILE = 16
_LAUNCH = {"num_warps": 4, "num_stages": 3}


@triton.jit
def _slice_bound(offset, n_rows):
    # An offset as torch's loop slices the rows with it: a negative one counts from the end, then each is clamped to
    # the rows present.
    return tl.minimum(tl.maximum(tl.where(offset < 0, offset + n_rows, offset), 0), n_rows)


# The receive's row count changes every step and the offsets' address is only 4-byte aligned in general: keyed on
# either, a later receive could need a binary of its own.
@triton.jit(do_not_specialize=["n_rows"], do_not_specialize_on_alignment=["offs_ptr"])
def _grouped_mm_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    offs_ptr,
    n_rows,
    n_cols,
    inner,
    stride_am,
    stride_ak,
    stride_bg,
    stride_bk,
    stride_bn,
    stride_om,
    stride_on,
    GROUPS: tl.constexpr,
    GROUPS_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Program ``tile`` takes that row tile in the order of the groups' row tiles, found from the offsets on the device.
    # The grid holds up to one spare tile per group, and a spare exits.
    col_tiles = tl.cdiv(n_cols, BLOCK_N)
    tile = tl.program_id(0) // col_tiles
    lanes = tl.arange(0, GROUPS_PAD)
    # As torch's loop slices: a group runs from the previous offset to its own.
    ends = _slice_bound(tl.load(offs_ptr + lanes, mask=lanes < GROUPS, other=0), n_rows)
    starts = _slice_bound(tl.load(offs_ptr + lanes - 1, mask=(lanes > 0) & (lanes < GROUPS), other=0), n_rows)
    tiles = (tl.maximum(ends - starts, 0) + BLOCK_M - 1) // BLOCK_M
    tiles_through = tl.cumsum(tiles, 0)
    if tile >= tl.sum(tiles):
        return
    group = tl.sum((tiles_through <= tile).to(tl.int32))
    picked = lanes == group
    first_tile = tl.sum(tl.where(picked, tiles_through - tiles, 0))
    rows = tl.sum(tl.where(picked, starts, 0)) + (tile - first_tile) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (tl.program_id(0) % col_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < tl.sum(tl.where(picked, ends, 0))
    col_mask = cols < n_cols
    # The tiles' addresses in int64, as an index times its stride can pass 2**31 (a row's in any receive, an inner
    # one's in a column-major token matrix), then a step along the inner dimension per iteration.
    steps = tl.arange(0, BLOCK_K)
    rows, cols, inner_offsets = rows.to(tl.int64), cols.to(tl.int64), steps.to(tl.int64)
    a_tile = a_ptr + rows[:, None] * stride_am + inner_offsets[None, :] * stride_ak
    b_tile = b_ptr + group.to(tl.int64) * stride_bg + inner_offsets[:, None] * stride_bk + cols[None, :] * stride_bn
    a_step, b_step = tl.full((), BLOCK_K, tl.int64) * stride_ak, tl.full((), BLOCK_K, tl.int64) * stride_bk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start in range(0, inner, BLOCK_K):
        k_mask = start + steps < inner
        a = tl.load(a_tile, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_tile, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_tile += a_step
        b_tile += b_step
    out = out_ptr + rows[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


@triton.jit(do_not_specialize=["n_rows"], do_not_specialize_on_alignment=["offs_ptr"])
def _grouped_mm_weight_grad_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    offs_ptr,
    n_rows,
    out_rows,
    out_cols,
    stride_ar,
    stride_at,
    stride_bt,
    stride_bc,
    stride_og,
    stride_or,
    stride_oc,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # One output tile of one group per program, reduced over the group's rows; an empty group stores its zeros.
    group = tl.program_id(1)
    col_tiles = tl.cdiv(out_cols, BLOCK_C)
    rows = (tl.program_id(0) // col_tiles) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = (tl.program_id(0) % col_tiles) * BLOCK_C + tl.arange(0, BLOCK_C)
    start = _slice_bound(tl.load(offs_ptr + group - 1, mask=group > 0, other=0), n_rows)
    end = _slice_bound(tl.load(offs_ptr + group), n_rows)
    row_mask = rows < out_rows
    col_mask = cols < out_cols
    # The tiles' addresses in int64, as a token index times its stride can pass 2**31 (and a row's or a column's in an
    # operand stored the other way round), then a step along the group's tokens per iteration.
    steps = tl.arange(0, BLOCK_T)
    rows, cols, token_offsets = rows.to(tl.int64), cols.to(tl.int64), (start + steps).to(tl.int64)
    a_tile = a_ptr + rows[:, None] * stride_ar + token_offsets[None, :] * stride_at
    b_tile = b_ptr + token_offsets[:, None] * stride_bt + cols[None, :] * stride_bc
    a_step, b_step = tl.full((), BLOCK_T, tl.int64) * stride_at, tl.full((), BLOCK_T, tl.int64) * stride_bt
    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for first in range(start, end, BLOCK_T):
        t_mask = first + steps < end
        a = tl.load(a_tile, mask=row_mask[:, None] & t_mask[None, :], other=0.0)
        b = tl.load(b_tile, mask=t_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_tile += a_step
        b_tile += b_step
    out = out_ptr + group.to(tl.int64) * stride_og + rows[:, None] * stride_or + cols[None, :] * stride_oc
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


def _tile(size: int, largest: int) -> int:
    return min(largest, max(_MIN_TILE, triton.next_power_of_2(size)))


def _grouped_rows_mm(mat_a, mat_b, offs, out):
    """``out = [M, K] x [G, K, N]`` with offsets along ``M``; rows past the last offset are left as they are."""
    n_rows, inner = mat_a.shape
    groups, _, n_cols = mat_b.shape
    if out.numel() == 0 or groups == 0:
        return out
    block_n = _tile(n_cols, _TILE_COLS)
    grid = ((triton.cdiv(n_rows, _TILE_ROWS) + groups) * triton.cdiv(n_cols, block_n),)
    _grouped_mm_kernel[grid](
        mat_a,
        mat_b,
        out,
        offs,
        n_rows,
        n_cols,
        inner,
        *mat_a.stride(),
        *mat_b.stride(),
        *out.stride(),
        GROUPS=groups,
        GROUPS_PAD=triton.next_power_of_2(groups),
        BLOCK_M=_TILE_ROWS,
        BLOCK_N=block_n,
        BLOCK_K=_tile(inner, _TILE_INNER),
        **_LAUNCH,
    )
    return out


def _grouped_weight_grad_mm(mat_a, mat_b, offs, out):
    """``out = [P, T] x [T, Q]`` with offsets along ``T``, ``[G, P, Q]``: an empty group's matrix is zero."""
    out_rows, n_rows = mat_a.shape
    out_cols = mat_b.shape[1]
    if out.numel() == 0:
        return out
    block_r, block_c = _tile(out_rows, _TILE_ROWS), _tile(out_cols, _TILE_COLS)
    grid = (triton.cdiv(out_rows, block_r) * triton.cdiv(out_cols, block_c), offs.shape[0])
    _grouped_mm_weight_grad_kernel[grid](
        mat_a,
        mat_b,
        out,
        offs,
        n_rows,
        out_rows,
        out_cols,
        *mat_a.stride(),
        *mat_b.stride(),
        *out.stride(),
        BLOCK_R=block_r,
        BLOCK_C=block_c,
        BLOCK_T=_TILE_INNER,
        **_LAUNCH,
    )
    return out


def _has_grouped_mm_layout(operand: torch.Tensor) -> bool:
    """torch's rule for a grouped-GEMM operand, which it raises on, on every GPU: a 16-byte-aligned address, and of the
    two trailing strides one is 1 and the other spans its dimension at a multiple of 16 bytes."""
    row_stride, col_stride = operand.stride()[-2:]
    alignment = GROUPED_MM_STRIDE_ALIGNMENT_BYTES // operand.element_size()
    if operand.data_ptr() % GROUPED_MM_STRIDE_ALIGNMENT_BYTES:
        return False
    if row_stride == 1 and col_stride >= max(1, operand.shape[-2]):
        return col_stride % alignment == 0
    return col_stride == 1 and row_stride >= max(1, operand.shape[-1]) and row_stride % alignment == 0


def uses_triton_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """Whether :func:`grouped_mm_product` runs on the Triton kernels: a bf16 product on the current CUDA device (where
    Triton launches) with one contiguous int32 offsets tensor, of a shape and layout torch accepts, where torch has no
    grouped kernel and ``HALO_TRITON_GROUPED_MM`` is on. The knob is read per call, so a test or an A/B toggles it
    without reinstalling."""
    if offs is None or offs.dim() != 1 or offs.dtype != torch.int32 or not offs.is_contiguous():
        return False
    if not mat_a.is_cuda or mat_a.device.index != torch.cuda.current_device():
        return False
    if mat_b.device != mat_a.device or offs.device != mat_a.device:
        return False
    if mat_a.dim() != 2 or mat_a.dtype != torch.bfloat16 or mat_b.dtype != torch.bfloat16:
        return False
    if mat_b.dim() == 3:
        shaped = mat_b.shape[0] == offs.shape[0] and mat_b.shape[1] == mat_a.shape[1]
    else:
        shaped = mat_b.dim() == 2 and mat_b.shape[0] == mat_a.shape[1]
    return (
        shaped
        and _has_grouped_mm_layout(mat_a)
        and _has_grouped_mm_layout(mat_b)
        and env_flag("HALO_TRITON_GROUPED_MM", True)
        and not has_native_grouped_mm()
    )


def _empty_output(shape: tuple[int, ...], like: torch.Tensor) -> torch.Tensor:
    """An output strided as torch strides its grouped GEMM's: the last dimension's stride rounded up to 16 bytes, so
    the result can be the next grouped GEMM's operand."""
    alignment = GROUPED_MM_STRIDE_ALIGNMENT_BYTES // like.element_size()
    padded = triton.cdiv(shape[-1], alignment) * alignment
    strides = (padded, 1) if len(shape) == 2 else (shape[1] * padded, padded, 1)
    return torch.empty_strided(shape, strides, dtype=like.dtype, device=like.device)


def grouped_mm_product(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """``F.grouped_mm(mat_a, mat_b, offs=offs)`` without autograd, on the Triton kernels where
    :func:`uses_triton_grouped_mm`: ``[M, K] x [G, K, N]`` with offsets along ``M``, or ``[P, T] x [T, Q]`` with
    offsets along ``T`` into ``[G, P, Q]``. The kernels read the offsets as torch's loop slices with them. Where two
    groups' rows then overlap, which offsets that never decrease rule out, torch's later group wins and the kernels'
    result is undefined, though every read and write stays inside the operands."""
    if not uses_triton_grouped_mm(mat_a, mat_b, offs):
        return F.grouped_mm(mat_a, mat_b, offs=offs)
    if mat_b.dim() == 3:
        return _grouped_rows_mm(mat_a, mat_b, offs, _empty_output((mat_a.shape[0], mat_b.shape[2]), mat_a))
    out = _empty_output((offs.shape[0], mat_a.shape[0], mat_b.shape[1]), mat_a)
    return _grouped_weight_grad_mm(mat_a, mat_b, offs, out)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = grouped_mm_product(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = grouped_mm_product(mat_a.transpose(-2, -1), grad_output, offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast. Where the
    backward runs the Triton kernels it records no graph, so it is once-differentiable on every GPU, and a second
    derivative raises instead of losing the expert GEMMs' terms."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return grouped_mm_product(mat_a, mat_b, offs)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
