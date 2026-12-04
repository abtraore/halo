"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import bisect
import contextlib
import functools
import gc
import inspect
import logging
import os
import select
import shutil
import stat
import threading
import time
import traceback
import types
import uuid
import weakref
from collections.abc import Callable, Iterator
from queue import Empty
from typing import Any

import datasets
import multiprocess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, Features, load_from_disk
from datasets import arrow_dataset as hf_arrow_dataset
from datasets import fingerprint as hf_fingerprint
from datasets.arrow_writer import ArrowWriter
from datasets.features.features import require_storage_embed
from datasets.table import MemoryMappedTable
from datasets.utils import py_utils as hf_py_utils
from fsspec.core import url_to_fs
from fsspec.implementations.local import LocalFileSystem
from multiprocess.reduction import ForkingPickler
from trl.data_utils import _check_if_columns_can_be_packed, _pack_wrapped

from halo.data.pipeline.map_cache_key import (
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.rejected_rows import (
    dataset_total_size,
    find_token_mask_columns,
    is_valid_example,
    report_rejected_rows,
    valid_token_row_mask,
)
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int
from halo.hardware import available_cpu_count
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import get_global_rank, get_local_world_size, is_global_main_process, is_local_main_process

logger = logging.getLogger(__name__)

# The rows datasets' batched map hands a function at a time by default; TRL's ``pack_dataset`` packs each such batch
# as one unit.
_MAP_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default
# Rows per run of a balanced map: enough runs that equal-cost runs even out across any worker count.
_BALANCED_RUN_ROWS = 64
# A pack worker's share: 64 batches or 512 MiB of token lists, whichever gives more workers. Under two shares of the
# reference kit's rows, starting the workers costs about what they save. A batch costs a floor however short its rows,
# so the batches count as well as the bytes.
_PACK_BATCHES_PER_WORKER = 64
_PACK_BYTES_PER_WORKER = 512 * 2**20
# How long a read of a parallel datasets operation's results waits on an empty queue before it checks its workers.
_RESULT_POLL_S = 0.05

# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None
# Every live multi-worker map callable by its cache name: a worker forked while its map runs finds it here. Weak, so an
# entry leaves with its map.
_live_map_callables: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
# How many :func:`_parent_objects_frozen` blocks are open: only the outermost one unfreezes.
_frozen_depth = 0
# The pipe of the open :func:`_results_inherited` block, which the workers of a pool forked inside it inherit.
_inherited_results = None
# Each file a save of this process linked (:func:`patch_datasets_save_link`), as :func:`_file_identity` names it: the
# storage of a dataset that may still be live, and once its block has removed its directory the linked file is its only
# name.
_linked_files: set[tuple[int, int]] = set()


def _pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack: each row's pieces of the source documents, cut at
    document ends and at the chunk edge, summing to the row length."""
    packed = _pack_wrapped(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    # Unique drops the empty documents' repeated ends.
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


def _bfd_bins(lengths: np.ndarray, seq_length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TRL's best-fit-decreasing bins of items of ``lengths``, each at most ``seq_length``: longest first, ties in
    order, each into the bin whose free space holds it most tightly, the first of those to reach that space, or else
    into a new bin. The items in bin order, then each bin's item count and total length. TRL searches a segment tree
    over every length in Python; a bisection of the sorted spaces searches in C, and the loop only notes each item's
    bin. Raises ValueError on an item longer than ``seq_length``, which no bin holds."""
    order = np.argsort(-lengths, kind="stable")
    if order.size and lengths[order[0]] > seq_length:
        raise ValueError(
            f"An item of {lengths[order[0]]} tokens is longer than seq_length={seq_length}: truncate or split the rows "
            "before binning them."
        )
    # Each bin with free space, by that space and then by when it reached it: the spaces ascending, and their bins.
    spaces, bins = [], []
    placed = []  # each item's bin, longest item first
    opened = 0
    for length in lengths[order].tolist():
        at = bisect.bisect_left(spaces, length)
        if at == len(spaces):
            space, index = seq_length, opened
            opened += 1
        else:
            space, index = spaces.pop(at), bins.pop(at)
        placed.append(index)
        space -= length
        if space:  # a full bin takes no item
            at = bisect.bisect_right(spaces, space)
            spaces.insert(at, space)
            bins.insert(at, index)
    placed = np.asarray(placed, dtype=np.int64)
    totals = np.bincount(placed, weights=lengths[order]).astype(np.int64)  # every bin opens on an item
    return order[np.argsort(placed, kind="stable")], np.bincount(placed), totals


def _pack_bfd_by_lengths(examples: pa.Table, seq_length: int, on_seq_length_overflow: str) -> pa.Table:
    """TRL's ``_pack_bfd``: its rows, bins and ``seq_lengths``, binned from the row lengths and each column gathered
    once in bin order, where TRL copies every list on its filter, cut and take. A batch with no non-empty row packs to
    no row, where TRL's take raises."""
    columns = [column.chunks[0] for column in examples.combine_chunks().columns]
    _check_if_columns_can_be_packed(columns)
    lengths = pc.fill_null(pc.list_value_length(columns[0]), 0)
    length_type = lengths.type
    lengths = lengths.to_numpy().astype(np.int64)
    # Positions in the whole child array, which ``values`` returns whatever the array's own offset.
    starts = columns[0].offsets.to_numpy()[:-1].astype(np.int64)
    kept = lengths > 0  # TRL drops the empty and null rows
    starts, lengths = starts[kept], lengths[kept]
    if on_seq_length_overflow == "truncate":
        lengths = np.minimum(lengths, seq_length)
    elif on_seq_length_overflow == "split":
        pieces = -(-lengths // seq_length)
        piece = np.arange(pieces.sum()) - np.repeat(np.cumsum(pieces) - pieces, pieces)
        starts = np.repeat(starts, pieces) + piece * seq_length
        lengths = np.minimum(np.repeat(lengths, pieces) - piece * seq_length, seq_length)
    else:
        raise ValueError(f"Invalid on_seq_length_overflow {on_seq_length_overflow!r}: TRL's is 'truncate' or 'split'.")
    order, counts, totals = _bfd_bins(lengths, seq_length)
    starts, lengths = starts[order], lengths[order]
    offsets = np.cumsum([0, *totals])
    packed = []
    for column in columns:
        # Each item's span of the whole child array, in bin order. Flattening the view reads the spans unchecked, so
        # they are checked first: a damaged file's offsets may run past its values.
        spans = pa.LargeListViewArray.from_arrays(starts, lengths, column.values)
        spans.validate(full=True)
        offsets_type = column.offsets.type.to_pandas_dtype()
        packed.append(type(column).from_arrays(offsets.astype(offsets_type), pc.list_flatten(spans)))
    seq_lengths = pa.ListArray.from_arrays(np.cumsum([0, *counts], dtype=np.int32), pa.array(lengths, length_type))
    return pa.Table.from_arrays([*packed, seq_lengths], names=[*examples.column_names, "seq_lengths"])


_TRL_PACKERS = {
    "bfd": functools.partial(_pack_bfd_by_lengths, on_seq_length_overflow="truncate"),
    "bfd_split": functools.partial(_pack_bfd_by_lengths, on_seq_length_overflow="split"),
    "wrapped": _pack_wrapped_with_document_lengths,
}


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


def _load_map_callable(payload: bytes, cache_key: str) -> Callable:
    """The bare callable a :class:`_ShippedOnceCallable` pickled; ``cache_key`` only enters the fingerprint."""
    return ForkingPickler.loads(payload)


def _inherited_map_callable(cache_key: str) -> Callable:
    """The bare callable a worker forked from the map's process holds already."""
    wrapper = _live_map_callables.get(cache_key)
    if wrapper is None:
        raise RuntimeError(
            f"This map worker holds no callable under {cache_key!r}: its pool forked before the map built it. "
            f"Run the map in a pool its own call creates, as Dataset.map does."
        )
    return wrapper._fn


class _ShippedOnceCallable:
    """A multi-worker map callable shipped once: ``datasets`` pickles the callable into each task serially, about a
    second each for a captured tokenizer. Under the fork start method a task carries only the cache name and the
    worker reads the callable from the memory it forked with: unpickling rebuilds a tokenizer, several times slower
    than pickling it, in every worker at once. Otherwise the callable is pickled once, ``cache_key`` riding along so
    the fingerprint ``datasets`` takes of the bytes, which hold no helper's source, changes with the cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        self._payload: bytes | None = None
        _live_map_callables[cache_key] = self

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if multiprocess.get_start_method() == "fork" and _live_map_callables.get(self._cache_key) is self:
            return _inherited_map_callable, (self._cache_key,)
        if self._payload is None:
            # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
            self._payload = bytes(ForkingPickler.dumps(self._fn))
        return _load_map_callable, (self._payload, self._cache_key)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _map_with_columns_by_split(
    dataset: DatasetDict,
    fn: Callable,
    *,
    remove_columns: dict[str, list[str]],
    cache_file_names: dict[str, str],
    **map_kwargs,
) -> DatasetDict:
    """``DatasetDict.map`` per split, not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type column
    into JSON where ``DatasetDict.map`` raises."""
    return DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fn, remove_columns=remove_columns[name], cache_file_names={name: cache_file_names[name]}, **map_kwargs
            )[name]
            for name, split in dataset.items()
        }
    )


def _resolve_cache_file_name(
    operation: str,
    fn: Callable,
    dataset: Dataset | DatasetDict,
    desc: str | None,
    kwargs: dict,
    cache_key_extras: dict | None,
) -> str:
    """:func:`map_cache_file_name`, or inside :func:`scratch_dataset_maps`, whose files one process writes and no later
    run reads, a name for the call alone: the content key would serialize the whole state of each tokenizer ``fn``
    captures for a file nobody looks up."""
    if _scratch_cache_dir is None:
        return map_cache_file_name(operation, fn, dataset, desc, kwargs, cache_key_extras=cache_key_extras)
    return f"cache-{uuid.uuid4().hex}.arrow"


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    cache_file_name = _resolve_cache_file_name(operation, fn, dataset, desc, op_kwargs, cache_key_extras)
    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        fn = _ShippedOnceCallable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)

    run_operation = getattr(dataset, operation)
    if operation == "map" and isinstance(dataset, DatasetDict):
        by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
        if by_split is not None:
            run_operation = functools.partial(_map_with_columns_by_split, dataset)
            op_kwargs = {**op_kwargs, "remove_columns": by_split}

    return coordinated_dataset_operation(
        lambda **kwargs: run_operation(fn, desc=desc, **op_kwargs, **kwargs),
        dataset=dataset,
        operation_name=operation_name,
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a ``dataset.map`` cached deterministically outside :func:`scratch_dataset_maps`;
    ``cache_key_extras`` keys the output-affecting tunables the function's source and closure do not show."""
    return _cached_map_or_filter("map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras)


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a ``dataset.filter`` cached deterministically outside :func:`scratch_dataset_maps`."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _with_transmitted_format(dataset: Dataset | DatasetDict, source: Dataset | DatasetDict) -> Dataset | DatasetDict:
    """``dataset`` in the format datasets gives an operation's output over ``source`` (its ``transmit_format``), split by
    split: the source's type, and where it lists columns, those it formatted plus every column the operation added."""
    if isinstance(dataset, DatasetDict):
        return DatasetDict({name: _with_transmitted_format(split, source[name]) for name, split in dataset.items()})
    fmt, columns = source.format, source._format_columns
    if columns is not None:
        columns = sorted(set(dataset.column_names) - (set(source.column_names) - set(columns)))
    return dataset.with_format(
        fmt["type"], columns=columns, output_all_columns=fmt["output_all_columns"], **fmt["format_kwargs"]
    )


def coordinated_drop_rejected_rows(
    dataset: Dataset | DatasetDict,
    filter_field: str = "input_ids",
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_filter` keeping the rows :func:`is_valid_example` keeps. Where every split holds
    token-id lists at ``filter_field``, the check runs batch-wise on the Arrow buffers (:func:`valid_token_row_mask`):
    turning each row's lists into Python objects is otherwise nearly the filter's whole cost."""
    splits = dataset.values() if isinstance(dataset, DatasetDict) else [dataset]
    found = {find_token_mask_columns(split, filter_field) for split in splits}
    if len(found) != 1 or None in found:
        if is_global_main_process():
            logger.info(
                f"Dropping rejected rows row by row: the splits do not all hold {filter_field!r} as token-id lists of "
                f"one shape, read as Python lists."
            )
        predicate = functools.partial(is_valid_example, filter_field=filter_field)
        return coordinated_filter(dataset, predicate, desc=desc, num_proc=num_proc)
    filtered = coordinated_filter(
        dataset.with_format("arrow"),
        valid_token_row_mask,
        desc=desc,
        num_proc=num_proc,
        batched=True,
        input_columns=list(found.pop()),
    )
    return _with_transmitted_format(filtered, dataset)


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def _is_empty_regular_file(path: str) -> bool:
    try:
        status = os.stat(path)
    except OSError:  # a missing or unreadable path: the writer's own open creates it or reports why it cannot
        return False
    return stat.S_ISREG(status.st_mode) and status.st_size == 0


def patch_datasets_writer_reopen() -> None:
    """Make datasets' ``ArrowWriter`` open an existing empty local file at its path for appending instead of truncating
    it, which writes the same bytes to the same file. Its map and index writers get the name of a cache file that
    ``NamedTemporaryFile`` just created, and on ext4 a truncated file counts as replaced (``auto_da_alloc``): its close
    then writes all its data back, which holds each map worker after its last batch."""
    init = ArrowWriter.__init__
    if getattr(init, "_halo_writer_reopen", False):
        return
    signature = inspect.signature(init)
    if not {"path", "stream", "storage_options"} <= signature.parameters.keys():
        raise RuntimeError(
            "datasets' ArrowWriter no longer takes path, stream and storage_options, so patch_datasets_writer_reopen "
            "cannot open its file for it; find where the writer opens its path now and open an empty file there "
            "without truncating it."
        )

    @functools.wraps(init)
    def appending_to_an_empty_file(self, *args, **kwargs) -> None:
        bound = signature.bind(self, *args, **kwargs)
        path = bound.arguments.get("path")
        if path is None or bound.arguments.get("stream") is not None:
            init(self, *args, **kwargs)
            return
        fs, local_path = url_to_fs(path, **(bound.arguments.get("storage_options") or {}))
        if not isinstance(fs, LocalFileSystem) or not _is_empty_regular_file(local_path):
            init(self, *args, **kwargs)
            return
        bound.arguments.update(path=None, stream=fs.open(local_path, "ab"))
        init(*bound.args, **bound.kwargs)
        # The state the writer's own open of a path sets, so that it closes this stream as its own.
        self._fs, self._path, self._closable_stream = fs, local_path, True

    appending_to_an_empty_file._halo_writer_reopen = True
    ArrowWriter.__init__ = appending_to_an_empty_file


class _JobReturned:
    """What a job of :func:`_read_until_every_job_returns` queues after its last result, as it returns or raises."""


class _InheritedResults:
    """The pipe through which the jobs of :func:`_read_until_every_job_returns` on a pool forked inside
    :func:`_results_inherited` send their results, each as its length and its pickle. A job writes each result whole,
    under a lock, before it goes on, so every result of a job the pool counts as returned can be read: a queue's own
    writer thread could still hold some. The reader takes the bytes as they come, so the part of a result that a dying
    worker left in the pipe holds no read past its timeout. It serves the reads of the process and thread that opened
    it (``owner``), one at a time (``claimed``), and a job finds it by ``token``."""

    _LENGTH_BYTES = 8

    def __init__(self) -> None:
        self.token = uuid.uuid4().hex
        self.owner = (os.getpid(), threading.get_ident())
        self.claimed = False
        self._reader, self._writer = os.pipe()
        self._lock = multiprocess.get_context("fork").Lock()
        self._readable = select.poll()
        self._readable.register(self._reader, select.POLLIN)
        self._received = bytearray()

    def put(self, result) -> None:
        """Pickled before the write, so a result that cannot cross raises in its job."""
        data = ForkingPickler.dumps(result)
        frame = memoryview(len(data).to_bytes(self._LENGTH_BYTES, "big") + data)
        with self._lock:
            while frame:
                frame = frame[os.write(self._writer, frame) :]

    def get(self, timeout: float):
        deadline = time.monotonic() + timeout
        while (end := self._whole_result_end()) is None:
            if not self._readable.poll(max(deadline - time.monotonic(), 0) * 1000):
                raise Empty
            # Never the end of the pipe: this process holds a write end until close().
            self._received += os.read(self._reader, 1 << 16)
        frame = self._received[self._LENGTH_BYTES : end]
        del self._received[:end]
        return ForkingPickler.loads(frame)

    def empty(self) -> bool:
        """Whether a get would find no result without waiting. Part of one counts as none: once every job has returned,
        it is what a job whose write broke off left, which nothing will finish."""
        return self._whole_result_end() is None and not self._readable.poll(0)

    def close(self) -> None:
        os.close(self._reader)
        os.close(self._writer)

    def _whole_result_end(self) -> int | None:
        """Where the first result received whole ends in the buffer, or ``None`` until one is."""
        if len(self._received) < self._LENGTH_BYTES:
            return None
        end = self._LENGTH_BYTES + int.from_bytes(self._received[: self._LENGTH_BYTES], "big")
        return end if len(self._received) >= end else None


def _require_inherited_results(token: str) -> _InheritedResults:
    """The pipe this worker inherited, when it is the one whose ``token`` the job's read gave it."""
    if _inherited_results is None or _inherited_results.token != token:
        raise RuntimeError(
            "A job of a parallel datasets read runs in a worker forked outside the _results_inherited block whose "
            "pipe the read takes its results from, so it cannot send them there. Fork the pool inside the block, as "
            "datasets' map does inside a coordinated operation."
        )
    return _inherited_results


def _queue_results(queue, func: Callable, kwargs: dict) -> None:
    """A job of :func:`_read_until_every_job_returns`: queue each result of ``func(**kwargs)``, then a
    :class:`_JobReturned`, on ``queue``, or on the pipe its worker inherited when ``queue`` is that pipe's token. An
    error the pool cannot rebuild in the parent raises as a ``RuntimeError`` holding its traceback: rebuilding it would
    kill the pool's result handler, and the job would never be ready."""
    if isinstance(queue, str):
        queue = _require_inherited_results(queue)
    try:
        for result in func(**kwargs):
            queue.put(result)
    except Exception as error:
        trace = traceback.format_exc()
        try:
            ForkingPickler.loads(ForkingPickler.dumps(error))
        except Exception:
            unrebuildable = RuntimeError(f"A worker's job raised an error that cannot cross processes:\n{trace}")
        else:
            unrebuildable = None
        # The job's own error outranks a marker that cannot be queued; the reader then ends once every job is ready.
        with contextlib.suppress(Exception):
            queue.put(_JobReturned())
        if unrebuildable is not None:
            raise unrebuildable from None
        raise
    queue.put(_JobReturned())


def _verify_no_worker_died(pool, workers: set[int]) -> None:
    """Raise once ``pool`` has replaced one of its ``workers``: a dead worker's job never returns."""
    if {process.pid for process in pool._pool} != workers:
        raise RuntimeError(
            "A worker process of a parallel datasets operation died before its job returned (killed, out of memory, "
            "or crashed in native code). Run it with num_proc=1 (HALO_DATASET_NUM_PROC=1 for Halo's maps) to see the "
            "error in this process, or with fewer workers if memory ran out."
        )


@contextlib.contextmanager
def _results_inherited():
    """Inside the block, :func:`_read_until_every_job_returns` reads the results of a forked pool from an
    :class:`_InheritedResults` pipe that the pool's workers inherit, with no manager process to start, call for each
    result and stop. A job of a pool forked outside the block raises: its worker holds another pipe, or none. A block
    opened in another thread or process than the open pipe's makes none, as the block that made that pipe closes it on
    leaving: its reads take a manager's queue."""
    global _inherited_results
    held = _inherited_results
    if held is not None and held.owner != (os.getpid(), threading.get_ident()):
        yield
        return
    results = _inherited_results = _InheritedResults()
    try:
        yield
    finally:
        results.close()
        _inherited_results = held


@contextlib.contextmanager
def _result_queue(pool):
    """Where the jobs of a read on ``pool`` put their results, and what each job takes to find them: the open
    :func:`_results_inherited` block's pipe, which a job finds by its token, for a read in the thread and process that
    opened the block while no other read holds it, else a manager's queue, which a job takes as a proxy. Another
    thread's read could outlive the block, which closes the pipe, and a forked process's would share it. A read that
    stops early keeps the pipe claimed, as it can leave results, part of one and a held lock in it: the block's later
    reads take a manager's queue. Its pool takes no other read, which datasets never asks of a pool: workers writing
    to the pipe would keep the new jobs waiting."""
    results = _inherited_results
    if results is not None and not results.claimed and results.owner == (os.getpid(), threading.get_ident()):
        results.claimed = True
        yield results, results.token
        results.claimed = False
        return
    with pool._ctx.Manager() as manager:
        queue = manager.Queue()
        yield queue, queue


def _read_until_every_job_returns(pool, func: Callable, *, kwargs_iterable) -> Iterator:
    """datasets' ``iflatmap_unordered``: every result of ``func`` over each kwargs, as the pool's workers queue them. On
    a forked pool the reads end at the last job's :class:`_JobReturned`, not at a read of the empty queue timing out,
    which ends them only when a marker is missing; a job's error raises once every job has returned, and a dead worker
    raises at once. Inside a :func:`_results_inherited` block the results come through the pipe the workers inherited,
    else through a manager's queue. Any other pool keeps datasets' reader: its workers and its manager would import
    this module to rebuild the marker, which costs far more than the wait it saves. A read that ends with a marker
    missing, though every job returned, raises: results were lost."""
    if pool._ctx.get_start_method() != "fork":
        yield from hf_py_utils.iflatmap_unordered(pool, func, kwargs_iterable=kwargs_iterable)
        return
    workers = {process.pid for process in pool._pool}
    with _result_queue(pool) as (queue, named):
        jobs = [pool.apply_async(_queue_results, (named, func, kwargs)) for kwargs in kwargs_iterable]
        pending = len(jobs)
        while pending:
            try:
                result = queue.get(timeout=_RESULT_POLL_S)
            except Empty:
                # A job the pool never ran (its arguments failed to pickle) or whose marker failed to queue is ready.
                if all(job.ready() for job in jobs) and queue.empty():
                    break
            else:
                if isinstance(result, _JobReturned):
                    pending -= 1
                else:
                    yield result
            _verify_no_worker_died(pool, workers)
        for job in jobs:
            while not job.ready():  # a job queues its _JobReturned just before the pool learns that it returned
                job.wait(_RESULT_POLL_S)
                _verify_no_worker_died(pool, workers)
            job.get()
        # A job returns without error only once its marker is queued, so a marker still missing was lost on the way.
        if pending:
            raise RuntimeError(
                f"Every job of a parallel datasets operation returned, yet the end marker of {pending} of them never "
                "arrived: results were lost between the workers and this process. Run it with num_proc=1 "
                "(HALO_DATASET_NUM_PROC=1 for Halo's maps), which reads no results from workers."
            )


def patch_datasets_result_wait() -> None:
    """Make datasets' parallel operations on a forked pool stop reading their workers' results once every job has
    returned. datasets' own reader learns that only from a read of the empty queue timing out, 50 ms after the last
    result of each one."""
    reader = hf_arrow_dataset.iflatmap_unordered
    if reader is _read_until_every_job_returns:
        return
    parameters = list(inspect.signature(reader).parameters)
    if reader is not hf_py_utils.iflatmap_unordered or parameters != ["pool", "func", "kwargs_iterable"]:
        raise RuntimeError(
            "datasets' map no longer reads its workers through iflatmap_unordered(pool, func, *, kwargs_iterable), so "
            "patch_datasets_result_wait cannot end its reads at the last job; find how Dataset.map collects its "
            "workers' results now and stop reading once every job has returned."
        )
    hf_arrow_dataset.iflatmap_unordered = _read_until_every_job_returns


def _find_whole_scratch_file(shard: Dataset) -> str | None:
    """The Arrow file of the active :func:`scratch_dataset_maps` directory that holds ``shard`` as datasets' save would
    write it: every row of the file in order, the file's metadata naming the dataset's features, none of them a file
    the save would embed."""
    table = shard.data
    if (
        shard._indices is not None
        or not isinstance(table, MemoryMappedTable)
        # Replays that keep the file's rows and column types; one that slices rows off leaves the table shorter.
        or any(name not in ("slice", "replace_schema_metadata") for name, _, _ in table.replays)
        # A slice that starts past the first row leaves rows out: a split saved in parts reads its file for the first
        # part alone.
        or any(arguments[0] for name, arguments, _ in table.replays if name == "slice")
        or require_storage_embed(shard.features)
    ):
        return None
    path, scratch = os.path.realpath(table.path), os.path.realpath(_scratch_cache_dir)
    if os.path.commonpath([path, scratch]) != scratch:
        return None
    try:
        source = pa.memory_map(path)
    except FileNotFoundError:  # removed under the dataset, whose rows the copy reads from its mapping
        return None
    with source:
        reader = pa.ipc.open_stream(source)
        rows, features = sum(batch.num_rows for batch in reader), Features.from_arrow_schema(reader.schema)
    return path if rows == table.num_rows and features == shard.features else None


def _file_identity(status: os.stat_result) -> tuple[int, int]:
    """A file's device and inode, which each of its names shares and which nothing but its removal changes: a touch, a
    rename or a link leaves them. A later file given a removed linked file's inode number matches as well, and gets a
    copy it does not need."""
    return status.st_dev, status.st_ino


def _unshare_linked_files(dataset_path, storage_options: dict | None) -> None:
    """Replace each file of ``dataset_path`` that a save of this process linked with a copy of its own, before a save
    there: datasets' writer, in this process or in a worker the save spawns, writes into the file it replaces, and a
    linked file is the storage of a dataset that may still be live. The save then finds the files datasets' own would,
    and whatever it writes, or refuses to, leaves that dataset as it was."""
    fs, local_path = url_to_fs(dataset_path, **(storage_options or {}))
    directory = os.path.realpath(local_path)
    if not isinstance(fs, LocalFileSystem) or not os.path.isdir(directory):
        return
    with os.scandir(directory) as entries:
        linked = [
            entry.path
            for entry in entries
            if entry.is_file(follow_symlinks=False)
            and _file_identity(entry.stat(follow_symlinks=False)) in _linked_files
        ]
    for path in linked:
        unshared = f"{path}.unshared-{uuid.uuid4().hex}"
        try:
            shutil.copy2(path, unshared)
            os.replace(unshared, path)
        except OSError as error:
            raise OSError(
                error.errno,
                f"Cannot give {path} a copy of its own before a save writes into its directory ({error}). An earlier "
                "save of this process hard-linked it to a file that a live dataset reads from, so a write into it "
                "would change that dataset. Make the directory writable, or save into another one.",
            ) from error
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(unshared)


def patch_datasets_save_link() -> None:
    """Make datasets' ``save_to_disk`` inside :func:`scratch_dataset_maps` hard-link the block's file that holds a
    shard whole (:func:`_find_whole_scratch_file`) instead of copying it, when the save lands on the block's
    filesystem and mount: once the block removes its directory, the saved file is that file's only name. A split past
    datasets' shard size, 500 MB by default, saves in parts and copies them, and so does a save whose workers datasets
    spawns. Every save of the process, in a block or after it, first gives each file a link made in its directory a
    copy of its own (:func:`_unshare_linked_files`)."""
    save, save_shard = Dataset.save_to_disk, Dataset._save_to_disk_single
    if getattr(save, "_halo_save_link", False):
        return
    save_signature = inspect.signature(save)
    if not {"dataset_path", "storage_options"} <= save_signature.parameters.keys():
        raise RuntimeError(
            "datasets' save_to_disk no longer takes dataset_path and storage_options, so patch_datasets_save_link "
            "cannot copy the files a link made before a save writes into them; find where save_to_disk names its "
            "directory now and copy them there."
        )
    if list(inspect.signature(save_shard).parameters) != ["job_id", "shard", "fpath", "storage_options"]:
        raise RuntimeError(
            "datasets' save_to_disk no longer writes each shard through _save_to_disk_single(job_id, shard, fpath, "
            "storage_options), so patch_datasets_save_link cannot link a scratch file in place of its copy; find "
            "where save_to_disk writes a shard's file now and link the whole file there."
        )

    @functools.wraps(save)
    def unsharing_linked_files_first(self, *args, **kwargs):
        if _linked_files:
            arguments = save_signature.bind(self, *args, **kwargs).arguments
            _unshare_linked_files(arguments["dataset_path"], arguments.get("storage_options"))
        return save(self, *args, **kwargs)

    @functools.wraps(save_shard)
    def linking_a_whole_scratch_file(job_id, shard, fpath, storage_options):
        if _scratch_cache_dir is not None:
            fs, local_path = url_to_fs(fpath, **(storage_options or {}))
            source = _find_whole_scratch_file(shard) if isinstance(fs, LocalFileSystem) else None
            if source is not None:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(local_path)  # os.link does not replace a file
                try:
                    os.link(source, local_path)
                except OSError:  # another filesystem or mount, or one without hard links: the copy below
                    pass
                else:
                    _linked_files.add(_file_identity(os.stat(local_path)))
                    yield job_id, False, shard.num_rows
                    yield job_id, True, (shard.num_rows, shard.data.nbytes)
                    return
        yield from save_shard(job_id, shard, fpath, storage_options)

    unsharing_linked_files_first._halo_save_link = True
    Dataset._save_to_disk_single = staticmethod(linking_a_whole_scratch_file)
    Dataset.save_to_disk = unsharing_linked_files_first


@contextlib.contextmanager
def _parent_objects_frozen():
    """Every object alive on entry sits in gc's permanent generation until the outermost such block exits, where no
    collection walks it, so a map worker forked inside never walks the objects it shares with this process: a full
    collection there writes to each one's header, copying every page they sit on. That exit returns every frozen
    object to the oldest generation."""
    global _frozen_depth
    gc.freeze()
    _frozen_depth += 1
    try:
        yield
    finally:
        _frozen_depth -= 1
        if not _frozen_depth:
            gc.unfreeze()


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    patch_datasets_writer_reopen()
    patch_datasets_result_wait()
    cache_dir = ensure_cache_dir()

    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    with contextlib.ExitStack() as forking:
        if effective_num_proc:
            forking.enter_context(_parent_objects_frozen())
            forking.enter_context(_results_inherited())
        result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped), and a coordinated one to a file named for its call alone. A save of a dataset one of those files holds
    whole links it (:func:`patch_datasets_save_link`). For work no later run re-reads, done by one process: other ranks
    would key elsewhere."""
    global _scratch_cache_dir
    patch_datasets_save_link()
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset,
    transform: Callable[[], Dataset],
    operation_name: str,
    cache_key_extras: dict,
) -> Dataset:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints) once per filesystem scope, publishing it for other ranks and later runs. ``transform`` runs on the
    load rank alone, so it issues no collective."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            transform().save_to_disk(tmp_path)

    def publish_and_load() -> Dataset:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    stamp_cache_key(result, os.path.basename(target))
    return result


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
    )

    filtered = coordinated_drop_rejected_rows(
        processed, filter_field, desc=f"filtering rejected {filter_field}", num_proc=num_proc
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _balanced_runs(costs: np.ndarray, run_rows: int, max_rows: int) -> Dataset:
    """Contiguous ``start``/``stop`` runs of rows of about equal total ``costs``, as many as runs of ``run_rows`` rows
    would make, none empty and none longer than ``max_rows``. datasets hands each worker an equal count of them, so
    every worker count gets an even share, and the cuts depend on the rows alone: alike on every rank, and on a resume
    at another worker count."""
    count = max(1, -(-len(costs) // run_rows))
    ends = np.searchsorted(np.cumsum(costs), np.arange(1, count) * costs.sum() / count, side="right")
    edges = np.unique(np.concatenate(([0, len(costs)], ends)))
    # A long run of near-empty rows is cut into pieces of at most max_rows; any other run stays whole.
    cuts = [
        np.linspace(start, stop, -(-(stop - start) // max_rows) + 1).round().astype(np.int64)[:-1]
        for start, stop in zip(edges[:-1], edges[1:], strict=True)
    ]
    edges = np.concatenate([*cuts, [len(costs)]])
    return Dataset.from_dict({"start": edges[:-1], "stop": edges[1:]})


def _formatted_columns(dataset: Dataset, columns: list[str]) -> Dataset:
    """``columns`` of ``dataset`` in its format type, every one of them formatted, as a batched map formats its input
    whatever columns the format lists."""
    fmt = dataset.format
    return dataset.select_columns(columns).with_format(fmt["type"], **fmt["format_kwargs"])


def _map_runs(runs: dict[str, list], rows: Dataset, map_fn: Callable) -> Any:
    """``map_fn`` over consecutive ``start``/``stop`` runs of ``rows``, handed as one batch in their format."""
    return map_fn(rows[runs["start"][0] : runs["stop"][-1]])


def coordinated_balanced_map(
    dataset: Dataset,
    map_fn: Callable,
    row_costs: np.ndarray,
    columns: list[str],
    desc: str,
    num_proc: int = DATASET_NUM_PROC,
    batch_format: str | None = None,
) -> Dataset:
    """COLLECTIVE: a batched :func:`coordinated_map` of ``map_fn`` over ``dataset`` that drops every source column, its
    workers taking runs of rows of about equal total ``row_costs`` where datasets would give each an equal row count,
    so no worker waits on a heavy one. ``map_fn`` sees the ``columns`` it reads, about a default batch of rows per
    call, in ``batch_format`` where given (``"arrow"``: a ``pa.Table``) and else in the dataset's format, and the rows
    and the dataset's format come back as the plain map gives them. For a ``map_fn`` whose rows depend on their own
    input rows alone, as its batches are cut where the runs fall. Outside :func:`scratch_dataset_maps` its cache name
    holds the run size, ``columns`` and ``batch_format``, so it never completes the shards of a plain map."""
    source = dataset if batch_format is None else dataset.with_format(batch_format)
    map_kwargs = {"batched": True, "remove_columns": list(dataset.column_names)}
    cache_key_extras = {
        "balanced_run_rows": _BALANCED_RUN_ROWS,
        "columns": list(columns),
        "batch_format": batch_format,
    }
    if not _maps_in_workers(num_proc) or not len(dataset):
        mapped = coordinated_map(
            source, map_fn, desc=desc, num_proc=num_proc, cache_key_extras=cache_key_extras, **map_kwargs
        )
        return _with_transmitted_format(mapped, dataset)
    costs = np.asarray(row_costs, dtype=np.float64)
    if costs.shape != (len(dataset),) or not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError(
            f"row_costs holds {costs.size} values for {len(dataset)} rows, or one negative or not finite: a balanced "
            f"map needs one non-negative cost per row, or it drops or repeats rows."
        )
    operation_name = f"map operation ({desc})"
    reject_self_capturing_fn(map_fn, num_proc, operation_name)
    cache_file_name = _resolve_cache_file_name("map", map_fn, source, desc, map_kwargs, cache_key_extras)
    runs = _balanced_runs(costs, _BALANCED_RUN_ROWS, _MAP_BATCH_ROWS)
    num_proc = max(1, min(num_proc, len(runs)))  # no idle worker, and no datasets warning about one
    run_map = _ShippedOnceCallable(
        functools.partial(_map_runs, rows=_formatted_columns(source, columns), map_fn=map_fn), None, cache_file_name
    )

    def map_runs(**operation_kwargs) -> Dataset:
        # A call takes about a default batch of rows; where the calls cut a worker's runs changes no row.
        return runs.map(
            run_map,
            batched=True,
            batch_size=max(1, _MAP_BATCH_ROWS // _BALANCED_RUN_ROWS),
            remove_columns=["start", "stop"],
            desc=desc,
            **operation_kwargs,
        )

    mapped = coordinated_dataset_operation(
        map_runs, dataset=dataset, operation_name=operation_name, num_proc=num_proc, cache_file_name=cache_file_name
    )
    return _with_transmitted_format(mapped, dataset)


def _pack_batches(batch_starts: pa.Table, rows: Dataset, seq_length: int, strategy: str) -> pa.Table:
    """Packed rows of each ``_MAP_BATCH_ROWS``-row batch from a ``batch_start``, packed alone as in TRL's map."""
    packer = _TRL_PACKERS[strategy]
    starts = batch_starts.column("batch_start").to_pylist()
    return pa.concat_tables([packer(rows[start : start + _MAP_BATCH_ROWS], seq_length) for start in starts])


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse. Workers pack whole
    batches, so rows match TRL's single-process pack at any worker count. ``num_proc`` caps the workers, one per share
    of the batches or of the token lists, whichever gives more, so a small pack runs in process. The packed rows carry
    no ``attention_mask``: the packing collator builds its own and drops it."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    if seq_length < 1:
        raise ValueError(
            f"Cannot pack the {split} split to seq_length {seq_length}: a packed row holds at least one token. Set "
            f"max_length to the row's token budget."
        )
    operation_name = f"packing the {split} split"
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    # Workers split the map's input contiguously at any boundary, so its rows are the batches, never the documents.
    batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(dataset), _MAP_BATCH_ROWS))})
    # No worker without a share of the batches or of the lists, and none idle, which datasets warns about.
    shares = max(len(batch_starts) // _PACK_BATCHES_PER_WORKER, documents.data.nbytes // _PACK_BYTES_PER_WORKER)
    num_proc = max(1, min(num_proc, len(batch_starts), shares))
    pack = functools.partial(
        _pack_batches, rows=documents.with_format("arrow"), seq_length=seq_length, strategy=strategy
    )
    if _maps_in_workers(num_proc):
        pack = _ShippedOnceCallable(pack, None, cache_file_name)

    def pack_rows(**operation_kwargs) -> Dataset:
        if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
            raise ValueError(f"Cannot pack the {split} split: it has no rows.")
        return batch_starts.with_format("arrow").map(
            pack, batched=True, batch_size=1, remove_columns=["batch_start"], desc=operation_name, **operation_kwargs
        )

    packed = coordinated_dataset_operation(
        pack_rows, dataset=dataset, operation_name=operation_name, num_proc=num_proc, cache_file_name=cache_file_name
    )
    # TRL's own restore: the input's format, its format columns joined by the ones the packer added.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
