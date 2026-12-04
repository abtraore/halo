#!/usr/bin/env python
"""``coordinated_pack`` and its rank-stable cache id (:func:`halo.data.pipeline.coordinated_map.coordinated_pack`).
Its rows cannot depend on the worker count, since TRL packs each 1000-row batch alone; its file name stays stable
though HF's ``_fingerprint`` diverges across ranks after the upstream map+filter chain."""

from __future__ import annotations

import os
import random
import tempfile
from typing import get_args

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from trl.data_utils import _pack_bfd, pack_dataset

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import _TRL_PACKERS, _bfd_bins, _pack_bfd_by_lengths, coordinated_pack
from halo.data.pipeline.map_cache_key import _RENDER_LIBRARY_VERSIONS, rank_stable_dataset_id, stamp_cache_key
from halo.data.preprocessed.metadata import _PackingStrategy

# Not a multiple of the 1000-row batch, so any contiguous worker split lands inside a batch.
_DOCUMENTS = 2_503
_SEQ_LENGTH = 64


def _on_disk_dataset(dirpath: str, data: dict, fingerprint: str) -> Dataset:
    ds = Dataset.from_dict(data)
    ds.save_to_disk(dirpath)
    reloaded = Dataset.load_from_disk(dirpath)
    # Force another ``_fingerprint`` to mimic ranks that read the same shards and diverge after upstream operations.
    reloaded._fingerprint = fingerprint
    return reloaded


def test_same_cache_files_same_id_across_fingerprints() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        rank0 = _on_disk_dataset(tmp, {"x": list(range(16))}, fingerprint="rank0-fp")
        rank1 = _on_disk_dataset(tmp, {"x": list(range(16))}, fingerprint="rank1-fp")
        assert rank0._fingerprint != rank1._fingerprint, f"{rank0._fingerprint!r} vs {rank1._fingerprint!r}"
        assert rank_stable_dataset_id(rank0) == rank_stable_dataset_id(rank1), (
            f"{rank_stable_dataset_id(rank0)!r} vs {rank_stable_dataset_id(rank1)!r}"
        )


def test_different_cache_files_different_id() -> None:
    with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
        ds_a = _on_disk_dataset(tmp_a, {"x": list(range(16))}, fingerprint="fp")
        ds_b = _on_disk_dataset(tmp_b, {"x": list(range(32))}, fingerprint="fp")
        assert rank_stable_dataset_id(ds_a) != rank_stable_dataset_id(ds_b), "different shards → different ids"


def test_in_memory_fallback() -> None:
    ds = Dataset.from_dict({"x": [1, 2, 3]})
    ds._fingerprint = "manual-fp"
    assert rank_stable_dataset_id(ds) == "manual-fp", "in-memory fallback uses _fingerprint"


def test_in_memory_fallback_default() -> None:
    """Missing ``_fingerprint`` falls back to the sentinel string."""

    class _Bare:
        cache_files = []

    assert rank_stable_dataset_id(_Bare()) == "nofp", "missing _fingerprint → 'nofp'"


def test_toolkit_stamp_wins_over_cache_files() -> None:
    """HF's ``cache_files`` differs between the rank that wrote a ``.map(num_proc=64)`` cache and those that loaded
    it, defeating inference. The stamp set inside :func:`coordinated_dataset_operation` is the source of truth."""
    with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
        # Different shards and fingerprints with the same stamp: the stamp wins.
        rank_writer = _on_disk_dataset(tmp_a, {"x": list(range(16))}, fingerprint="writer-fp")
        rank_loader = _on_disk_dataset(tmp_b, {"x": list(range(16))}, fingerprint="loader-fp")
        stamp_cache_key(rank_writer, "cache-deadbeefcafebabe.arrow")
        stamp_cache_key(rank_loader, "cache-deadbeefcafebabe.arrow")
        writer_files = sorted(cf["filename"] for cf in rank_writer.cache_files)
        loader_files = sorted(cf["filename"] for cf in rank_loader.cache_files)
        assert writer_files != loader_files, "test setup: cache_files diverge between simulated writer/loader"
        assert rank_stable_dataset_id(rank_writer) == rank_stable_dataset_id(rank_loader), (
            "toolkit stamp overrides cache_files + _fingerprint"
        )
        assert rank_stable_dataset_id(rank_writer) == "cache-deadbeefcafebabe.arrow", (
            "stamp value is the cache_file_name itself"
        )


@pytest.fixture
def documents(tmp_path, monkeypatch) -> Dataset:
    """On-disk token rows of mixed lengths: empty documents, short ones and ones longer than a packed row."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(0)
    long_documents = rng.random(_DOCUMENTS) < 0.1
    lengths = np.where(
        long_documents, rng.integers(_SEQ_LENGTH, 3 * _SEQ_LENGTH, _DOCUMENTS), rng.integers(0, 40, _DOCUMENTS)
    )
    ids = [rng.integers(1, 1000, n).tolist() for n in lengths]
    Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]}).save_to_disk(
        str(tmp_path / "documents")
    )
    return Dataset.load_from_disk(str(tmp_path / "documents"))


def _rows(dataset: Dataset) -> list[dict]:
    return dataset.with_format(None)[:]


@pytest.mark.parametrize("strategy", get_args(_PackingStrategy))
def test_the_pack_is_trls_single_process_pack_at_any_worker_count(documents, tmp_path, monkeypatch, strategy):
    """Rows, features and format equal TRL's one-process pack at 1, 2 and 3 workers, less the attention_mask the
    collator would drop. TRL's own map at 3 workers packs other rows on this input, so a forwarded worker count
    would fail."""
    uncached = {"keep_in_memory": True}
    reference = pack_dataset(documents, _SEQ_LENGTH, strategy, map_kwargs=uncached).remove_columns("attention_mask")
    # The one column halo adds: wrapped rows carry the document lengths TRL's packer leaves out.
    halo_columns = ["seq_lengths"] if strategy == "wrapped" else []
    parallel_trl = pack_dataset(documents, _SEQ_LENGTH, strategy, map_kwargs={**uncached, "num_proc": 3})
    assert _rows(parallel_trl.remove_columns("attention_mask")) != _rows(reference), (
        "control: the input must be batch-boundary sensitive"
    )

    monkeypatch.setattr(coordinated_map, "_PACK_BYTES_PER_WORKER", 1)  # every worker count stands
    for num_proc in (1, 2, 3):
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-{strategy}-{num_proc}"))
        packed = coordinated_pack(documents, _SEQ_LENGTH, strategy, num_proc=num_proc)
        assert "attention_mask" not in packed.column_names, f"{strategy}: packed rows store an all-ones mask"
        trl_columns = packed.remove_columns(halo_columns)
        assert _rows(trl_columns) == _rows(reference), f"{strategy} at num_proc={num_proc} packed other rows than TRL"
        assert trl_columns.features == reference.features, f"{strategy} at num_proc={num_proc}: {packed.features}"
        assert packed.format["type"] == reference.format["type"], f"{strategy} at num_proc={num_proc}: {packed.format}"


def _random_batch(rng: random.Random) -> tuple[pa.Table, int]:
    """A batch as datasets hands a map one, with a length to pack it to: a few rows or most of a full batch, rows
    empty, null, tied and over the length, or now and then only empty and null ones or only ones short of the length,
    a second list column of another width, plain or large lists, sliced out of a longer table in one chunk or two."""
    seq_length = rng.choice([1, 2, 3, 5, 8, 16, 64])
    rows = coordinated_map._MAP_BATCH_ROWS if rng.random() < 0.1 else rng.randint(1, 60)
    lengths = [
        rng.choice([0, 1, 2, 3, seq_length, seq_length + 1, 2 * seq_length + 1, rng.randint(0, 3 * seq_length)])
        for _ in range(rows)
    ]
    if rng.random() < 0.05:
        lengths = [0] * rows
    elif rng.random() < 0.3:  # no row fills a bin alone, so even the first bin waits on a free space
        lengths = [min(length, seq_length - 1) for length in lengths]
    ids = [[rng.randint(0, 99) for _ in range(length)] for length in lengths]
    large = rng.random() < 0.3
    batch = pa.table(
        {
            "input_ids": pa.array(
                [None if not row and rng.random() < 0.3 else row for row in ids],
                type=pa.large_list(pa.int64()) if large else pa.list_(pa.int32()),
            ),
            "labels": pa.array(
                [[-token for token in row] for row in ids],
                type=pa.large_list(pa.int64()) if large else pa.list_(pa.int64()),
            ),
        }
    ).slice(rng.randint(0, len(lengths) // 3))
    if rng.random() < 0.5:  # its lists start past the first value of their buffers
        return batch, seq_length
    half = len(batch) // 2
    chunks = [*batch.slice(0, half).to_batches(), *batch.slice(half).to_batches()]
    return pa.Table.from_batches(chunks, schema=batch.schema), seq_length


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_bfd_packs_trls_rows_from_the_row_lengths(overflow):
    """TRL's own packer gives the rows, bins, ``seq_lengths`` and types. Where a batch holds no non-empty row, TRL's
    take of no row raises, and the batch packs to no row."""
    rng, without_rows, waiting = random.Random(0), 0, 0
    for case in range(300):
        batch, seq_length = _random_batch(rng)
        waiting += 0 < max((len(row) for row in batch.column(0).to_pylist() if row), default=0) < seq_length
        packed = _pack_bfd_by_lengths(batch, seq_length, overflow)
        try:
            expected = _pack_bfd(batch, seq_length, overflow)
        except pa.ArrowNotImplementedError:
            assert len(packed) == 0 and packed.column_names == [*batch.column_names, "seq_lengths"], f"case {case}"
            without_rows += 1
            continue
        assert packed.schema == expected.schema, f"case {case}: {packed.schema} against TRL's {expected.schema}"
        assert packed.equals(expected), f"case {case}: {packed.to_pydict()} against TRL's {expected.to_pydict()}"
    assert 0 < without_rows < 300, "control: some batches, not all, must hold no non-empty row"
    assert waiting, "control: some batches must hold no row that fills a bin alone"


def test_bfd_refuses_an_item_longer_than_its_bins():
    """An item past ``seq_length`` fits no bin, and a bin opened for it would hold more than ``seq_length``."""
    with pytest.raises(ValueError, match="9 tokens is longer than seq_length=8"):
        _bfd_bins(np.array([3, 9, 1]), 8)


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_bfd_refuses_offsets_that_run_past_their_values(overflow):
    """A damaged Arrow file reads back unchecked: offsets past its values raise, where an unchecked flatten would read
    past them."""
    rows = pa.table({"input_ids": pa.array([[1, 2], [3]], type=pa.list_(pa.int32()))})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, rows.schema) as writer:
        writer.write_table(rows)
    stream, offsets = bytearray(sink.getvalue().to_pybytes()), np.array([0, 2, 3], dtype=np.int32).tobytes()
    assert stream.count(offsets) == 1, "control: the stream must hold the offsets once"
    at = stream.find(offsets)
    stream[at : at + len(offsets)] = np.array([0, 2, 5], dtype=np.int32).tobytes()  # the last row ends past the values
    damaged = pa.ipc.open_stream(pa.py_buffer(bytes(stream))).read_all()
    with pytest.raises(pa.ArrowInvalid, match="out of bounds"):
        _pack_bfd_by_lengths(damaged, 8, overflow)


def test_wrapped_rows_carry_the_lengths_of_their_documents(documents, tmp_path, monkeypatch):
    """Each row's ``seq_lengths`` sum to its length and cut the row exactly where its source documents end, so the
    packing collator isolates them."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    packed = _rows(coordinated_pack(documents, _SEQ_LENGTH, "wrapped", num_proc=2))
    row_lengths = packed["seq_lengths"]
    assert [sum(pieces) for pieces in row_lengths] == [len(ids) for ids in packed["input_ids"]]
    assert all(length > 0 for pieces in row_lengths for length in pieces), "an empty document became a piece"
    assert any(len(pieces) > 1 for pieces in row_lengths), "control: the input must hold several documents a row"

    # The first source batch fills the first rows: their boundaries are its document ends and the row edges.
    first_batch = [len(ids) for ids in _rows(documents)["input_ids"][:1000]]
    full_rows = sum(first_batch) // _SEQ_LENGTH
    consumed = full_rows * _SEQ_LENGTH
    boundaries = {
        row_start + end
        for row_start, pieces in zip(range(0, consumed, _SEQ_LENGTH), row_lengths[:full_rows], strict=True)
        for end in np.cumsum(pieces).tolist()
    }
    document_ends = {end for end in np.cumsum(first_batch).tolist() if 0 < end <= consumed}
    assert boundaries == document_ends | set(range(_SEQ_LENGTH, consumed + 1, _SEQ_LENGTH)), "pieces cut elsewhere"


def test_a_follower_at_another_worker_count_reads_the_writers_cache(documents, tmp_path, monkeypatch):
    """The load rank's pack at 3 workers is what a follower at 1 or 2 workers loads: no new cache file."""
    monkeypatch.setattr(coordinated_map, "_PACK_BYTES_PER_WORKER", 1)  # every worker count stands
    cache = tmp_path / "cache"
    written = coordinated_pack(documents, _SEQ_LENGTH, "bfd_split", num_proc=3)
    files = set(os.listdir(cache))
    for num_proc in (1, 2):
        follower = coordinated_pack(documents, _SEQ_LENGTH, "bfd_split", num_proc=num_proc)
        assert set(os.listdir(cache)) == files, f"num_proc={num_proc} repacked: {set(os.listdir(cache)) - files}"
        assert _rows(follower) == _rows(written)
        assert rank_stable_dataset_id(follower) == rank_stable_dataset_id(written)


def test_a_pack_takes_a_worker_per_share_of_its_batches_or_its_token_lists(documents, monkeypatch):
    """One worker per whole share of the batches or of the token lists, whichever gives more, the ``attention_mask``
    the pack drops not counted, and at least one, at most ``num_proc`` and one per batch: this small pack runs in
    process at the default shares."""
    handed = []
    operation = coordinated_map.coordinated_dataset_operation

    def recording_operation(*args, **kwargs):
        handed.append(kwargs["num_proc"])
        return operation(*args, **kwargs)

    monkeypatch.setattr(coordinated_map, "coordinated_dataset_operation", recording_operation)
    lists = documents.remove_columns("attention_mask").data.nbytes
    coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=3)
    # (batches, bytes) per worker and the count asked for, over the pack's 3 batches.
    for batches, size, num_proc in (
        (2, lists // 2 + 1, 3),
        (2, lists // 2, 3),
        (1, lists + 1, 3),
        (1, lists + 1, 2),
        (4, 1, 4),
    ):
        monkeypatch.setattr(coordinated_map, "_PACK_BATCHES_PER_WORKER", batches)
        monkeypatch.setattr(coordinated_map, "_PACK_BYTES_PER_WORKER", size)
        coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=num_proc)
    assert handed == [1, 1, 2, 3, 2, 3], f"workers for shares of the {lists}-byte lists in 3 batches: {handed}"


def test_a_cached_pack_that_stored_the_mask_is_not_served(documents, tmp_path):
    """The shared cache holds what a pack that stored the ``attention_mask`` wrote for this input, under that pack's
    name (no column-set term): the pack writes its own rows rather than serve that layout."""
    cache = tmp_path / "cache"
    os.makedirs(cache)
    stored_mask = (
        cache / f"packed_bfd_{_SEQ_LENGTH}_{rank_stable_dataset_id(documents)}_train_{_RENDER_LIBRARY_VERSIONS}.arrow"
    )
    pack_dataset(documents, _SEQ_LENGTH, "bfd", map_kwargs={"cache_file_name": str(stored_mask)})
    assert stored_mask.exists(), "control: the mask-storing pack must be in the cache"

    packed = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=1)

    assert "attention_mask" not in packed.column_names, "served a cached pack that stored the mask"
    reference = pack_dataset(documents, _SEQ_LENGTH, "bfd", map_kwargs={"keep_in_memory": True})
    assert _rows(packed) == _rows(reference.remove_columns("attention_mask"))


def test_an_empty_split_is_refused_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    empty = Dataset.from_dict({"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}).select([])
    with pytest.raises(ValueError, match="Cannot pack the eval split: it has no rows"):
        coordinated_pack(empty, _SEQ_LENGTH, "wrapped", split="eval", num_proc=2)


def test_the_pack_runs_exactly_the_strategies_a_bake_accepts():
    assert sorted(_TRL_PACKERS) == sorted(get_args(_PackingStrategy))


def test_an_unknown_strategy_is_refused_by_name(documents):
    with pytest.raises(ValueError, match="best_fit"):
        coordinated_pack(documents, _SEQ_LENGTH, "best_fit")


@pytest.mark.parametrize("seq_length", [0, -1])
@pytest.mark.parametrize("strategy", sorted(_TRL_PACKERS))
def test_a_length_under_one_token_is_refused(documents, strategy, seq_length):
    """Refused before any packer runs: one would write rows of no token, the others raise from their arithmetic."""
    with pytest.raises(ValueError, match=f"seq_length {seq_length}: a packed row holds at least one token"):
        coordinated_pack(documents, seq_length, strategy)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
