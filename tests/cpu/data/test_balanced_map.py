#!/usr/bin/env python
"""A balanced coordinated map cuts the rows into runs of about equal cost, which datasets deals out to the workers in
equal counts, and writes the rows the plain batched map writes, in order, at any worker count and on a resume. Inside
the scratch scope, coordinated maps name their files without reading a captured tokenizer's state."""

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline import map_cache_key
from halo.data.pipeline.coordinated_map import (
    _balanced_runs,
    coordinated_balanced_map,
    coordinated_map,
    scratch_dataset_maps,
)
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from tests.common.tiny_models import word_level_tokenizer

_WORKERS = 4


def _lengths(batch):
    """Row-separable: each text's length and words, read off the ``text`` column alone."""
    texts = batch.get("text")
    texts = [] if texts is None else texts
    return {"length": [len(text) for text in texts], "words": [text.split() for text in texts]}


def _lengths_table(batch):
    """The same rows returned as an Arrow table, as the text bake's map returns them."""
    return pa.table(_lengths(batch))


def _lengths_of_arrow(batch):
    """``_lengths`` of an Arrow batch, refusing any other."""
    assert isinstance(batch, pa.Table), type(batch)
    return _lengths(batch.to_pydict())


def _lengths_of_either(batch):
    return _lengths(batch.to_pydict() if isinstance(batch, pa.Table) else batch)


def _ids(batch):
    return {"id": batch["id"]}


def _skewed_texts(rows: int = 600) -> Dataset:
    """Heavy documents bunched at the start, as one long-document stretch of a corpus gives equal-row shards."""
    sizes = np.where(np.arange(rows) < rows // 10, 300, 3) + np.arange(rows) % 3
    return Dataset.from_dict({"id": list(range(rows)), "text": [" ".join(["w"] * int(size)) for size in sizes]})


def _costs(dataset: Dataset) -> np.ndarray:
    return np.array([len(text) for text in dataset.to_dict()["text"]]) + 1


def test_balanced_runs_cover_the_rows_in_order_and_even_out_any_worker_count():
    costs = np.array([50.0] * 100 + [1.0] * 9900)
    runs = _balanced_runs(costs, run_rows=100, max_rows=1000).to_dict()
    starts, stops = np.array(runs["start"]), np.array(runs["stop"])

    assert starts[0] == 0 and stops[-1] == len(costs) and (starts[1:] == stops[:-1]).all()
    run_costs = np.array([costs[start:stop].sum() for start, stop in zip(starts, stops, strict=True)])
    assert np.abs(run_costs - costs.sum() / len(run_costs)).max() <= costs.max()
    for workers in (2, 4, 16):
        # datasets' split of the runs: equal counts, the remainder to the first workers.
        counts = [len(run_costs) // workers + (w < len(run_costs) % workers) for w in range(workers)]
        shares = [chunk.sum() for chunk in np.split(run_costs, np.cumsum(counts)[:-1])]
        assert max(shares) <= costs.sum() / workers + run_costs.max()
        equal_rows = [chunk.sum() for chunk in np.array_split(costs, workers)]
        assert max(shares) < max(equal_rows)  # the heavy rows no longer land on one worker


def test_balanced_runs_are_never_empty_or_longer_than_the_cap():
    """One row heavier than a run's share would cut empty runs, and a stretch of near-empty rows one huge call."""
    costs = np.array([1e6] + [1.0] * 5000)
    runs = _balanced_runs(costs, run_rows=64, max_rows=500).to_dict()
    lengths = np.array(runs["stop"]) - np.array(runs["start"])
    assert lengths.min() >= 1 and lengths.max() <= 500 and lengths.sum() == len(costs)


@pytest.mark.parametrize(
    ("map_fn", "batch_format"),
    [(_lengths, None), (_lengths_table, None), (_lengths_of_arrow, "arrow")],
    ids=["dict-batches", "arrow-tables", "arrow-batches"],
)
def test_balanced_map_writes_the_plain_maps_rows_at_any_worker_count(monkeypatch, tmp_path, map_fn, batch_format):
    dataset = _skewed_texts()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "plain"))
    plain = coordinated_map(
        dataset if batch_format is None else dataset.with_format(batch_format),
        map_fn,
        desc="lengths",
        num_proc=1,
        batched=True,
        remove_columns=dataset.column_names,
    )
    balanced = {}
    for workers in (1, _WORKERS):
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"balanced-{workers}"))
        balanced[workers] = coordinated_balanced_map(
            dataset,
            map_fn,
            row_costs=_costs(dataset),
            columns=["text"],
            desc="lengths",
            num_proc=workers,
            batch_format=batch_format,
        )

    for result in balanced.values():
        assert result.to_dict() == plain.to_dict()
    assert getattr(balanced[1], CACHE_KEY_ATTR) == getattr(balanced[_WORKERS], CACHE_KEY_ATTR)
    assert getattr(balanced[1], CACHE_KEY_ATTR) != getattr(plain, CACHE_KEY_ATTR)


def test_a_balanced_map_never_completes_a_plain_maps_shards(monkeypatch, tmp_path):
    """A plain multi-worker map's shards hold equal row counts and a balanced map's equal-cost runs: under one cache
    name, a balanced map resuming a killed plain one would join shards cut two ways and lose rows."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    rows = 4000
    dataset = Dataset.from_dict({"id": list(range(rows))})
    coordinated_map(dataset, _ids, desc="shared", num_proc=_WORKERS, batched=True, remove_columns=["id"])
    for lost in sorted(tmp_path.rglob(f"*_of_{_WORKERS:05d}.arrow"))[1:3]:
        lost.unlink()

    costs = np.where(np.arange(rows) < rows // 10, 300.0, 3.0)
    balanced = coordinated_balanced_map(dataset, _ids, costs, ["id"], desc="shared", num_proc=_WORKERS)

    assert balanced.to_dict()["id"] == list(range(rows))


@pytest.mark.parametrize(
    "formatting",
    [
        {"type": "numpy"},
        {"type": None, "columns": ["id"]},
        {"type": "numpy", "columns": ["text"], "output_all_columns": True},
    ],
    ids=["numpy", "listing-other-columns", "numpy-listing-text"],
)
def test_balanced_map_reads_and_returns_the_format_a_plain_map_does(monkeypatch, tmp_path, formatting):
    """A map formats every column it hands over, whatever the format lists, and gives its output the source's format."""
    dataset = _skewed_texts(300).with_format(**formatting)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "plain"))
    plain = coordinated_map(
        dataset, _lengths, desc="fmt", num_proc=1, batched=True, remove_columns=dataset.column_names
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "balanced"))

    balanced = coordinated_balanced_map(dataset, _lengths, _costs(dataset), ["text"], desc="fmt", num_proc=_WORKERS)

    assert (balanced.format, balanced._format_columns) == (plain.format, plain._format_columns)
    assert balanced.with_format(None).to_dict() == plain.with_format(None).to_dict()


@pytest.mark.parametrize("workers", [1, _WORKERS], ids=["in-process", "workers"])
def test_a_balanced_map_hands_the_batch_format_asked_and_returns_the_sources(monkeypatch, tmp_path, workers):
    dataset = _skewed_texts(300).with_format("numpy")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    plain = coordinated_balanced_map(dataset, _lengths, _costs(dataset), ["text"], desc="fmt", num_proc=workers)

    arrow = coordinated_balanced_map(
        dataset, _lengths_of_arrow, _costs(dataset), ["text"], desc="fmt", num_proc=workers, batch_format="arrow"
    )

    assert (arrow.format, arrow._format_columns) == (plain.format, plain._format_columns)
    assert arrow.with_format(None).to_dict() == plain.with_format(None).to_dict()


@pytest.mark.parametrize("workers", [1, _WORKERS], ids=["in-process", "workers"])
def test_the_batch_format_a_balanced_map_reads_enters_its_cache_name(monkeypatch, tmp_path, workers):
    """The same map_fn can write other rows from another format's batches. A dataset read from files is named by
    those files, which its format leaves as they are."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    _skewed_texts(100).save_to_disk(str(tmp_path / "texts"))
    dataset = Dataset.load_from_disk(str(tmp_path / "texts"))
    stamps = {
        getattr(
            coordinated_balanced_map(
                dataset, _lengths_of_either, _costs(dataset), ["text"], desc="fmt", num_proc=workers, batch_format=fmt
            ),
            CACHE_KEY_ATTR,
        )
        for fmt in (None, "arrow")
    }
    assert len(stamps) == 2


def test_the_columns_a_balanced_map_reads_enter_its_cache_name(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    dataset = _skewed_texts(100)
    stamps = {
        getattr(
            coordinated_balanced_map(dataset, _lengths, _costs(dataset), columns, desc="cols", num_proc=2),
            CACHE_KEY_ATTR,
        )
        for columns in (["text"], ["text", "id"])
    }
    assert len(stamps) == 2


def test_two_sources_of_one_shape_never_share_a_cache_entry(monkeypatch, tmp_path):
    """The runs dataset holds only row ranges, so the name must come from the source, or the second map would read
    the first one's rows back."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    first, second = (Dataset.from_dict({"text": [text] * 50}) for text in ("x y", "y x z"))

    mapped = [
        coordinated_balanced_map(source, _lengths, np.ones(50), ["text"], desc="shape", num_proc=2)
        for source in (first, second)
    ]

    assert mapped[1].to_dict()["words"] == [["y", "x", "z"]] * 50
    assert getattr(mapped[0], CACHE_KEY_ATTR) != getattr(mapped[1], CACHE_KEY_ATTR)


def test_a_cache_resumed_at_another_worker_count_holds_every_row_once(monkeypatch, tmp_path):
    """A map killed part way leaves some of its shard files, and datasets resumes them at the new worker count: the
    rows are right only when the runs do not follow the worker count."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    rows = 4000
    dataset = Dataset.from_dict({"id": list(range(rows))})
    costs = np.where(np.arange(rows) < rows // 10, 300.0, 3.0)
    coordinated_balanced_map(dataset, _ids, costs, ["id"], desc="resume", num_proc=_WORKERS)
    shards = sorted(tmp_path.rglob(f"*_of_{_WORKERS:05d}.arrow"))
    assert len(shards) == _WORKERS
    for lost in shards[1:3]:
        lost.unlink()

    resumed = coordinated_balanced_map(dataset, _ids, costs, ["id"], desc="resume", num_proc=2)

    assert resumed.to_dict()["id"] == list(range(rows))


@pytest.mark.parametrize(
    "costs",
    [np.ones(9), np.array([1.0] * 9 + [-1.0]), np.array([1.0] * 9 + [np.nan])],
    ids=["one-short", "negative", "not-a-number"],
)
def test_row_costs_that_do_not_fit_the_rows_are_refused(monkeypatch, tmp_path, costs):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    with pytest.raises(ValueError, match="one non-negative cost per row"):
        coordinated_balanced_map(
            Dataset.from_dict({"text": ["a"] * 10}), _lengths, costs, ["text"], desc="c", num_proc=2
        )


def test_maps_in_the_scratch_scope_name_their_files_without_the_content_key(monkeypatch, tmp_path):
    """No later run reads the scope's files, so their names skip the content key, which serializes the tokenizer, and
    each map still reads only the file it wrote: datasets loads one already there under its name."""
    read = []
    content_signature = map_cache_key._tokenizer_content_sig
    monkeypatch.setattr(
        map_cache_key, "_tokenizer_content_sig", lambda val: read.append(val) or content_signature(val)
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = word_level_tokenizer(["w"])
    dataset = _skewed_texts()

    def words(batch):
        return {"words": [len(tokenizer(text)["input_ids"]) for text in batch["text"]]}

    def letters(batch):
        return {"letters": [len(text) for text in batch["text"]]}

    with scratch_dataset_maps(str(tmp_path / "scratch")):
        balanced = coordinated_balanced_map(dataset, words, _costs(dataset), ["text"], "words", num_proc=_WORKERS)
        plain = coordinated_map(dataset, words, batched=True, num_proc=1)
        other = coordinated_map(dataset, letters, batched=True, num_proc=1)
    assert not read
    assert balanced["words"] == plain["words"] == [len(text.split()) for text in dataset["text"]]
    assert other.column_names == [*dataset.column_names, "letters"], "a map in the scope read another map's file"
    assert other["letters"] == [len(text) for text in dataset["text"]]
    coordinated_map(dataset, words, batched=True, num_proc=1)
    assert read == [tokenizer], "outside the scope a map's name holds the tokenizer's content"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
