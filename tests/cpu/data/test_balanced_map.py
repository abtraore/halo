#!/usr/bin/env python
"""A balanced coordinated map cuts the rows into runs of about equal cost, which datasets deals out to the workers in
equal counts, and writes the rows the plain batched map writes, in order, at any worker count and on a resume."""

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import _balanced_runs, coordinated_balanced_map, coordinated_map
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR

_WORKERS = 4


def _lengths(batch):
    """Row-separable: each text's length and words, read off the ``text`` column alone."""
    texts = batch.get("text") or []
    return {"length": [len(text) for text in texts], "words": [text.split() for text in texts]}


def _lengths_table(batch):
    """The same rows returned as an Arrow table, as the text bake's map returns them."""
    return pa.table(_lengths(batch))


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
    runs = _balanced_runs(costs, run_rows=100).to_dict()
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


@pytest.mark.parametrize("map_fn", [_lengths, _lengths_table], ids=["dict-batches", "arrow-tables"])
def test_balanced_map_writes_the_plain_maps_rows_at_any_worker_count(monkeypatch, tmp_path, map_fn):
    dataset = _skewed_texts()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "plain"))
    plain = coordinated_map(
        dataset, map_fn, desc="lengths", num_proc=1, batched=True, remove_columns=dataset.column_names
    )
    balanced = {}
    for workers in (1, _WORKERS):
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"balanced-{workers}"))
        balanced[workers] = coordinated_balanced_map(
            dataset, map_fn, row_costs=_costs(dataset), columns=["text"], desc="lengths", num_proc=workers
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


@pytest.mark.parametrize("costs", [np.ones(9), np.array([1.0] * 9 + [-1.0])], ids=["one-short", "negative"])
def test_row_costs_that_do_not_fit_the_rows_are_refused(monkeypatch, tmp_path, costs):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    with pytest.raises(ValueError, match="one non-negative cost per row"):
        coordinated_balanced_map(
            Dataset.from_dict({"text": ["a"] * 10}), _lengths, costs, ["text"], desc="c", num_proc=2
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
