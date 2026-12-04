#!/usr/bin/env python
"""``patch_datasets_result_wait``: datasets' parallel operations on a forked pool read their workers' results until
every job has returned, not until a read of the empty queue times out after the last one. Every result arrives, a job's
error raises once every job has returned, even one the pool cannot rebuild or whose end marker cannot be queued, a dead
worker raises, a pool that does not fork keeps datasets' reader, and a coordinated map reads through the patched one."""

import os
import threading
import types

import multiprocess
import pytest
from datasets import Dataset
from datasets import arrow_dataset as hf_arrow_dataset
from datasets.utils import py_utils as hf_py_utils

from halo.data.pipeline import coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import (
    _read_until_every_job_returns,
    coordinated_map,
    patch_datasets_result_wait,
)

# Long enough for any read here to end, short enough that a read which never ends fails the test instead of hanging it.
_READ_DEADLINE_S = 20


class _Unpicklable:
    def __reduce__(self):
        raise TypeError("this argument cannot be pickled")


def _results(count: int, fail: bool = False, argument=None):
    yield from range(count)
    if fail:
        raise ValueError("the job failed")


def _dying():
    yield from ()
    os._exit(1)


class _KeywordOnlyError(Exception):
    """An error pickle cannot rebuild, as its constructor takes no positional argument."""

    def __init__(self, *, url: str):
        super().__init__(f"{url} answered 503")


def _raising_an_error_with_a_cause():
    yield 0
    try:
        raise OSError("could not read the shard")
    except OSError as error:
        raise ValueError("invalid row") from error


def _raising_an_error_the_pool_cannot_rebuild():
    yield 0
    raise _KeywordOnlyError(url="https://images.example/1.png")


class _MarkerThatCannotBeQueued:
    def __reduce__(self):
        raise TypeError("this end marker cannot be pickled")


def _failing_where_no_end_marker_can_be_queued():
    coordinated_map_module._JobReturned = _MarkerThatCannotBeQueued  # in the worker's own copy of the module
    yield 0
    raise ValueError("the job failed")


class _PoolLosingItsWorkerAfterTheEndMarker:
    """A forked pool whose job queues its results and end marker, then loses its worker before the pool learns that the
    job returned: the job is never ready, and the pool replaces the worker while the reader waits on the job."""

    _ctx = multiprocess.get_context("fork")

    def __init__(self):
        self._pool = [types.SimpleNamespace(pid=1)]

    def apply_async(self, func, args):
        func(*args)
        return self

    def ready(self) -> bool:
        return False

    def wait(self, timeout: float) -> None:
        self._pool = [types.SimpleNamespace(pid=2)]


def _twice(batch):
    return {"twice": [2 * i for i in batch["id"]]}


def _read(pool, func, kwargs_iterable) -> tuple[list, Exception | None]:
    """The results the reader yields and the error it raises, read in a thread that must end within the deadline."""
    results, errors = [], []

    def read() -> None:
        try:
            for result in _read_until_every_job_returns(pool, func, kwargs_iterable=kwargs_iterable):
                results.append(result)
        except Exception as error:
            errors.append(error)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(_READ_DEADLINE_S)
    assert not reader.is_alive(), f"the reads had not ended after {_READ_DEADLINE_S} s"
    return results, (errors or [None])[0]


@pytest.fixture
def pool():
    with multiprocess.get_context("fork").Pool(2) as workers:
        yield workers


def test_the_reads_end_once_every_job_has_returned(pool, monkeypatch):
    """Each read of the empty queue waits longer than the deadline, so a read that ends only when one times out fails.
    Two workers take the third job only after a first job's marker, so reads that end at the first marker miss rows."""
    monkeypatch.setattr(coordinated_map_module, "_RESULT_POLL_S", 2 * _READ_DEADLINE_S)
    results, error = _read(pool, _results, [{"count": 3}, {"count": 2}, {"count": 1}])
    assert error is None
    assert sorted(results) == [0, 0, 0, 1, 1, 2]


def test_a_job_error_raises_after_every_result(pool, monkeypatch):
    """A job that raises still queues its end marker, so the reads end without waiting on the empty queue."""
    monkeypatch.setattr(coordinated_map_module, "_RESULT_POLL_S", 2 * _READ_DEADLINE_S)
    results, error = _read(pool, _results, [{"count": 2, "fail": True}, {"count": 1}])
    assert isinstance(error, ValueError) and str(error) == "the job failed"
    assert sorted(results) == [0, 0, 1]


def test_a_job_the_pool_cannot_hand_to_a_worker_raises_after_every_result(pool):
    """The pool fails such a job without running it, so no end marker ever comes for it."""
    results, error = _read(pool, _results, [{"count": 2}, {"count": 1, "argument": _Unpicklable()}])
    assert isinstance(error, TypeError) and "cannot be pickled" in str(error)
    assert sorted(results) == [0, 1]


def test_a_job_error_keeps_its_cause_in_the_worker_traceback(pool):
    results, error = _read(pool, _raising_an_error_with_a_cause, [{}])
    assert isinstance(error, ValueError) and str(error) == "invalid row"
    assert "OSError: could not read the shard" in str(error.__cause__)
    assert results == [0]


def test_an_error_the_pool_cannot_rebuild_raises_with_its_traceback(pool):
    """Rebuilding it would kill the pool's result handler, and the reads would wait forever for the job to be ready."""
    results, error = _read(pool, _raising_an_error_the_pool_cannot_rebuild, [{}])
    assert isinstance(error, RuntimeError) and "cannot cross processes" in str(error)
    assert "_KeywordOnlyError: https://images.example/1.png answered 503" in str(error)
    assert results == [0]


def test_a_job_error_outranks_an_end_marker_that_cannot_be_queued(pool):
    results, error = _read(pool, _failing_where_no_end_marker_can_be_queued, [{}])
    assert isinstance(error, ValueError) and str(error) == "the job failed"
    assert results == [0]


def test_a_dead_worker_raises(pool):
    results, error = _read(pool, _dying, [{}])
    assert isinstance(error, RuntimeError) and "died before its job returned" in str(error)
    assert results == []


def test_a_worker_that_dies_after_its_end_marker_raises():
    results, error = _read(_PoolLosingItsWorkerAfterTheEndMarker(), _results, [{"count": 2}])
    assert isinstance(error, RuntimeError) and "died before its job returned" in str(error)
    assert sorted(results) == [0, 1]


def test_a_pool_that_does_not_fork_keeps_datasets_reader(monkeypatch):
    """Its workers and its manager would import Halo to rebuild the end marker."""
    reads = []

    def datasets_reader(pool, func, *, kwargs_iterable):
        reads.append(func)
        yield from func(**next(iter(kwargs_iterable)))

    monkeypatch.setattr(hf_py_utils, "iflatmap_unordered", datasets_reader)
    spawning = types.SimpleNamespace(_ctx=multiprocess.get_context("spawn"))
    assert list(_read_until_every_job_returns(spawning, _results, kwargs_iterable=[{"count": 2}])) == [0, 1]
    assert reads == [_results]


def test_the_patch_installs_the_reader_once(monkeypatch):
    monkeypatch.setattr(hf_arrow_dataset, "iflatmap_unordered", hf_py_utils.iflatmap_unordered)
    patch_datasets_result_wait()
    patch_datasets_result_wait()
    assert hf_arrow_dataset.iflatmap_unordered is _read_until_every_job_returns


def _reader_with_another_parameter(pool, func, *, kwargs_iterable, chunksize=1):
    yield from ()


@pytest.mark.parametrize("datasets_own", [True, False], ids=["changed-signature", "replaced-by-another-library"])
def test_a_reader_the_patch_was_not_written_for_is_refused(monkeypatch, datasets_own):
    if datasets_own:
        monkeypatch.setattr(hf_py_utils, "iflatmap_unordered", _reader_with_another_parameter)
    monkeypatch.setattr(hf_arrow_dataset, "iflatmap_unordered", _reader_with_another_parameter)
    with pytest.raises(RuntimeError, match="no longer reads its workers"):
        patch_datasets_result_wait()


def test_a_coordinated_map_reads_its_workers_through_the_patched_reader(monkeypatch, tmp_path):
    reads = []

    def recording_reader(pool, func, *, kwargs_iterable):
        reads.append(func)
        return _read_until_every_job_returns(pool, func, kwargs_iterable=kwargs_iterable)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(hf_arrow_dataset, "iflatmap_unordered", hf_py_utils.iflatmap_unordered)
    monkeypatch.setattr(coordinated_map_module, "_read_until_every_job_returns", recording_reader)
    dataset = Dataset.from_dict({"id": list(range(8))})
    out = coordinated_map(dataset, _twice, desc="twice", batched=True, num_proc=2, remove_columns=["id"])
    assert out["twice"] == [2 * i for i in range(8)]
    assert reads, "the map read its workers through datasets' own reader"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
