#!/usr/bin/env python
"""``patch_datasets_writer_reopen``: datasets' writer appends to the empty cache file its map made instead of
truncating it, which on ext4 would write the file back when it closes, opens every other path as before, and a
coordinated operation installs it in the processes its map writes from."""

import os
import tempfile

import fsspec
import pyarrow as pa
import pytest
from datasets import Dataset
from datasets.arrow_writer import ArrowWriter

from halo.data.pipeline.coordinated_map import coordinated_map, patch_datasets_writer_reopen

_ROWS = [[1, 2], [3]]


def _twice(batch):
    """Also reports whether the worker that ran the batch holds the patched writer."""
    patched = getattr(ArrowWriter.__init__, "_halo_writer_reopen", False)
    return {"twice": [2 * i for i in batch["id"]], "patched": [patched] * len(batch["id"])}


def _opened_mode(path):
    """Write the rows to ``path`` and return the mode the writer opened it in."""
    writer = ArrowWriter(path=str(path))
    mode = writer.stream.mode
    writer.write_table(pa.table({"ids": _ROWS}))
    writer.finalize()
    return mode


def test_the_writer_appends_to_an_empty_cache_file(tmp_path):
    patch_datasets_writer_reopen()
    # As datasets' map creates its cache file and hands the writer its name.
    with tempfile.NamedTemporaryFile("wb", dir=tmp_path, delete=False) as created:
        inode = os.fstat(created.fileno()).st_ino
        assert _opened_mode(created.name) == "ab"
    assert os.stat(created.name).st_ino == inode
    assert Dataset.from_file(created.name)["ids"] == _ROWS


def test_the_writer_closes_the_stream_it_opened_on_an_empty_file(tmp_path):
    patch_datasets_writer_reopen()
    path = tmp_path / "empty.arrow"
    path.touch()
    writer = ArrowWriter(path=str(path))
    writer.close()
    assert writer.stream.closed


def test_the_writer_truncates_a_file_holding_data(tmp_path):
    patch_datasets_writer_reopen()
    path = tmp_path / "held.arrow"
    path.write_bytes(b"older bytes")
    assert _opened_mode(path) == "wb"
    assert Dataset.from_file(str(path))["ids"] == _ROWS


def test_the_writer_opens_a_fifo_as_before(tmp_path):
    """A FIFO, like a device, reads as empty: only a regular file is opened for appending."""
    patch_datasets_writer_reopen()
    fifo = tmp_path / "rows.fifo"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)  # lets the writer's open return; its bytes fit the pipe
    try:
        assert _opened_mode(fifo) == "wb"
        assert os.read(reader, 1 << 16)
    finally:
        os.close(reader)


def test_a_url_naming_another_filesystem_is_opened_as_before(tmp_path):
    """A local empty file at the path the URL names on its own filesystem is neither read nor written."""
    patch_datasets_writer_reopen()
    local = tmp_path / "rows.arrow"
    local.touch()
    writer = ArrowWriter(path=f"memory://{local}")
    writer.write_table(pa.table({"ids": _ROWS}))
    writer.finalize()
    assert writer._fs.protocol != "file" and writer._closable_stream
    assert local.stat().st_size == 0
    assert fsspec.filesystem("memory").cat(str(local))


def test_a_writer_given_a_stream_leaves_its_path_alone(tmp_path):
    patch_datasets_writer_reopen()
    path = tmp_path / "empty.arrow"
    path.touch()
    sink = pa.BufferOutputStream()
    writer = ArrowWriter(path=str(path), stream=sink)
    writer.write_table(pa.table({"ids": _ROWS}))
    writer.finalize()
    assert writer.stream is sink
    assert path.stat().st_size == 0


def test_a_writer_without_a_path_parameter_is_refused(monkeypatch):
    def init(self, path=None, stream=None):
        pass

    monkeypatch.setattr(ArrowWriter, "__init__", init)
    with pytest.raises(RuntimeError, match="no longer takes path, stream and storage_options"):
        patch_datasets_writer_reopen()


def test_the_patch_wraps_the_writer_once():
    patch_datasets_writer_reopen()
    init = ArrowWriter.__init__
    patch_datasets_writer_reopen()
    assert ArrowWriter.__init__ is init


def test_a_coordinated_map_installs_the_patch_in_the_workers_it_forks(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    init = ArrowWriter.__init__
    monkeypatch.setattr(ArrowWriter, "__init__", getattr(init, "__wrapped__", init))
    dataset = Dataset.from_dict({"id": list(range(8))})
    out = coordinated_map(dataset, _twice, desc="twice", batched=True, num_proc=2, remove_columns=["id"])
    assert out["twice"] == [2 * i for i in range(8)]
    assert all(out["patched"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
