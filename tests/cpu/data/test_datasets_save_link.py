#!/usr/bin/env python
"""``patch_datasets_save_link``: inside ``scratch_dataset_maps``, a save of a dataset that one Arrow file of the block
holds whole hard-links that file, and loads back as the copy would; a dataset that leaves out, reorders or renames some
of the file's rows or columns or names other features, a file outside the block, a link the filesystem refuses, a file
removed under its dataset or a file to embed copies. A later save over a linked file, in the process or in its workers,
in the block or after it, leaves the linked dataset's storage as it was, and one datasets refuses leaves the saved
dataset; a save that copies over a file no save linked writes into it as datasets does, and a save leaves the content
of what a link did not make. A bake links its split."""

import errno
import hashlib
import inspect
import json
import os
import shutil
import stat

import numpy as np
import pyarrow as pa
import pytest
from datasets import ClassLabel, Dataset, DatasetDict, DatasetInfo, Features, Image, Value, load_from_disk

from halo.data.pipeline import coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import coordinated_map, patch_datasets_save_link, scratch_dataset_maps
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.tiny_models import word_level_tokenizer

_DATA_FILE = "data-00000-of-00001.arrow"


def _doubled(batch):
    return {"twice": [[2 * i for i in ids] for ids in batch["ids"]]}


def _unchanged(batch):
    return batch


def _rows(count: int = 6) -> Dataset:
    return Dataset.from_dict({"ids": [list(range(i + 1)) for i in range(count)]})


def _mapped(rows: Dataset) -> Dataset:
    """``rows`` doubled by a coordinated map, which writes one Arrow file of the active block."""
    return coordinated_map(rows, _doubled, batched=True, num_proc=1)


def _saved(dataset: Dataset, path) -> str:
    dataset.save_to_disk(str(path))
    return str(path / _DATA_FILE)


def _sha256(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def _refused_link(source, target):
    raise OSError(errno.EXDEV, "Invalid cross-device link", source)


@pytest.fixture(autouse=True)
def no_file_linked_yet(monkeypatch):
    """Each test records its own links: a file it saves over could take the inode number of one an earlier test linked
    and removed, and get a copy it does not need."""
    monkeypatch.setattr(coordinated_map_module, "_linked_files", set())


@pytest.fixture
def datasets_own_save(monkeypatch):
    """datasets' own save and shard writer in place of the patch's, which an earlier test may have installed."""
    monkeypatch.setattr(Dataset, "save_to_disk", inspect.unwrap(Dataset.save_to_disk))
    monkeypatch.setattr(Dataset, "_save_to_disk_single", staticmethod(inspect.unwrap(Dataset._save_to_disk_single)))


def test_a_save_links_the_block_file_holding_the_dataset_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        saved = _saved(mapped, tmp_path / "out")
        assert os.path.samefile(saved, mapped.cache_files[0]["filename"]), "the save copied the block's file"
        expected, features = mapped.to_dict(), mapped.features
    assert not (tmp_path / "scratch").exists()
    assert os.stat(saved).st_nlink == 1
    loaded = load_from_disk(str(tmp_path / "out"))
    assert loaded.to_dict() == expected
    assert loaded.features == features


def test_a_save_the_filesystem_refuses_to_link_copies_the_same_dataset(tmp_path, monkeypatch):
    """The linked dataset reads back as the copy: its saved state, its file's permissions, its rows and features."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    linked, copied = tmp_path / "linked", tmp_path / "copied"
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        scratch_file = mapped.cache_files[0]["filename"]
        assert os.path.samefile(_saved(mapped, linked), scratch_file)
        with monkeypatch.context() as refusing:
            refusing.setattr(os, "link", _refused_link)
            assert not os.path.samefile(_saved(mapped, copied), scratch_file)
    for name in ("state.json", "dataset_info.json"):
        assert json.loads((linked / name).read_text()) == json.loads((copied / name).read_text())
    assert stat.S_IMODE((linked / _DATA_FILE).stat().st_mode) == stat.S_IMODE((copied / _DATA_FILE).stat().st_mode)
    from_link, from_copy = load_from_disk(str(linked)), load_from_disk(str(copied))
    assert from_link.to_dict() == from_copy.to_dict()
    assert from_link.features == from_copy.features


@pytest.mark.parametrize(
    "part",
    [
        lambda mapped: mapped.select(range(1, len(mapped))),
        lambda mapped: mapped.select(range(len(mapped) - 1)),
        lambda mapped: mapped.select([0, 2, 1, 3, 4, 5]),
        lambda mapped: mapped.rename_column("twice", "doubled"),
        lambda mapped: mapped.select_columns(["twice", "ids"]),
    ],
    ids=["without-the-first-row", "without-the-last-row", "rows-reordered", "a-column-renamed", "columns-reordered"],
)
def test_a_dataset_that_is_not_its_file_whole_is_copied(tmp_path, monkeypatch, part):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        dataset = part(mapped)
        saved = _saved(dataset, tmp_path / "out")
        assert not os.path.samefile(saved, mapped.cache_files[0]["filename"])
        expected, columns = dataset.to_dict(), dataset.column_names
    loaded = load_from_disk(str(tmp_path / "out"))
    assert loaded.column_names == columns
    assert loaded.to_dict() == expected


def test_a_part_past_the_first_row_is_copied_without_a_read_of_its_file(tmp_path, monkeypatch):
    """A split saved in parts reads its file for the first part alone."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    opened, memory_map = [], pa.memory_map
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        part = _mapped(_rows()).select(range(2, 4))
        with monkeypatch.context() as recording:
            recording.setattr(pa, "memory_map", lambda path, *args: opened.append(path) or memory_map(path, *args))
            _saved(part, tmp_path / "out")
        expected = part.to_dict()
    assert opened == []
    assert load_from_disk(str(tmp_path / "out")).to_dict() == expected


def test_a_file_outside_the_block_is_copied(tmp_path, monkeypatch):
    """By a save in the block, where a link would leave a cache file that outlives the block sharing its bytes with the
    saved dataset, and by one outside any block."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    patch_datasets_save_link()
    cached = _mapped(_rows())
    outside = _saved(cached, tmp_path / "outside")
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        inside = _saved(cached, tmp_path / "inside")
    for saved in (outside, inside):
        assert not os.path.samefile(saved, cached.cache_files[0]["filename"])
        assert load_from_disk(os.path.dirname(saved)).to_dict() == cached.to_dict()


def test_a_feature_holding_files_to_embed_is_copied_with_their_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"bytes the save embeds")
    rows = Dataset.from_dict({"image": [str(picture)]}).cast_column("image", Image(decode=False))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        _saved(coordinated_map(rows, _unchanged, batched=True, num_proc=1), tmp_path / "out")
    picture.unlink()
    assert load_from_disk(str(tmp_path / "out"))[0]["image"]["bytes"] == b"bytes the save embeds"


def test_a_dataset_whose_features_its_file_does_not_name_is_copied(tmp_path, monkeypatch):
    """The copy's metadata names the dataset's features, which a read of the file alone takes."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        numbers = coordinated_map(Dataset.from_dict({"label": [0, 1]}), _unchanged, batched=True, num_proc=1)
        labels = Features({"label": ClassLabel(names=["no", "yes"])})
        labelled = Dataset(numbers.data, info=DatasetInfo(features=labels))
        saved = _saved(labelled, tmp_path / "out")
        assert numbers.features == Features({"label": Value("int64")})
        assert not os.path.samefile(saved, numbers.cache_files[0]["filename"])
    assert Dataset.from_file(saved).features == labels


def test_a_scratch_file_removed_under_its_dataset_is_copied_from_the_dataset(tmp_path, monkeypatch):
    """The dataset still maps the removed file's rows, which the copy reads."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        os.unlink(mapped.cache_files[0]["filename"])
        _saved(mapped, tmp_path / "out")
        expected = mapped.to_dict()
    assert load_from_disk(str(tmp_path / "out")).to_dict() == expected


def test_a_save_links_over_a_file_a_copy_wrote(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    _saved(_rows(), tmp_path / "out")
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        assert os.path.samefile(_saved(mapped, tmp_path / "out"), mapped.cache_files[0]["filename"])
        expected = mapped.to_dict()
    assert load_from_disk(str(tmp_path / "out")).to_dict() == expected


def test_a_save_over_a_linked_file_leaves_the_scratch_file_as_it_was(tmp_path, monkeypatch):
    """The second save, of rows held in memory, copies them into a file of its own."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        scratch_file = mapped.cache_files[0]["filename"]
        written = _sha256(scratch_file)
        _saved(mapped, tmp_path / "out")
        _saved(_rows(3), tmp_path / "out")
        assert _sha256(scratch_file) == written, "the second save wrote into the scratch file the first one linked"
    assert load_from_disk(str(tmp_path / "out")).to_dict() == _rows(3).to_dict()


def test_a_save_in_workers_over_a_linked_file_leaves_the_scratch_file_as_it_was(tmp_path, monkeypatch):
    """A worker the save spawns writes with datasets' own writer, into the file it replaces."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        scratch_file = mapped.cache_files[0]["filename"]
        written = _sha256(scratch_file)
        _saved(mapped, tmp_path / "out")
        _rows(3).save_to_disk(str(tmp_path / "out"), num_proc=1)
        assert _sha256(scratch_file) == written, "the worker wrote into the scratch file the first save linked"
    assert load_from_disk(str(tmp_path / "out")).to_dict() == _rows(3).to_dict()


def test_after_its_block_a_save_over_a_linked_file_leaves_its_dataset_as_it_was(tmp_path, monkeypatch):
    """The linked file is then the only name of the dataset's storage."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        saved = _saved(mapped, tmp_path / "out")
        expected = mapped.to_dict()
    with open(saved, "rb") as storage:
        written = hashlib.sha256(storage.read()).hexdigest()
        _saved(_rows(3), tmp_path / "out")
        storage.seek(0)
        assert hashlib.sha256(storage.read()).hexdigest() == written, "the save wrote into the dataset's storage"
    assert mapped.to_dict() == expected
    assert load_from_disk(str(tmp_path / "out")).to_dict() == _rows(3).to_dict()


@pytest.mark.parametrize(
    ("refused_save", "error", "message"),
    [
        (lambda out: load_from_disk(out).save_to_disk(out), PermissionError, "can't overwrite itself"),
        (lambda out: _rows(3).save_to_disk(out, max_shard_size="1GB", num_shards=1), ValueError, "but not both"),
        (
            lambda out: _rows(3).with_format("numpy", dtype=np.float32).save_to_disk(out),
            TypeError,
            "must be JSON serializable",
        ),
    ],
    ids=["over-the-directory-it-reads-from", "with-both-shard-options", "in-a-format-json-cannot-hold"],
)
def test_a_save_datasets_refuses_leaves_the_saved_dataset(tmp_path, monkeypatch, refused_save, error, message):
    """datasets refuses each before it writes, once the linked file has a copy of its own."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        _saved(mapped, tmp_path / "out")
        expected = mapped.to_dict()
    with pytest.raises(error, match=message):
        refused_save(str(tmp_path / "out"))
    assert load_from_disk(str(tmp_path / "out")).to_dict() == expected


def test_a_save_that_copies_writes_into_a_file_no_save_linked(tmp_path, monkeypatch):
    """As datasets' save does, after a save that linked another file."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        _saved(_mapped(_rows()), tmp_path / "linked")
    held = os.open(_saved(_rows(), tmp_path / "out"), os.O_RDONLY)
    try:
        _saved(_rows(3), tmp_path / "out")
        assert os.fstat(held).st_nlink == 1, "the save removed the file it replaces instead of writing into it"
    finally:
        os.close(held)
    assert load_from_disk(str(tmp_path / "out")).to_dict() == _rows(3).to_dict()


def test_a_linked_file_touched_since_still_gets_a_copy_of_its_own(tmp_path, monkeypatch):
    """A touch changes its modification time, not the device and inode that name it."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        saved = _saved(mapped, tmp_path / "out")
        expected = mapped.to_dict()
    os.utime(saved, ns=(1, 1))
    with open(saved, "rb") as storage:
        written = hashlib.sha256(storage.read()).hexdigest()
        _saved(_rows(3), tmp_path / "out")
        storage.seek(0)
        assert hashlib.sha256(storage.read()).hexdigest() == written, "the save wrote into the dataset's storage"
    assert mapped.to_dict() == expected


def test_a_linked_file_that_cannot_get_a_copy_stops_the_save_and_says_why(tmp_path, monkeypatch):
    """Before the save writes anything: the output keeps the linked dataset."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        _saved(mapped, tmp_path / "out")
        expected = mapped.to_dict()

    def refused_copy(source, target):
        raise PermissionError(errno.EACCES, "Permission denied", target)

    with monkeypatch.context() as refusing:
        refusing.setattr(shutil, "copy2", refused_copy)
        with pytest.raises(PermissionError, match="a copy of its own .* live dataset reads from") as raised:
            _saved(_rows(3), tmp_path / "out")
    assert raised.value.errno == errno.EACCES
    assert sorted(os.listdir(tmp_path / "out")) == ["data-00000-of-00001.arrow", "dataset_info.json", "state.json"]
    assert load_from_disk(str(tmp_path / "out")).to_dict() == expected


def test_a_save_leaves_the_content_of_what_a_link_did_not_make(tmp_path, monkeypatch):
    """A file that a link's identity names, as one given a removed linked file's inode number could be, keeps its
    content, and a directory is left alone."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    patch_datasets_save_link()
    out = tmp_path / "out"
    _saved(_rows(), out)
    (out / "metadata.json").write_text('{"note": "beside the dataset"}')
    (out / "part").mkdir()
    coordinated_map_module._linked_files.update(
        coordinated_map_module._file_identity(os.stat(out / name)) for name in ("metadata.json", "part")
    )
    _saved(_rows(3), out)
    assert (out / "metadata.json").read_text() == '{"note": "beside the dataset"}'
    assert (out / "part").is_dir()
    assert load_from_disk(str(out)).to_dict() == _rows(3).to_dict()


def test_a_save_in_spawned_workers_writes_its_parts(tmp_path, monkeypatch):
    """``num_proc`` spawns the workers, which take the shard writer by its name: datasets' own."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        mapped = _mapped(_rows())
        mapped.save_to_disk(str(tmp_path / "out"), num_proc=2)
        expected = mapped.to_dict()
    assert load_from_disk(str(tmp_path / "out")).to_dict() == expected


def test_a_bake_links_its_split(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    model, out = str(tmp_path / "model"), tmp_path / "out"
    word_level_tokenizer(("doc", "one", "two")).save_pretrained(model)
    config = PreprocessingConfig(model_name_or_path=model, max_length=8, mode="text", num_proc=1)
    tokenizer = prepare_dataset_tool._load_tokenizer_or_processor(config)
    links, link = [], os.link
    monkeypatch.setattr(os, "link", lambda source, target: links.append(target) or link(source, target))
    dataset = DatasetDict({"train": Dataset.from_dict({"text": ["doc one", "two doc"]})})
    prepare_dataset_tool.bake(dataset, tokenizer, config, str(out), str(tmp_path / "scratch"))
    assert links == [str(out / "train" / _DATA_FILE)]
    assert load_from_disk(str(out))["train"]["input_ids"] == [[2, 3, 1], [4, 2, 1]]


def test_the_patch_wraps_the_save_once():
    patch_datasets_save_link()
    save, save_shard = Dataset.save_to_disk, Dataset._save_to_disk_single
    patch_datasets_save_link()
    assert Dataset.save_to_disk is save
    assert Dataset._save_to_disk_single is save_shard


def test_a_save_without_its_parameters_is_refused(monkeypatch, datasets_own_save):
    def save(self, path, num_proc=None):
        pass

    monkeypatch.setattr(Dataset, "save_to_disk", save)
    with pytest.raises(RuntimeError, match="no longer takes dataset_path and storage_options"):
        patch_datasets_save_link()


def test_a_shard_writer_without_its_parameters_is_refused(monkeypatch, datasets_own_save):
    def save(job_id, shard, path):
        yield job_id, True, (len(shard), 0)

    monkeypatch.setattr(Dataset, "_save_to_disk_single", staticmethod(save))
    with pytest.raises(RuntimeError, match="no longer writes each shard through"):
        patch_datasets_save_link()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
