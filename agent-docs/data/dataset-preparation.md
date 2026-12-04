# SFT Dataset Pre-Processing

`scripts/before_training/prepare_dataset.py` converts raw conversation data into tokenized, optionally packed and sharded datasets ready for training. The SFT script `scripts/training/sft.py` (text or VLM, auto-detected) detects a pre-processed dataset via its `metadata.json` and skips tokenization, cutting startup latency on large runs.

Only SFT (text and VLM) supports offline pre-processing. DPO, SMPO, GRPO, and Classification use
different data formats and tokenize during training. The script runs as a single process: launch it with
plain `python`, since a `torchrun` or `accelerate` launch of several processes exits before the input loads.
`--num_proc` sets HF `map` workers, not ranks. Its flags are the
`PreprocessingConfig` fields (`halo/data/preprocessed/metadata.py`) plus the tool's own
`PrepareDatasetArguments`, spelled like the training YAML keys; a YAML file of them works as the first
argument, with `--key=value` overrides after it.

The pipeline loads the input from S3, the HuggingFace Hub or a local path and tokenizes it with the tokenizer or VLM
processor. It then optionally packs the rows (text SFT only) and shards them Megatron-LM style, and saves the result
to S3, the Hub or a local path.

> [!WARNING]
> **`--max_length` must equal the training config's `max_length` exactly**
>
> Both directions raise at startup. Preprocessed rows are not re-truncated at runtime, so a larger
> baked length would silently feed over-length batches, and a smaller one loses tokens the config
> promised. Re-preprocess, or change `max_length` to match.

The knobs baked into the rows are recorded in `metadata.json` and re-checked against the training
config at startup. A disagreement raises when the training YAML states the knob, since a runtime value
cannot re-render baked rows. A knob left at its own default only warns: that config claims
nothing about the artifact, and the prepared value is what trained. The rendered-template check below
still applies.

Two groups are compared. The chat-render knobs are `--conversation_field`, `--system_prompt`,
`--model_supports_system_role false`, `--tools_field`, `--reasoning_effort_field`, `--interleaved_thinking`,
`--images_field`, and, under completion masking, `--assistant_message_template`. A stamp that predates
`--reasoning_effort_field` reads as baked without one. The tokenizer mutations (`--pad_token`,
`--eos_token`, `--bos_token`, `--chat_template`) change the ids themselves: an EOS override moves
the completion-mask boundaries, and a template override re-renders every turn. `--chat_template` is
recorded as the resolved template text, so a path and the text it names compare equal.

The template the rows were rendered with is recorded too (`rendered_chat_template`, the processor's under
`--is_vlm`), and training raises when the tokenizer or processor it ends with, whose template the checkpoint
exports, carries another. Preparation applies `--chat_template` whatever template the tokenizer ships, while
training applies `chat_template` over a shipped one only with `force_chat_template: true` and raises on a differing
one without it, so a `--chat_template` bake trains with the same `chat_template` plus that flag. A stamp without `rendered_chat_template` is held to its
recorded `--chat_template` outside `--is_vlm`, and to nothing otherwise.

A chat or `--is_vlm` bake also records the turn terminators it closed each row's last assistant turn and
ended its completion spans against (`eos_token_ids` in `metadata.json`, the set `resolve_label_eos_token_ids`
resolves). SFT refuses such a bake when the run's own set (`resolve_eos_token_ids` over its tokenizer, model config
and generation config) differs, and as `IncompatiblePreprocessedDataset` when it records none: such a bake has no
set to check, and on a template that leaves the last turn open (GLM's) its rows may end where a raw run's would not. Either way,
re-run `prepare_dataset.py` with the run's model and `eos_token`.

It records, too, the token that closed a row's last assistant turn where the template leaves it open
(`final_turn_closer_ids`, per kind of turn: `answer`, `call`, each also `_with_tools`;
[Collators](collators.md#eos-pad-and-the-response-template)), read off the processor's template under `--is_vlm`.
SFT reads the same closers off its own tokenizer or processor and refuses a bake whose record differs. A bake that
records none closed every such turn with the tokenizer's eos: SFT takes it where the run closes them with the eos
too, as on a template that closes its last turn itself, and refuses it as `IncompatiblePreprocessedDataset` where the
run closes one otherwise (GLM's `<|user|>` and `<|observation|>`). Re-run `prepare_dataset.py` to record them.

The checked set is every `PreprocessingConfig` field outside `_UNCOMPARED_FIELDS`, so a new knob is
compared by default, and a knob the metadata does not record warns instead. `--mode text`
artifacts render no template, so only `--eos_token` and `--bos_token`, which the tokenizer writes into
their ids, are checked. A training config setting
`packing: true` against an unpacked artifact warns, since preprocessed rows are never packed at runtime.
A `model_name_or_path` other than the prep `--model_name_or_path` only warns, but a run tokenizer whose
length differs from the recorded `tokenizer_vocab_size` raises, in either mode: the baked ids would mean
other text. A run that adds tokens (`added_special_tokens`) therefore bakes from a checkpoint already
holding them (`patch_vocab.py`).

`PreprocessingConfig` validates `--mode` itself, so a typo like `txt` cannot fall through every `mode == "text"`
branch and chat-template a raw pretraining corpus. A knob belonging to the other mode set to a non-default value
(`--system_prompt` with `--mode text`, `--text_field` with `--mode chat`) is rejected; `_KNOB_MODES` names the mode
that reads each mode-specific knob. `PreprocessingConfig` also refuses `--pack_sequences` with `--is_vlm` and an unknown
`--packing_strategy`, so every refusal lands before the input is fetched.

Over-length rows are dropped in `chat` and `--is_vlm` mode. `--mode text` instead
truncates each document to `--max_length` (reserving the last slot for the appended EOS), unless
`--pack_sequences` is set.

If dropping empties a split the script raises and names the usual cause: a wrong
`--conversation_field`, or an `--assistant_message_template` that does not match the rendered
assistant turn. The same two causes are caught again after the label bake, where a probe of the first
and last 64 rows raises when every label is `-100`.

`--tokenizer_backend gigatoken`, from the optional extra `halo[gigatoken]`, encodes text to ids with the [gigatoken](https://github.com/marcelroed/gigatoken) Rust encoder, while chat templating and decoding stay on the model's tokenizer (`halo/model_loading/tokenizer_backend.py`). Tokenization ran about 6× faster on UltraChat 200K with Qwen3-0.6B. Token IDs are verified against the HF tokenizer at startup, and any divergence raises. VLM mode swaps the processor's inner tokenizer the same way, but image processing dominates there, so the gain is small. Training takes the same choice through its own `tokenizer_backend` field ([Configuration Reference](../reference/configuration-reference.md#commonscriptarguments)). Under `hf`, the raw-text map encodes through gigatoken as well wherever it gives the tokenizer's own ids, as [Output structure](#output-structure) says.

With `--train_on_completions_only` the completion-only `labels` are baked into the saved dataset under the span policy the artifact's own runtime collator applies (`mask_batch_to_completion_spans`): marker tokens trained, each turn's terminator bounded by the next marker start and the next turn of another role, and a span restarting after a block the template writes into the model's own turn (Gemma 4's tool reply, [Collators](collators.md#eos-pad-and-the-response-template)).

That is `PADDED_SPAN_POLICY` (no end-of-sequence fallback), and `PACKED_SPAN_POLICY` under `--pack_sequences`, where a turn with no terminator anywhere, and no other role's turn after it, ends at the sequence end. Preprocessed and runtime training therefore see identical loss masks, image tokens included (masked after the span refill on both paths).

Baked labels are authoritative at training time. The SFT script disables runtime completion re-masking for preprocessed data: a re-mask would overwrite them, e.g. re-masking a packed chunk whose response marker landed in the previous chunk drops its trained tokens.

So `train_on_completions_only` in the training config cannot change them; it is validated instead, and a value disagreeing with the baked labels raises at startup. The collator only pads the stored labels (VLM uses `PreprocessedVLMDataCollator`).

Offline-packed data (`--pack_sequences`) still needs per-document position IDs at collation, so the SFT script selects the packing collator from `metadata.packed` instead of the config flag. TRL-side packing stays off either way.

## Usage

```bash
python scripts/before_training/prepare_dataset.py \
    --input "s3://bucket/raw/my_dataset" \
    --output "s3://bucket/preprocessed/my_dataset" \
    --model_name_or_path "Qwen/Qwen3-8B" \
    --max_length 8192 \
    --test_size 0.01 \
    --num_shards 64 \
    --pack_sequences \
    --conversation_field prompt \
    --assistant_message_template $'<|im_start|>assistant\n'
```

`--conversation_field` and `--train_on_completions_only` default to the training-side values
(`prompt`, and masking on), so a dataset prepared with defaults is one the training defaults accept.
Masking on requires `--assistant_message_template`, the marker your model's chat template renders; pass
`--train_on_completions_only false` for a full-sequence loss instead. A full-sequence artifact
stores no `labels`: its rows are the ones the runtime path collates, and the collator derives the labels from
`input_ids` as it does there (a pad-valued token is masked, the turn-ending EOS kept where `pad == eos`).

`--input` accepts an S3 URI, a Hub ID (`org/name`, with optional `:config` and `@split` suffixes,
e.g. `HuggingFaceH4/ultrachat_200k@train_sft`), or a local path. `--output` accepts an S3 URI,
`hf://org/name`, or a local path (add `--private` for a private Hub dataset). Only the explicit
`hf://` prefix uploads to the Hub. Unlike `--input`, a bare `org/name` output is a local
directory, so a relative path such as `preprocessed/my_dataset` is never published. Read it back as
`./preprocessed/my_dataset` or an absolute path: a Hub-shaped source that names a local directory is
refused as ambiguous ([S3 Utilities → Dataset path formats](s3-utilities.md#dataset-path-formats)).

The output holds two splits, `train` and `test`. A multi-split input must carry `train`; with no
`test` split its `validation` split is baked as `test`. Any other split (`validation` next to
`test`, an `unsupervised` split) is left out, with a warning that names it. To prepare one of those,
point `--input` at it with an `@split` suffix.

VLM mode, `--is_vlm`, refuses packing and stores `input_ids` with
vision placeholders expanded, `attention_mask`, `labels` (image tokens masked to -100),
`pixel_values` (float16 bytes), `pixel_values_shape`, and the patch grid (`image_grid_thw`, or `image_grid_hw` on Nemotron-H).

A row carrying a video or audio part raises, since no collator feeds one and a dropped row would leave an
artifact that looks whole.

Two combinations raise and point at the runtime VLM path: `--is_vlm` with `--tools_field`,
`--reasoning_effort_field` or `--interleaved_thinking` (the offline render would diverge from the runtime
one), and a processor emitting a vision key outside this fixed schema on an image row (`mm_token_type_ids`
and the like, which the model needs at forward). The Qwen2.5-VL, Qwen3-VL, Qwen3.5/3.6, Qwen3.8-27B, Qwen3.8-Flash-Next and Gemma 4 processors all emit it, so
their image rows train through the runtime VLM path and `--is_vlm` bakes only their text rows.

VLM sequences are never truncated, since cutting expanded placeholders while `pixel_values` keeps
every patch desyncs text from vision. Over-length rows are dropped here instead. The runtime VLM
collator raises on one, because a live batch cannot drop rows without desyncing DP ranks.
`--min_pixels`/`--max_pixels` are part of the map cache key, so re-running at a new resolution does
not reuse stale pixels.

Images may live inside the conversation's content parts or in a separate column, the shape Hub
VLM datasets ship (FineVision / the_cauldron / Docmatix). `--images_field <column>` merges that
column into the messages exactly as the runtime VLM path does, so both routes bake the same rows.

The merge fills the conversation's image placeholders in order, else prepends the images to the first
user turn. It requires `--is_vlm`; the text tokenization merges nothing.

An image column (`images`, `image` or `pixel_values`) that no `--images_field` names is refused.
Every source column is dropped at tokenization, so it would otherwise be discarded in silence and the
artifact would carry `is_vlm: true` over rows holding no pixels, which training reads as multimodal.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--input` | *required* | Input: S3 URI, Hub ID, or local path |
| `--output` | *required* | Output: S3 URI, `hf://org/name`, or local path |
| `--model_name_or_path` | *required* | Model name/path for the tokenizer; a chat or VLM bake also reads its `config.json` and `generation_config.json` for the turn-terminator ids, which close a row's last assistant turn ([Collators](collators.md#eos-pad-and-the-response-template)) and end each completion span, so it must be the model checkpoint, not a bare tokenizer |
| `--max_length` | `8192` | Maximum sequence length |
| `--trust_remote_code` / `--no-trust_remote_code` | `False` | Execute the checkpoint's own tokenizer/processor and config code when loading them — off, since `--model_name_or_path` may be a Hub repo; pass it for a remote-code family (Bailing/Ling, Laguna) you trust ([Scripts](../reference/scripts-reference.md#input-guards)) |
| `--mode` | `chat` | `chat` = apply chat template to `--conversation_field` (SFT); `text` = raw-text causal-LM for (continued) pre-training (tokenize `--text_field`, append EOS per document). See [Pre-training](../training-methods/pretraining.md). |
| `--text_field` | `text` | (mode=text) column holding raw text |
| `--append_eos` | `True` | (mode=text) the per-document EOS that preserves document boundaries; `false` skips it |
| `--conversation_field` | `prompt` | Conversation field name (mode=chat). Matches the training-side default |
| `--system_prompt` | `None` | System prompt to prepend |
| `--tools_field` | `None` | Dataset field holding a tool list (list of dicts or JSON string), forwarded into `apply_chat_template` — must match the `tools_field` used at training time. Rejected with `--is_vlm` |
| `--reasoning_effort_field` | `None` | Dataset field holding each row's reasoning-effort level, forwarded into `apply_chat_template` as `reasoning_effort` — must match the `reasoning_effort_field` used at training time. Refused before tokenizing under a template that renders no level, as at training ([Dataset Formats](dataset-formats.md#required-columns-by-method)). Rejected with `--is_vlm` |
| `--interleaved_thinking` | off | Keep thinking blocks in non-final assistant turns (`clear_thinking=False`), matching the live path's `interleaved_thinking`. Rejected with `--is_vlm` |
| `--model_supports_system_role` | `True` | `false` merges the system prompt into the first user message (models without a system role) |
| `--train_on_completions_only` | `True` in `--mode chat`, `False` in `--mode text` | Mask user turns; train only on assistant responses. The chat default matches the training side and requires `--assistant_message_template`; asking for masking under `--mode text` is rejected (raw documents have no assistant turns) |
| `--assistant_message_template` | `None` | Template marking start of assistant response |
| `--pack_sequences` | `False` | Pack multiple sequences (text SFT only). Refused where training would refuse the rows: compressed-KV layers (DeepSeek-V4), a family with no flash backend whose dense forward leaks (GLM-5 Next), and sequence mixers no boundary reaches (Ring, Ling 3.0, Inkling) unless `--allow_cross_document_linear_attention` |
| `--allow_cross_document_linear_attention` | `False` | Needs `--pack_sequences`. Bakes rows for a model whose mixers receive no document boundary; training them takes the same opt-in |
| `--packing_strategy` | `bfd` | Needs `--pack_sequences`. TRL strategy: `bfd` (best-fit-decreasing, drops overflow), `bfd_split` (carries overflow into later examples) or `wrapped` (concatenate-and-chunk, cutting a document at the row edge; `seq_lengths` keeps the documents of a row apart) |
| `--is_vlm` | `False` | VLM mode (stores `pixel_values` and their patch grid, `image_grid_thw` or `image_grid_hw`; refuses an image row whose processor emits another vision key) |
| `--images_field` | `None` | (`--is_vlm`) column holding the row's image(s) for datasets that keep them outside the conversation; merged into the messages like the runtime path. An image column named by nothing is refused |
| `--min_pixels` / `--max_pixels` | `None` | VLM image pixel bounds; refused without `--is_vlm` and on a processor that does not resize by pixel count (Gemma 4) |
| `--num_shards` | `1` | `1` writes an unsharded dataset that trains at any data-parallel size. Above `1` see [Sharded loading](#sharded-loading) |
| `--num_proc` | `HALO_DATASET_NUM_PROC` | Processes for dataset map. With neither set, every CPU the process may use but two, since the tool runs alone ([`HALO_DATASET_NUM_PROC`](../reference/configuration-reference.md#environment-variables)) |
| `--tokenizer_backend` | `hf` | `hf` = the model's tokenizer (a `--mode text` map encodes through gigatoken where it gives the same ids); `gigatoken` = Rust bulk encoder (see above) |
| `--test_size` | `None` | Test split fraction (e.g. `0.01`), cut from `train` at a fixed seed; the split's index files go to `HF_DATASETS_CACHE`, so a read-only input works. Refused when the input already carries a `test`/`validation` split — point `--input` at the train split alone. Without it (and without a `test` or `validation` split in the input) the output is train-only: an unsharded one trains with the first 100 train rows warned in as a placeholder test split, and `--num_shards` above `1` is refused before tokenization, since training rejects a sharded dataset with no test split |
| `--pad_token` / `--eos_token` / `--bos_token` | `None` | Override pad / EOS / BOS token. Recorded in `metadata.json` and re-checked at training time |
| `--chat_template` | `None` | Override chat template (Jinja2 string, or a path to a `.jinja`/`.jinja2`/`.j2` file), applied whatever template the tokenizer ships. The resolved text is recorded and re-checked; training applies it over a shipped template only with `force_chat_template: true` |
| `--overwrite` | `False` | Replace an existing output. Only the local writer keeps the previous dataset intact through a failed publish (see below) |
| `--dry_run` | `False` | Print the planned output paths and exit before the tokenizer or input dataset load — it validates nothing about the data |
| `--private` | `False` | Make Hub dataset private. The `hf://` upload and every load read the ambient credentials (`HF_TOKEN` or the stored login) |
| `--verbose` | `False` | Log at DEBUG |

## Output structure

`--num_shards 1` (the default) writes a `DatasetDict.save_to_disk` directory with no shard index;
every rank loads it whole and the DataLoader splits the rows by data-parallel rank:

```text
s3://bucket/preprocessed/dataset/
├── metadata.json              # Preprocessing config and stats
├── dataset_dict.json
├── train/                     # Arrow files + dataset_info.json + state.json
└── test/                      # only when the input has a test/validation split or --test_size is set
```

`--num_shards > 1` writes per-split shards and a shard index:

```text
s3://bucket/preprocessed/dataset/
├── metadata.json              # Preprocessing config and stats
├── train/
│   ├── shard_index.json       # Shard mapping for distributed loading
│   ├── shard_0000/            # Arrow dataset shards
│   └── ...
└── test/
    ├── shard_index.json
    └── shard_0000/
```

`metadata.json` records the preprocessing config and stats; the authoritative field list is the
`PreprocessedDatasetMetadata` dataclass in `halo/data/preprocessed/metadata.py`.

Its `version` stamp is compared on load: a stamp this build does not read raises
`IncompatiblePreprocessedDataset` naming the version, so the load never falls back to the raw
(re-tokenizing) path in silence. Unknown fields at a stamp this build does read raise the
same way (a diverged build). A `metadata.json` carrying no `preprocessed` key is somebody else's
file; the dataset is treated as raw with a warning.

One rank per input-filesystem scope runs the detection probe, so its answer is the scope's. Only a
confirmed absence reads as raw: no file, an S3 404, a Hub repo without it (offline, a cache without
it). A stamp that does not parse or a Hub it cannot reach raises on every rank instead. The one
tolerated failure is an S3 outage with no local mirror of the stamp, read as raw with a warning: an
absence is never mirrored, and a warm-cache raw dataset loads without S3.

Each split's `shard_index.json` (`ShardIndex`, `halo/data/preprocessed/shard_index.py`) carries the same
`version` stamp and is held to it the same way: a stamp this build does not read, or a field it does
not know, raises the same `IncompatiblePreprocessedDataset` (defined in that leaf, so a loader can
refuse without importing the writer).

The index decides which shards each rank loads, so a diverged one read with this build's field
meanings hands ranks the wrong rows.

An index listing zero shards for `train` raises too, instead of handing every rank an empty split;
the same on a non-train split warns, since a tiny eval split that does not reach every rank is
legitimate.

`metadata.json` is also the completion marker that `is_preprocessed_dataset` keys on, so it is
written last and a publish never leaves it beside an incomplete payload. A local output is baked once,
straight into a sibling of the destination (`<output>.halo-staging`, on its filesystem), and swapped in
by rename, leaving the previous dataset intact if the bake fails.

An S3 or Hub output is baked beside the scratch directory below (`prepare-dataset-<md5>.halo-staging` under `HF_DATASETS_CACHE`) and uploaded from it; a
failed upload keeps it and names it until the next run to that output, and `s3.py push <dir> <uri> --overwrite`
finishes an S3 publish with the same marker-last order. Every destination is checked before the input loads: an
existing one without `--overwrite` is refused, and the probe of an S3 one also catches a missing bucket and
credentials that may not read it; credentials that may read but not write fail at the upload.

A second run to an output exits before the input loads while another bakes it with the same `HF_DATASETS_CACHE`
(the lock sits beside the scratch directory). Bakes of one output from hosts with different caches are not
serialized.

The input then loads in a forked process while the tool loads the tokenizer or processor and, for a text bake, builds
the text map's gigatoken tokenizer (`warm_tokenization`): on a local input both sides hold the GIL for most of their
time, so threads would run them one after the other. The reference kit's 100,000-row Parquet sample loads in 0.63 s
beside a 0.40 s tokenizer load and a 0.43 s gigatoken build. A dataset that maps its Arrow files comes back as their
paths, not as a copy of its rows, and the tool refuses it if one of those files changes on disk between the end of the
load and the tool reopening it. Otherwise the input must stay unchanged while it loads, as for any `datasets` load. The
forked load opens its own connections: huggingface_hub drops its client in a forked child, fsspec keeps its filesystems
per process, and each `S3Client` builds its own session. A client reused from the parent would share its sockets with
it. The load dies with the tool (a parent-death signal). A tokenizer that fails to load, or the SIGTERM the tool turns
into an exit, makes the tool send the load a SIGTERM, and kill it if it still runs 10 s later. The load turns its first
stop, a SIGTERM or a SIGINT the tool's process does not ignore (a shell without job control starts a background command
with SIGINT ignored), into an exception that unwinds it, so `datasets` removes the partial Arrow files a kill would
leave in its cache, unless the tool's kill comes first: a progress bar that closes into an output nobody drains holds
the unwinding past those 10 s, and the kill leaves the files. It ignores any later stop, so when a stop reaches the load
and the tool together (Ctrl-C, a scheduler's), the tool's SIGTERM does not cut that removal short. The load flushes its
output before it sends its result, then exits at once, whatever threads it left running, and the tool goes on without
waiting for its process to end. Once unwound, a stopped load exits at once and sends, prints and flushes nothing of its
own, even where a bare `except` swallowed the exception: a flush into an output nobody drains would wait for ever. An
error the load raises, its own `sys.exit` included, raises in the tool with the load's traceback as a note, and one that
pickle cannot rebuild raises as a `RuntimeError` holding that traceback. A load process that exits before it has sent
all of its result raises a `RuntimeError` naming its exit code.

Each tokenize, filter, label and pack step writes a full copy of the corpus. The tool writes them to a
scratch directory under `HF_DATASETS_CACHE`, removed when the bake ends, so peak disk there is those
copies, plus the baked dataset for an S3 or Hub output. The directory is named after `--output`, so a rerun to the same
output first removes the copies a killed bake left there. Since no later run reads them, each map's file is named for
its call (`scratch_dataset_maps`), not by the content key a training run's map takes, which serializes the tokenizer's
whole state: 0.15 s for Inkling 2's, at each map that captures it. A map in workers also hands that name to the
fingerprint `datasets` saves with the baked dataset, so the fingerprint, and with it the cache keys of a training run's
maps over the dataset, differ from one bake to the next while the rows do not. Completion-only labels are stored at the
integer width of `input_ids` (`int32`).

A save inside `scratch_dataset_maps` hard-links each split that one scratch file holds whole instead of copying it
(`patch_datasets_save_link`), so the split takes no disk beside the scratch copies. That covers the baked dataset's
save here and the published result of `coordinated_dataset_transform` in training. Whole means every row of the file in
order, under the features its metadata names. A map in workers writes one file per worker, so the save copies its
split. It also copies a split with an indices mapping (a filter, for one), and one that leaves out or reorders some of
its file's rows or columns. A split whose features hold files to embed (`Image`, `Audio`) copies with their bytes. A
split past `datasets`' 500 MB shard size saves in parts, which it copies, and every split of a local output on another
filesystem or mount than `HF_DATASETS_CACHE` copies too. So does a save with `num_proc`, whose spawned workers write
with the `datasets` writer. The reference kit's text bake packs in one process and saves its 366 MB packed split in
0.004 s instead of 0.068 s. Its scratch directory then takes 0.02 s to remove instead of 0.03 s.

A linked split keeps the map's record batches, and its metadata the map's fingerprint. It loads with the rows, features
and fingerprint of a copy, but its file's bytes differ from a copy's and from one bake to the next. The dataset a link
saved may still read from the linked file, and `datasets`' writer writes into the file it replaces, in the process or
in a worker its save spawns. So every later save in the process first gives each file a link made in its directory a
copy of its own: whatever the save then writes, or refuses to, leaves that dataset as it was.

A map's callable is shipped once per map, not per worker task (`_ShippedOnceCallable`,
`halo/data/pipeline/coordinated_map.py`), so a 190-worker bake of `HuggingFaceH4/ultrachat_200k` takes 69 s as chat
rows and 50 s as packed text.

`datasets` makes each map worker's cache file with `NamedTemporaryFile` and hands its writer the name, and on ext4 the
writer's `"wb"` open of that empty file counts as replacing it, so the file's close writes all its data back. Every
coordinated operation first installs `patch_datasets_writer_reopen` (`halo/data/pipeline/coordinated_map.py`), under
which the writer opens an existing empty local file for appending, the same bytes to the same file, and its close
returns at once. The wait it saves depends on the disk: 0.25 to 0.46 s per worker of the reference kit's 16-worker text
bake on an ext4 disk 94% full, in its map and again in its pack. XFS writes nothing back for an empty file truncated
again, so there the patch changes nothing.

`datasets` learns that a parallel map's workers are done only when a read of their empty result queue times out, 50 ms
after the last result. Every coordinated operation also installs `patch_datasets_result_wait`: on a pool that forks its
workers, each job queues an end marker after its last result, whether it returns or raises, and the read stops at the
last job's marker, which takes 0.05 s off each such map of the reference kit's text bake. A job's error raises once
every job has returned, as a `RuntimeError` holding its traceback when the pool could not rebuild it in the parent, and
a worker that dies raises at once. Inside a coordinated operation that maps in workers, the jobs write their results to
a pipe the workers inherit rather than to a queue that a manager process serves, which saves the 0.03 s of starting,
calling and stopping that process in the kit's tokenizing map. A read takes a result only once all its bytes are in, so
a worker that dies halfway through one still raises as dead, and a job whose write breaks off raises its own error. A
read in another thread or in a forked process, or after a read that stopped early, takes a manager's queue, and a job
whose worker was forked outside the operation raises. So does a read that ends without a job's end marker though the
job returned: its results were lost on the way. An operation started in another thread while one has the pipe open, or
in a process forked while one had, makes none, and its reads take a manager's queue too. A pool that spawns its
workers, as `save_to_disk` and `push_to_hub` with `num_proc` do, keeps the `datasets` reader: its workers would import
Halo to read the marker.

A coordinated operation that maps in workers freezes every object of its process (`gc.freeze`) until it returns, so a
collection in a forked worker walks only the objects the worker made. A full collection there would walk all the
objects it inherited and write to each one's header, copying every page they sit on. A worker forked while the parent's
collector is close to a full collection runs one within its first batches: in the reference kit's text bake, each of
the 16 map workers then spent 0.32 to 0.45 s on it. Only the outermost of nested operations unfreezes, which returns
every frozen object to the oldest generation.

`--mode text` tokenizes each map batch of documents in one tokenizer call (`build_text_batch_processor`,
`halo/data/pipeline/text_rows.py`), with the ids one call per document gives, and writes no row for a document with
no text or none the tokenizer reads, so a text bake runs no filter after its map. Each batch arrives as an Arrow
table and returns as one, its all-ones attention mask built
from the row lengths rather than by the tokenizer. The map is `coordinated_balanced_map`
(`halo/data/pipeline/coordinated_map.py`): it cuts the documents into runs of about 64 with equal text bytes, and
`datasets` hands each worker an equal count of runs, so every worker tokenizes about an equal share of the text where
an equal count of rows would leave the others waiting on the one with the longest documents. The cuts depend on the
rows alone, alike on every rank and on a resume at another worker count, and the rows come back in order. Its cache
name holds the run size, so it never completes the shards a plain map left. A tokenizer whose model class overrides `_encode_plus` can encode one
text and a batch differently (CodeLlama splits `<FILL_ME>` out of a single string only), so it is called once per
document.

Under `--tokenizer_backend hf`, a batch the library fast tokenizer would encode in its Rust backend goes through
gigatoken's encoder instead, where the package is installed (the images install it) and gives the ids of the
tokenizer's own call on every equivalence probe and on every added token inside a word, the probes encoded as the map
encodes them, in order and again in reverse, so that each also follows the others in gigatoken's pretoken cache
(`build_gigatoken_text_encoder`, `halo/model_loading/tokenizer_backend.py`). The encoder is built once before the map,
so forked workers inherit it, and each worker encodes one text at a time on its own thread: gigatoken's batch encode
returns an awkward array, and importing awkward costs a bake more than batching saves. Each text reaches gigatoken as
the UTF-8 bytes of the batch's Arrow column, and only the per-text checks below decode a text past ASCII. A column whose
bytes are not UTF-8 raises, since Arrow reads a Parquet string column without checking them. `prepare_dataset.py` builds
gigatoken's own tokenizer, the longest part of that build, while its input loads, and the next encoder built for the
tokenizer takes it where the Rust backend and encoding state are still those it was built from. The encoder returns each
text's id count and all the ids as two arrays, and the map cuts, ends and writes the rows on those arrays, so no id
gigatoken gives becomes a Python object.

The HF encode stays where the two could part:

- gigatoken does not implement the tokenizer: it refuses a WordPiece model or a split pattern it has no fast path for.
- The tokenizer has a setting gigatoken does not follow: an added token matched on whole words only (`single_word`) or
  on normalized text, `split_special_tokens`, BPE dropout, a `continuing_subword_prefix` or `end_of_word_suffix`, or a
  custom Python normalizer or pre-tokenizer. On a model with byte fallback, gigatoken's sentencepiece backend does not
  read `ignore_merges`. For a character missing from the vocabulary it also keeps whichever of the character's byte
  tokens exist, where the library needs them all and otherwise writes the unknown token, if it has one. Such a model
  keeps the HF encode under `ignore_merges` or where it lacks a byte token a character can need.
- Its normalizer holds a kind other than `Replace`, `Prepend` and `Strip`, and is not NFC alone. The tokenizers
  library's Unicode normalization forms read older tables than gigatoken's: NFC reorders and composes otherwise around
  108 combining marks of Unicode 10.0 to 15.0. Under NFC alone (the Qwen family), only a text not in NFC already keeps
  the HF encode; in a `Sequence`, a step before NFC can take a text out of NFC, so every text keeps it.
- Its pre-tokenizer is none of the shapes gigatoken reads alike: regex `Split` steps isolating their matches followed by
  a `ByteLevel` with neither regex nor prefix space (the GPT-4 style), a `ByteLevel` alone with its regex and no prefix
  space, a `Metaspace` alone, or Gemma 4's `Split` on the space. gigatoken reads every `Split` as isolating and not
  inverted, a lone `ByteLevel` always with its regex and one in a `Sequence` never, and keeps only the `Split` steps of
  a `Sequence`. Gemma 4 splits on the space, merged with the previous piece, after its lone `Replace` normalizer has
  turned every space into `▁`. The tokenizers library normalizes before it pre-tokenizes, so that `Split` never matches.
  gigatoken reads a model with byte fallback with its sentencepiece backend, which takes that `Split` for no
  pre-tokenizer at all, refuses one on another character or with another behavior, and does not read `invert`. The text
  encoder accepts the `Split` only on the space, merged with the previous piece and not inverted, behind one `Replace`
  of the space by text without one, ahead of a model with byte fallback. gigatoken's other backend refuses Gemma 4's
  vocabulary without byte fallback.
- gigatoken encodes a probe otherwise, or Python's Unicode database is newer than 15.0.
- For one batch: an added token, its flags, the normalizer, the pre-tokenizer, the model's options or the Rust backend
  itself changed after the processor was built. A model replaced in place by one of the same type, size and options is
  not seen.
- For one text: it holds a code point Python's Unicode database (15.0) leaves unassigned, or the normalizer is NFC
  alone and the text is not in NFC under that database. gigatoken's regex classes the letters, marks and digits of
  Unicode 17.0, where the tokenizers library's stops at 16.0, so a contraction or a digit group next to one splits
  otherwise. A text in NFC under Python's tables, holding only code points they assign, is in NFC under every version's
  tables: a later version normalizes it alike (Unicode's normalization stability), and an earlier one, such as the
  tokenizers library's, reads each code point it does not know as a starter that nothing reorders or composes across.

The ids are checked on the probes only: on 22,000 random and FineWeb texts each, gigatoken gave the HF ids on all 18
cached tokenizers it accepts that hold no NFC, Inkling 2, gpt-oss, Mistral, Nemotron, GLM and LFM among them, and the
GPT-2, cl100k and o200k split regexes and `Replace`, `Prepend` and `Strip` agree with the tokenizers library's on every
code point Unicode 15.0 assigns. Through the routing, the encoder gave the HF ids of all 17 cached Qwen tokenizers,
Qwen2.5-VL to Qwen3.8, on 20,000 FineWeb-Edu rows and 20,000 random texts each, 7,671 of them in NFC. The library's NFC
changed none of 1,552,862 random texts in NFC over every combining mark and canonical composite, 1,021,051 of which hold
one of the 108 code points its tables lack. With Gemma 4's `Split` accepted, the encoder gave the HF ids of both cached
Gemma 4 tokenizers on 20,000 FineWeb-Edu rows and 20,000 random texts of spaces, tabs, newlines and `▁` each. On Gemma 4
26B-A4B it also gave them on 261,864 texts, one per vocabulary token other than the added and byte tokens, with `▁`
written as a space. The same held on 44,096 texts built to cut a piece the library keeps whole. Among them are every
vocabulary token holding `▁` past its first character, written with spaces, and space runs of up to 64. Others put
random code points or added tokens between spaces, and two are a 1 MB text and a 100 KB word.

On 100,000 FineWeb rows (106.5M Inkling 2 tokens), 16 workers pinned to 16 cores map the text in 0.7 s through gigatoken and in 8.3 s with the HF encode (the reference kit's map stage).

The filter dropping rejected rows in the other bakes (`coordinated_drop_rejected_rows`) checks a token-id column on its
Arrow buffers, a batch at a time (`valid_token_row_mask`), and keeps the rows `is_valid_example` keeps. A column of
another type, such as an RL prompt, and rows formatted as arrays (numpy, torch, pandas or a transform), which the
predicate judges apart from lists, take `is_valid_example` row by row; on token ids that costs about seven times as
much.

The pack runs on up to `--num_proc` workers, one per 64 batches or per 512 MiB of token lists, whichever gives more, so
a pack under 128 batches and 1 GiB runs in process. Under two shares of the reference kit's rows, starting the workers
costs about what they save: its 100 batches (442 MB of ids) pack in 0.17 s in process, against 0.20 s on 2 workers and
0.29 s on 16. A batch costs about 0.7 ms however short its rows, so the batches count as well as the bytes: 740 batches
of 8 to 24 tokens a row pack in 0.14 s on the 11 workers the rule gives, against 0.51 s in process. The bytes set the
count for rows past about 2,000 tokens (8 MiB a batch): 64 batches of 8,192-token rows pack in 0.31 s on their 3
workers, against 0.44 s in process and 0.35 s on 16. TRL packs each 1000-row batch on its own, so every worker packs
whole batches and the artifact holds the same rows at any worker count. `bfd` and `bfd_split` bin a batch as TRL's
`_pack_bfd` does, from its row lengths alone, finding each row's bin by bisection where TRL walks a segment tree in
Python, and copy each column's ids at most once, flattening a list view of the items' spans in bin order, where TRL
copies every list on its filter, its cut and its take. On the reference kit's FineWeb rows at `max_length` 4096, a
1000-row batch packs in 1.0 ms instead of 7.9 ms, into the same rows. Packed rows store no `attention_mask` (the
packing collator builds its own and drops it), so a packed full-sequence text artifact holds `input_ids` and
`seq_lengths` alone, about 4 bytes per token.

Hub and S3 `--overwrite` both delete the marker first and re-upload it after the payload, so an
interrupted upload reads as raw (a loud failure) instead of as a silently truncated preprocessed
dataset. Neither clears the destination up front. The S3 writer overwrites objects in place and sweeps
the ones the new tree does not carry after the payload and before the marker; the Hub upload deletes the old
bake's `dataset_dict.json`, `train/` and `test/` files it does not replace, keeping the dataset card.

Training does not read a Hub-published dataset in place: `load_dataset` on a saved tree returns its
sidecar files as rows, so a preprocessed dataset named by its Hub id (`org/name`) is refused at startup.
Download it first, into an empty directory (`hf download org/name --repo-type dataset --local-dir <dir>`), and
point `dataset:` at it. A copy over an earlier bake (that download, `rsync` without `--delete`) can leave one bake's
shard index beside another's rows; training refuses a dataset whose shard index disagrees with its stamp's
`num_shards`.

## Sharded loading

Point the training config at the dataset (`dataset: "s3://my-bucket/preprocessed/my_dataset"`); each
data-parallel rank then loads only its own shards. How ranks split them, the
`num_shards >= data_parallel_size` requirement and what a starved rank does:
[Distributed Data Loading](../parallelism/data-loading.md#pre-processed-sharded-datasets).

Size `--num_shards` to the largest DP degree you train at; a multiple of it balances evenly. A run on
64 GPUs across 8 nodes (DP 64, no CP/TP) takes `--num_shards 64`.

> [!WARNING]
> **Verify the effective shard count**
>
> `prepare_dataset` drops empty shards when a split has fewer examples than `--num_shards`, so the
> effective count can be smaller than requested, typically on the test split. It warns at the end
> of preparation, naming the resulting ceiling ("this dataset can only train at
> `data_parallel_size <= N`"); only `shard_index.json` records the real per-split count
> (`num_shards=len(shards)`), while `metadata.json` keeps the requested value.
