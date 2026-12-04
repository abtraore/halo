"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids. Also the
gigatoken text encoder the raw-text map uses under ``hf`` where it matches the tokenizer's call on that probe set."""

from __future__ import annotations

import json
import logging
import unicodedata
import weakref
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from halo.runtime.ranks import is_global_main_process

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "  leading,   inner\t\ttabs\r\nCRLF\n\n\nruns of newlines and a trailing space ",
    "1 12 123 1234 12345678901234567890 3.14159 1,000,000 0x1F 2026-12-03",
    "it's I'M you're THEY'LL we've she'd don't 'quoted' O'Brien",
    "中文 日本語のテキスト 한국어 العربية हिन्दी ภาษาไทย русский ελληνικά עברית",
    "é à ñ zero​width‍﻿ nbsp thin ideographic　space",
    "control \x00\x01\x07\x1b\x7f chars, family 👨‍👩‍👧‍👦 skin 👍🏽 flag 🇫🇷 math ∑∫√∞≠≤",
    "!!!???...,,,;;;:::---___***###@@@$$$%%%^^^&&&((()))[[[]]]{{{}}}",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4
_ASCII_BYTES = bytes(range(128))

# The gigatoken tokenizer each tokenizer's warm-up built, beside the Rust backend and encoding state it was built from,
# until the tokenizer's next text encoder build takes it. Weak, as a dropped tokenizer must not be kept alive, which
# holds while gigatoken's tokenizer keeps no reference to it.
_warmed_gigatoken_tokenizers: weakref.WeakKeyDictionary[Any, tuple[Any, tuple | None, Any]] = (
    weakref.WeakKeyDictionary()
)


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _encoding_state(tokenizer: PreTrainedTokenizerFast) -> tuple | None:
    """What decides a fast tokenizer's ids besides its model's vocabulary and merges: the special-token split, the
    model's vocabulary size and options, the added tokens with their matching flags, the normalizer and the
    pre-tokenizer. None where the normalizer or pre-tokenizer is a custom Python one, which tokenizers cannot
    serialize. Cheap enough to read per batch, where a count with the added tokens builds the whole vocabulary."""
    backend = tokenizer.backend_tokenizer
    try:
        components = tuple(
            None if part is None else part.__getstate__() for part in (backend.normalizer, backend.pre_tokenizer)
        )
    except OSError:  # a caller's own, a deadline handler's say
        raise
    except Exception:  # tokenizers raises a bare Exception for a custom component
        return None
    model = backend.model
    return (
        tokenizer.split_special_tokens,
        backend.get_vocab_size(with_added_tokens=False),
        tuple(
            (index, token.content, token.special, token.single_word, token.lstrip, token.rstrip, token.normalized)
            for index, token in backend.get_added_tokens_decoder().items()
        ),
        components,
        type(model).__name__,
        tuple(
            getattr(model, name, None)
            for name in (
                "dropout",
                "unk_token",
                "fuse_unk",
                "byte_fallback",
                "ignore_merges",
                "continuing_subword_prefix",
                "end_of_word_suffix",
            )
        ),
    )


def _has_unassigned_code_point(document: bytes) -> bool:
    """Whether ``document``, UTF-8, holds a code point Python's Unicode database (15.0 on Python 3.12) leaves
    unassigned. gigatoken's regex classes the letters, marks and digits Unicode 17.0 added, where the tokenizers
    library's stops at 16.0, so a contraction or a digit group next to one splits otherwise. Decodes only the bytes
    past ASCII: no character past ASCII holds an ASCII byte in UTF-8."""
    if document.isascii():
        return False
    return any(unicodedata.category(char) == "Cn" for char in set(document.translate(None, _ASCII_BYTES).decode()))


def _is_in_nfc(document: bytes) -> bool:
    """Whether ``document``, UTF-8, is in NFC under Python's Unicode database. Holding only code points it assigns, such
    a text is in NFC under every other version's tables too: a later one normalizes it alike (Unicode's normalization
    stability), and an earlier one, such as the tokenizers library's, reads each code point it does not know as a
    starter that nothing reorders or composes across, and each piece of the text between two of them is in NFC."""
    return document.isascii() or unicodedata.is_normalized("NFC", document.decode())


def _is_lone_nfc(normalizer: Any) -> bool:
    """Whether ``normalizer`` is NFC alone, which the text encoder follows by sending a text not in NFC already to the
    tokenizer. In a ``Sequence``, a step before it can take a text in NFC out of it."""
    return normalizer is not None and json.loads(normalizer.__getstate__())["type"] == "NFC"


def _split_rows(lengths: np.ndarray, ids: np.ndarray) -> list[np.ndarray]:
    """Each text's ids, from the texts' id counts and all their ids in order."""
    return [ids[end - length : end] for length, end in zip(lengths, np.cumsum(lengths), strict=True)]


class GigatokenTextEncoder:
    """``tokenizer(texts, add_special_tokens=False)``'s ids for the tokenizer state it was verified on, as each text's id
    count and all the ids in order, through gigatoken's encode of one text's UTF-8 bytes at a time on the calling
    thread, and a text gigatoken may read otherwise through the tokenizer itself. A forked worker uses the Rust
    tokenizer it inherits; pickling drops it, and the receiving process rebuilds it lazily."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast, gigatoken_tokenizer: Any = None) -> None:
        """``gigatoken_tokenizer``: one built ahead for this state of ``tokenizer``, else one is built here."""
        self._hf = tokenizer
        self._backend = tokenizer.backend_tokenizer
        self._state = _encoding_state(tokenizer)
        self._nfc = _is_lone_nfc(self._backend.normalizer)
        self._encoder = gigatoken.Tokenizer(tokenizer) if gigatoken_tokenizer is None else gigatoken_tokenizer

    def __call__(self, documents: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
        """The ids of ``documents``, each a text's UTF-8 bytes, which reach gigatoken as they are."""
        if self._encoder is None:
            self._encoder = gigatoken.Tokenizer(self._hf)
        to_tokenizer = [self._is_read_otherwise(document) for document in documents]
        lengths, ids = self._encode_on_gigatoken(
            [document for document, routed in zip(documents, to_tokenizer, strict=True) if not routed]
        )
        if not any(to_tokenizer):
            return lengths, ids
        own = iter(
            self._hf(
                [document.decode() for document, routed in zip(documents, to_tokenizer, strict=True) if routed],
                add_special_tokens=False,
                return_attention_mask=False,
                verbose=False,
            )["input_ids"]
        )
        fast_rows = iter(_split_rows(lengths, ids))
        rows = [np.asarray(next(own) if routed else next(fast_rows), dtype=np.int64) for routed in to_tokenizer]
        return np.array([row.size for row in rows], dtype=np.int64), np.concatenate(rows)

    def is_built_for(self, tokenizer: PreTrainedTokenizer) -> bool:
        """Whether ``tokenizer`` is the one this was verified on, on the same Rust backend, with every setting
        :func:`_encoding_state` reads unchanged since. A model replaced in place by one of the same type, size and
        options passes: telling them apart would serialize the whole vocabulary per batch."""
        return (
            tokenizer is self._hf
            and tokenizer.backend_tokenizer is self._backend
            and _encoding_state(tokenizer) == self._state
        )

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_encoder": None}

    def _is_read_otherwise(self, document: bytes) -> bool:
        """Whether gigatoken may read ``document``, UTF-8, otherwise than the tokenizer: it holds a code point newer
        than Python's Unicode database, or the tokenizer normalizes to NFC and the text is not in NFC already."""
        return _has_unassigned_code_point(document) or (self._nfc and not _is_in_nfc(document))

    def _encode_on_gigatoken(self, documents: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
        """gigatoken's ids for each of ``documents``, UTF-8 bytes, as each one's id count and all the ids. One
        ``encode`` per document, each a numpy array: the batch encode returns an awkward array, whose import costs a
        bake more CPU than the batch saves."""
        rows = [self._encoder.encode(document) for document in documents]
        lengths = np.array([row.size for row in rows], dtype=np.int64)
        return lengths, np.concatenate(rows) if rows else np.zeros(0, dtype=np.uint32)


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated, one text
    per call or the probes as one batch, as a batched text map encodes them."""
    probes = _equivalence_probes(tokenizer)
    expected = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in probes]
    if [list(ids) for ids in proxy(probes, add_special_tokens=False)["input_ids"]] != expected:
        raise ValueError(
            f"gigatoken backend diverges from the HF tokenizer ({tokenizer.name_or_path}) on a batch of "
            f"{len(probes)} probe texts encoded in one call. Use tokenizer_backend='hf'."
        )
    for text in probes:
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def _find_unverified_normalizer(normalizer: Any) -> str | None:
    """The first kind in ``normalizer``, read through a ``Sequence``, other than Replace, Prepend and Strip, or None.
    Those three agree with gigatoken on every code point Unicode 15.0 assigns, while the library's normalization forms
    read older tables than gigatoken's (NFC orders 108 combining marks of Unicode 10.0 to 15.0 apart)."""
    pending = [] if normalizer is None else [json.loads(normalizer.__getstate__())]
    while pending:
        part = pending.pop()
        if part["type"] == "Sequence":
            pending.extend(part["normalizers"])
        elif part["type"] not in ("Replace", "Prepend", "Strip"):
            return part["type"]
    return None


def _is_isolating_regex_split(part: dict[str, Any]) -> bool:
    return (
        part["type"] == "Split"
        and "Regex" in part["pattern"]
        and part["behavior"] == "Isolated"
        and not part["invert"]
    )


def _is_idle_split(state: dict[str, Any], backend: Any) -> bool:
    """Whether ``state``, ``backend``'s pre-tokenizer's, is Gemma 4's Split: on the space, merged with the previous
    piece and not inverted, behind a normalizer that is one Replace of the space by text without one, ahead of a model
    with byte fallback. The library normalizes before it pre-tokenizes, so this Split never matches. gigatoken reads a
    model with byte fallback with its sentencepiece backend, which takes this Split for no pre-tokenizer at all, refuses
    one on another character or with another behavior, and does not read ``invert``; its other backend refuses Gemma
    4's vocabulary without byte fallback."""
    if state["type"] != "Split" or backend.normalizer is None:
        return False
    replace = json.loads(backend.normalizer.__getstate__())
    return (
        state["pattern"] == {"String": " "}
        and state["behavior"] == "MergedWithPrevious"
        and not state["invert"]
        and replace["type"] == "Replace"
        and replace["pattern"] == {"String": " "}
        and " " not in replace["content"]
        and getattr(backend.model, "byte_fallback", False)
    )


def _find_unverified_pre_tokenizer(backend: Any) -> str | None:
    """``backend``'s pre-tokenizer's kinds where it is none of the shapes gigatoken reads as the library does, or None:
    regex Splits isolating their matches then a ByteLevel with neither regex nor prefix space, a ByteLevel alone with
    its regex and no prefix space, a Metaspace alone, or Gemma 4's Split, which its normalizer leaves nothing to match
    (:func:`_is_idle_split`). gigatoken reads every Split as isolating and not inverted, a ByteLevel alone always with
    its regex and one in a Sequence never, and keeps only the Split steps of a Sequence."""
    if backend.pre_tokenizer is None:
        return None
    state = json.loads(backend.pre_tokenizer.__getstate__())
    if _is_idle_split(state, backend):
        return None
    if state["type"] == "Sequence":
        *splits, last = state["pretokenizers"] or [state]
        if (
            splits
            and all(_is_isolating_regex_split(part) for part in splits)
            and last["type"] == "ByteLevel"
            and not last["use_regex"]
            and not last["add_prefix_space"]
        ):
            return None
        return "Sequence[" + ", ".join(part["type"] for part in state["pretokenizers"]) + "]"
    if state["type"] == "Metaspace" or (
        state["type"] == "ByteLevel" and state["use_regex"] and not state["add_prefix_space"]
    ):
        return None
    return state["type"]


def _lacks_a_fallback_byte(backend: Any) -> bool:
    """Whether a character can reach ``backend``'s model and need a byte whose ``<0xHH>`` token its vocabulary lacks: a
    byte past ASCII, or an ASCII one whose character is neither in the vocabulary nor an added token. The model falls
    back on its own vocabulary only, and an added token is matched before the model."""
    return any(
        backend.model.token_to_id(f"<0x{byte:02X}>") is None
        and (byte >= 0x80 or backend.token_to_id(chr(byte)) is None)
        for byte in range(256)
    )


def _find_text_encoder_refusal(tokenizer: PreTrainedTokenizerFast) -> str | None:
    """Why gigatoken cannot give ``tokenizer``'s ids, whatever the probes show, or None: gigatoken matches every added
    token whole, anywhere and on the raw text, takes every merge, and marks no word piece. Its sentencepiece backend,
    which reads a model with byte fallback, does not read ``ignore_merges``, and for a character missing from the
    vocabulary keeps whichever of its byte tokens exist, where the library needs them all and otherwise writes the
    unknown token, if it has one."""
    if tuple(int(part) for part in unicodedata.unidata_version.split(".")) > (15, 0, 0):
        return f"Python's Unicode database is {unicodedata.unidata_version}, newer than the tokenizers library's regex"
    if _encoding_state(tokenizer) is None:
        return "its normalizer or pre-tokenizer is a custom Python one"
    backend = tokenizer.backend_tokenizer
    added = backend.get_added_tokens_decoder().values()
    normalizer = None if _is_lone_nfc(backend.normalizer) else _find_unverified_normalizer(backend.normalizer)
    if normalizer is not None:
        return f"its normalizer holds {normalizer}, which gigatoken was not checked against"
    pre_tokenizer = _find_unverified_pre_tokenizer(backend)
    if pre_tokenizer is not None:
        return f"its pre-tokenizer {pre_tokenizer} is not one gigatoken reads alike"
    if tokenizer.split_special_tokens:
        return "it splits special tokens (split_special_tokens)"
    if any(token.single_word for token in added):
        return "an added token matches whole words only (single_word)"
    if backend.normalizer is not None and any(token.normalized for token in added):
        return "an added token is matched on the normalized text"
    if getattr(backend.model, "dropout", None):
        return "its BPE model skips merges at random (dropout)"
    if getattr(backend.model, "byte_fallback", False) and getattr(backend.model, "ignore_merges", False):
        return "its BPE model with byte fallback keeps a word its vocabulary holds whole (ignore_merges)"
    if getattr(backend.model, "byte_fallback", False) and _lacks_a_fallback_byte(backend):
        return "its BPE model with byte fallback lacks a byte token that a character can need"
    if getattr(backend.model, "continuing_subword_prefix", None) or getattr(backend.model, "end_of_word_suffix", None):
        return "its model marks word pieces (continuing_subword_prefix or end_of_word_suffix)"
    return None


def _is_faithful_on_probes(encoder: GigatokenTextEncoder, tokenizer: PreTrainedTokenizerFast) -> bool:
    """Whether ``encoder``'s gigatoken gives ``tokenizer(text, add_special_tokens=False)``'s ids on every equivalence
    probe and on every added token inside a word, encoded as the map encodes them, in order and again in reverse, so
    each probe follows other texts in gigatoken's pretoken cache. Read past the encoder's routing, which would send the
    whole added-token probe to the tokenizer for one added token holding a code point newer than Python's Unicode
    database."""
    added = [token.content for token in tokenizer.backend_tokenizer.get_added_tokens_decoder().values()]
    probes = [*_equivalence_probes(tokenizer), "".join(f"x{token}y {token}\n" for token in added)]
    expected = tokenizer(probes, add_special_tokens=False)["input_ids"]
    documents = [probe.encode() for probe in probes]
    in_order = [row.tolist() for row in _split_rows(*encoder._encode_on_gigatoken(documents))]
    in_reverse = [row.tolist() for row in _split_rows(*encoder._encode_on_gigatoken(documents[::-1]))]
    return in_order == expected and in_reverse[::-1] == expected


def _has_identity_equality(tokenizer: Any) -> bool:
    """Whether ``tokenizer``'s class compares and hashes by identity, as a weak dictionary keyed by it needs: every
    lookup would call an equality of its own, and two tokenizers equal by it would share one entry."""
    kind = type(tokenizer)
    return kind.__eq__ is object.__eq__ and kind.__hash__ is object.__hash__


def _take_warmed_gigatoken_tokenizer(tokenizer: PreTrainedTokenizerFast) -> Any:
    """The gigatoken tokenizer ``tokenizer``'s warm-up built, removed so that no later build takes it, where the
    tokenizer still has the Rust backend and encoding state it was built from; else None."""
    if not _has_identity_equality(tokenizer):  # never warmed
        return None
    warmed = _warmed_gigatoken_tokenizers.pop(tokenizer, None)
    if warmed is None or warmed[0] is not tokenizer.backend_tokenizer or warmed[1] != _encoding_state(tokenizer):
        return None
    return warmed[2]


def build_gigatoken_text_encoder(tokenizer: PreTrainedTokenizerFast) -> GigatokenTextEncoder | None:
    """A :class:`GigatokenTextEncoder` for ``tokenizer``, or None where gigatoken is not installed, the tokenizer has a
    setting gigatoken does not follow, gigatoken cannot read it, or it gives other ids on a probe. Takes the gigatoken
    tokenizer :func:`warm_gigatoken_text_encoder` built, whether or not it builds an encoder."""
    if gigatoken is None:
        return None
    warmed = _take_warmed_gigatoken_tokenizer(tokenizer)
    encoder, refusal = None, _find_text_encoder_refusal(tokenizer)
    if refusal is None:
        try:
            encoder = GigatokenTextEncoder(tokenizer, warmed)
        except OSError:  # a caller's own, a deadline handler's say: gigatoken reads no file here
            raise
        except Exception as exc:  # gigatoken raises RuntimeError on a model or pre-tokenizer it does not implement
            refusal = f"gigatoken cannot read it ({exc})"
    if encoder is not None and not _is_faithful_on_probes(encoder, tokenizer):
        encoder, refusal = None, "gigatoken encodes a probe otherwise"
    if refusal is not None and is_global_main_process():
        logger.info("The text map keeps the HF encode for %s: %s.", tokenizer.name_or_path, refusal)
    return encoder


def warm_gigatoken_text_encoder(tokenizer: PreTrainedTokenizerFast) -> None:
    """Precompile, for the next :func:`build_gigatoken_text_encoder` of ``tokenizer``, its longest part: gigatoken's
    own tokenizer, the Rust encoder it makes of the tokenizer's JSON, where gigatoken is installed and refuses no
    setting of the tokenizer. The caller changes no vocabulary or merge of the tokenizer's model in place before that
    build: the encoding state does not see them. A tokenizer whose class defines its own equality is not warmed."""
    if gigatoken is None or not _has_identity_equality(tokenizer) or _find_text_encoder_refusal(tokenizer) is not None:
        return
    try:
        _warmed_gigatoken_tokenizers[tokenizer] = (
            tokenizer.backend_tokenizer,
            _encoding_state(tokenizer),
            gigatoken.Tokenizer(tokenizer),
        )
    except OSError:  # a caller's own, a deadline handler's say: gigatoken reads no file here
        raise
    except Exception:  # the build meets what gigatoken raises again, and reports it
        pass


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor
