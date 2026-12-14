"""Halo/Transformers model loader and batched generator for Inkling-2-Mini base and LoRA adapters."""

from __future__ import annotations

import logging
import os
import random
from typing import Any

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import RemoteEntryNotFoundError
from peft import PeftConfig
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from competition.ft_inkling.schemas import extract_inkling_final_text
from halo.checkpoint.format import ADAPTER_CONFIG_FILE
from halo.checkpoint.tools.adapter_merge import (
    adapter_base_trust,
    apply_adapter,
    load_base_for_adapter,
    load_task_base_model,
)
from halo.checkpoint.tools.offline_export import load_task_model, resolve_adapter_base_revision
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.tokenizer_setup import (
    load_processing_class,
    resolve_peft_processing_class,
    resolve_tokenizer,
)

logger = logging.getLogger(__name__)

_FALLBACK_PAD_STR = "<|endoftext|>"
_CANDIDATE_EOS_STRS = (
    "<|content_model_end_sampling|>",
    "<|end_turn|>",
    "<|eot_id|>",
    "<|im_end|>",
    "<|endoftext|>",
)


def _resolve_local_or_hub_adapter(model_path: str) -> str | None:
    """Return a local directory containing adapter_config.json if model_path is a PEFT adapter, else None."""
    if os.path.isdir(model_path):
        if os.path.isfile(os.path.join(model_path, ADAPTER_CONFIG_FILE)):
            return model_path
        return None
    try:
        hf_hub_download(repo_id=model_path, filename=ADAPTER_CONFIG_FILE)
    except RemoteEntryNotFoundError:
        return None
    return snapshot_download(repo_id=model_path)


def _configure_tokenizer(
    tokenizer: PreTrainedTokenizerBase, model: PreTrainedModel
) -> tuple[PreTrainedTokenizerBase, list[int]]:
    """Configure left-padding and collect EOS stop token IDs for batched Inkling-2-Mini generation."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        vocab = tokenizer.get_vocab()
        if _FALLBACK_PAD_STR in vocab:
            tokenizer.pad_token = _FALLBACK_PAD_STR
        elif tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise ValueError("Tokenizer defines neither pad_token nor eos_token and lacks <|endoftext|>.")

    stop_ids: list[int] = []
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        stop_ids.append(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        stop_ids.extend(int(x) for x in gen_eos if x is not None)
    if tokenizer.eos_token_id is not None:
        stop_ids.append(int(tokenizer.eos_token_id))
    vocab = tokenizer.get_vocab()
    for stop_str in _CANDIDATE_EOS_STRS:
        if stop_str in vocab:
            stop_ids.append(int(vocab[stop_str]))
    # Deduplicate while preserving order.
    dedup_stops = list(dict.fromkeys(stop_ids))
    if not dedup_stops and tokenizer.pad_token_id is not None:
        dedup_stops = [int(tokenizer.pad_token_id)]
    return tokenizer, dedup_stops


def _set_seed(seed: int) -> None:
    """Set Python and PyTorch RNG seeds for reproducible sampling."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HaloModelRunner:
    """Loads Inkling-2-Mini (base or PEFT adapter merged in memory) and runs batched generation."""

    def __init__(
        self,
        model_path: str,
        *,
        revision: str | None = None,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype

        # A pinned base needs no adapter probe, including when replayed from the offline Hub cache.
        adapter_dir = None if revision else _resolve_local_or_hub_adapter(model_path)
        if adapter_dir is not None:
            logger.info("Detected PEFT adapter at %s; loading base and merging in memory.", adapter_dir)
            peft_config = PeftConfig.from_pretrained(adapter_dir)
            base_path = peft_config.base_model_name_or_path
            if not base_path:
                raise ValueError(f"Adapter at {adapter_dir} declares no base_model_name_or_path.")
            trust = adapter_base_trust(adapter_dir, None)
            revision = resolve_adapter_base_revision(base_path, peft_config.revision, None)

            def _load_base(path: str, *, excuse_task_head: bool, text_only: bool = False):
                return load_task_base_model(
                    path,
                    "causal_lm",
                    dtype,
                    device,
                    1,
                    excuse_task_head=excuse_task_head,
                    text_only=text_only,
                    trust_remote_code=trust,
                    revision=revision,
                )

            base = load_base_for_adapter(
                adapter_dir,
                base_path,
                _load_base,
                excuse_task_head=bool(getattr(peft_config, "modules_to_save", None)),
                log=logger.info,
            )
            adapter_proc = load_processing_class(adapter_dir, trust_remote_code=trust)
            base_proc = load_processing_class(base_path, trust_remote_code=trust, revision=revision)
            processing_class = resolve_peft_processing_class(adapter_proc, base_proc, text_only=base.text_only)
            if processing_class is None:
                raise OSError(f"Could not load tokenizer/processor from {adapter_dir} or {base_path}.")
            peft_model = apply_adapter(
                adapter_dir,
                base.model,
                adapter_processor=adapter_proc,
                base_processor=base_proc,
                log=logger.info,
            )
            self.model = peft_model.merge_and_unload()
            self.base_model_path = base_path
            self.is_adapter = True
        else:
            logger.info("Loading base or merged checkpoint from %s.", model_path)
            self.model = load_task_model(
                model_path,
                "causal_lm",
                excuse_task_head=True,
                dtype=dtype,
                device_map=device,
                revision=revision,
            )
            apply_family_patches(self.model.config, None)
            processing_class = load_processing_class(model_path, trust_remote_code=False, revision=revision)
            if processing_class is None:
                raise OSError(f"Could not load tokenizer/processor from {model_path}.")
            self.base_model_path = model_path
            self.is_adapter = False

        self.model.eval()
        raw_tokenizer = resolve_tokenizer(processing_class)
        self.tokenizer, self.stop_token_ids = _configure_tokenizer(raw_tokenizer, self.model)
        logger.info(
            "Model ready: base=%s adapter=%s pad_id=%s stop_ids=%s",
            self.base_model_path,
            self.is_adapter,
            self.tokenizer.pad_token_id,
            self.stop_token_ids,
        )

    def _format_chat(self, system_prompt: str, user_prompt: str) -> str:
        """Render system + user messages through the model's chat template."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            return str(self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        return f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:\n"

    def generate_batch(
        self,
        prompts: list[tuple[str, str]],
        *,
        seed: int,
        batch_size: int = 16,
        max_new_tokens: int = 2048,
        temperature: float = 0.2,
        top_p: float = 0.95,
    ) -> tuple[list[str], dict[str, Any]]:
        """Generate completions for (system_prompt, user_prompt) pairs with fixed seed and sampling params."""
        _set_seed(seed)
        rendered = [self._format_chat(sys_p, usr_p) for sys_p, usr_p in prompts]
        if rendered:
            logger.info("Prompt suffix sample: %r", rendered[0][-120:])
        outputs: list[str] = []
        total_prompt_tokens = 0
        total_new_tokens = 0
        truncated_in_thinking = 0

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.stop_token_ids,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.inference_mode():
            for start in range(0, len(rendered), batch_size):
                chunk = rendered[start : start + batch_size]
                encoded = self.tokenizer(chunk, return_tensors="pt", padding=True)
                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)
                prompt_width = input_ids.shape[1]
                total_prompt_tokens += int(attention_mask.sum().item())

                generated = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **gen_kwargs,
                )
                new_tokens = generated[:, prompt_width:]
                for prompt_str, row in zip(chunk, new_tokens, strict=True):
                    non_pad = row[row != self.tokenizer.pad_token_id]
                    total_new_tokens += int(non_pad.numel())
                    raw_decoded = self.tokenizer.decode(non_pad, skip_special_tokens=False)
                    prompt_opened_thinking = prompt_str.rstrip().endswith("<|content_thinking|>")
                    final_text, was_truncated = extract_inkling_final_text(
                        raw_decoded, prompt_opened_thinking=prompt_opened_thinking
                    )
                    if was_truncated:
                        truncated_in_thinking += 1
                    outputs.append(final_text)

        stats = {
            "prompt_tokens": total_prompt_tokens,
            "generated_tokens": total_new_tokens,
            "num_prompts": len(prompts),
            "mean_generated_tokens": round(total_new_tokens / max(1, len(prompts)), 2),
            "truncated_in_thinking": truncated_in_thinking,
        }
        return outputs, stats
