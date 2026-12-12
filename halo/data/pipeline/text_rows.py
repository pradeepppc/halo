"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, Sequence, Value
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.token_alignment import ALIGNED_ROW_COLUMNS, tokenize_aligned_training_conversation
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    encoded, _ = tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return encoded


def tokenize_aligned_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
) -> dict[str, list[int] | np.ndarray]:
    """:func:`tokenize_training_row` plus the teacher's tokens of the same text and the groups aligning the two
    (:func:`~halo.data.token_alignment.tokenize_aligned_training_conversation`), as int32 arrays: ``datasets`` stores
    ``input_ids`` as int32 by its name alone and would store these as int64."""
    tokenized = tokenize_aligned_training_conversation(
        tokenizer,
        teacher_tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return tokenized | {name: np.asarray(tokenized[name], dtype=np.int32) for name in ALIGNED_ROW_COLUMNS}


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    teacher_tokenizer: PreTrainedTokenizer | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed. A
    ``teacher_tokenizer`` adds the teacher's tokens of each training row and their alignment
    (:func:`tokenize_aligned_training_row`), the row dropped when either side is over ``max_length``."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    if teacher_tokenizer is not None:
        none_example.update({name: np.zeros(1, dtype=np.int32) for name in ALIGNED_ROW_COLUMNS})
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    if teacher_tokenizer is None:
        tokenize_row = functools.partial(
            tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs
        )
    else:
        tokenize_row = functools.partial(
            tokenize_aligned_training_row,
            tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
            eos_token_ids=eos_token_ids,
            **knobs,
        )

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if max(len(tokenized["input_ids"]), len(tokenized.get("teacher_input_ids", ()))) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


_FAST_TEXT_CHUNK_ROWS = 512
_INT32_MAX = (1 << 31) - 1


def can_fast_tokenize_text(tokenizer: Any) -> bool:
    """True when ``tokenizer`` can run ``backend_tokenizer.encode_batch_fast`` directly with exact parity to
    ``tokenizer(text, add_special_tokens=False, truncation=False)`` and int32 token IDs."""
    if type(tokenizer) is GigatokenTokenizerProxy or not isinstance(tokenizer, PreTrainedTokenizerFast):
        return False
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not callable(getattr(backend, "encode_batch_fast", None)):
        return False
    if backend.padding is not None or backend.truncation is not None:
        return False
    if getattr(tokenizer, "split_special_tokens", False):
        return False
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and eos_id > _INT32_MAX:
        return False
    return len(tokenizer) <= _INT32_MAX


def fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    *,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    include_attention_mask: bool = True,
    num_proc: int = 1,
) -> Dataset:
    """Batched Rust ``encode_batch_fast`` over Arrow text chunks with inline empty-row filtering and compact
    ``int32`` Arrow output. Shares the single immutable Rust tokenizer across ``ThreadPoolExecutor`` workers when
    ``TOKENIZERS_PARALLELISM`` is disabled (Halo's default), avoiding multiprocessing fork and tokenizer re-load."""
    feature_map: dict[str, Any] = {"input_ids": Sequence(Value("int32"))}
    if include_attention_mask:
        feature_map["attention_mask"] = Sequence(Value("int8"))
    features = Features(feature_map)
    schema = features.arrow_schema

    if len(dataset) == 0:
        empty = pa.Table.from_pydict({name: [] for name in feature_map}, schema=schema)
        return Dataset(InMemoryTable(empty), info=DatasetInfo(features=features))

    backend = tokenizer.backend_tokenizer
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    text_col = dataset.data.column(text_field)
    if dataset._indices is not None:
        text_col = text_col.take(dataset._indices.column(0))
    chunks = [text_col.slice(start, _FAST_TEXT_CHUNK_ROWS) for start in range(0, len(text_col), _FAST_TEXT_CHUNK_ROWS)]

    def _encode_chunk(chunk_col: pa.ChunkedArray) -> pa.Table | None:
        raw_texts = chunk_col.to_pylist()
        col_type = chunk_col.type
        if (
            chunk_col.null_count == 0
            and (pa.types.is_string(col_type) or pa.types.is_large_string(col_type))
            and all(raw_texts)
        ):
            valid_texts = raw_texts
        else:
            valid_texts = [t for t in raw_texts if isinstance(t, str) and t]
        if not valid_texts:
            return None

        encodings = backend.encode_batch_fast(valid_texts, add_special_tokens=False)
        if cap is not None:
            if add_eos:
                ids_list = []
                for enc in encodings:
                    ids = enc.ids
                    if len(ids) > cap:
                        ids = ids[:cap]
                    ids.append(eos_id)
                    ids_list.append(ids)
            else:
                ids_list = []
                for enc in encodings:
                    ids = enc.ids
                    if len(ids) > cap:
                        ids = ids[:cap]
                    if ids:
                        ids_list.append(ids)
        elif add_eos:
            ids_list = []
            for enc in encodings:
                ids = enc.ids
                ids.append(eos_id)
                ids_list.append(ids)
        else:
            ids_list = [ids for enc in encodings if (ids := enc.ids)]

        if not ids_list:
            return None

        ids_arr = pa.array(ids_list, type=pa.list_(pa.int32()))
        if include_attention_mask:
            offsets = ids_arr.offsets
            total_tokens = offsets[-1].as_py()
            mask_arr = pa.ListArray.from_arrays(offsets, pa.array(np.ones(total_tokens, dtype=np.int8)))
            return pa.table({"input_ids": ids_arr, "attention_mask": mask_arr}, schema=schema)
        return pa.table({"input_ids": ids_arr}, schema=schema)

    rayon_parallel = os.environ.get("TOKENIZERS_PARALLELISM", "").lower() in ("true", "1", "yes")
    if num_proc > 1 and len(chunks) > 1 and not rayon_parallel:
        with ThreadPoolExecutor(max_workers=min(num_proc, len(chunks))) as executor:
            tables = [table for table in executor.map(_encode_chunk, chunks) if table is not None]
    else:
        tables = [table for chunk in chunks if (table := _encode_chunk(chunk)) is not None]

    if tables:
        combined = pa.concat_tables(tables)
    else:
        combined = pa.Table.from_pydict({name: [] for name in feature_map}, schema=schema)
    return Dataset(InMemoryTable(combined), info=DatasetInfo(features=features))
