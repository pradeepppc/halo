"""Bit-exact parity and edge-case tests for fast batched Rust text tokenization."""

from __future__ import annotations

import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import (
    build_text_row_processor,
    can_fast_tokenize_text,
    fast_tokenize_text_dataset,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

pytestmark = pytest.mark.cpu


def _make_fast_tokenizer(*, with_eos: bool = True) -> PreTrainedTokenizerFast:
    vocab = {
        "<unk>": 0,
        "<eos>": 1,
        "hello": 2,
        "world": 3,
        "fast": 4,
        "text": 5,
        "tokenization": 6,
        "halo": 7,
        "benchmark": 8,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>" if with_eos else None,
    )


def _reference_tokenize(
    texts: list[str | None],
    tokenizer: PreTrainedTokenizerFast,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
) -> list[list[int]]:
    row_fn = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=max_length,
        text_field="text",
        append_eos=append_eos,
        truncate=truncate,
    )
    expected: list[list[int]] = []
    for text in texts:
        out = row_fn({"text": text})
        if out["input_ids"] and any(out["attention_mask"]):
            expected.append(out["input_ids"])
    return expected


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("num_proc", [1, 4])
def test_fast_text_tokenization_bit_exact_parity(append_eos: bool, pack_sequences: bool, num_proc: int) -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    assert can_fast_tokenize_text(tokenizer)

    # Mix valid rows, over-length rows, empty strings, and None across multiple chunks (>512 rows).
    base_texts: list[str | None] = [
        "hello world",
        "",
        None,
        "fast text tokenization halo benchmark hello world",
        "halo",
        "   ",
        "world fast halo benchmark",
    ]
    texts = base_texts * 180
    dataset = Dataset.from_dict({"id": list(range(len(texts))), "text": texts})

    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=4,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )
    tokenized = tokenize_dataset(dataset, tokenizer, config, "train")
    expected_ids = _reference_tokenize(
        texts,
        tokenizer,
        max_length=4,
        append_eos=append_eos,
        truncate=not pack_sequences,
    )

    assert tokenized["input_ids"] == expected_ids
    if pack_sequences:
        assert tokenized.column_names == ["input_ids"]
    else:
        assert tokenized.column_names == ["input_ids", "attention_mask"]
        assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected_ids]


def test_fast_text_tokenization_survives_all_rejected_first_chunks() -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    texts = [""] * 1_100 + ["hello world"] * 25
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=16,
        pack_sequences=False,
        num_proc=2,
    )

    tokenized = tokenize_dataset(dataset, tokenizer, config, "train")
    assert len(tokenized) == 25
    assert all(row == [2, 3, 1] for row in tokenized["input_ids"])
    assert all(mask == [1, 1, 1] for mask in tokenized["attention_mask"])


def test_fast_text_tokenization_all_rejected_raises_loud() -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=16,
        pack_sequences=True,
        num_proc=2,
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, tokenizer, config, "train")


def test_can_fast_tokenize_text_rejects_mutable_backend_state() -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    assert can_fast_tokenize_text(tokenizer)

    tokenizer.backend_tokenizer.enable_truncation(max_length=4)
    assert not can_fast_tokenize_text(tokenizer)

    tokenizer.backend_tokenizer.no_truncation()
    tokenizer.split_special_tokens = True
    assert not can_fast_tokenize_text(tokenizer)


def test_fast_tokenize_text_dataset_empty_input() -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    empty = Dataset.from_dict({"text": []})
    out = fast_tokenize_text_dataset(empty, tokenizer, max_length=16, include_attention_mask=False, num_proc=2)
    assert len(out) == 0
    assert out.column_names == ["input_ids"]


def test_fast_tokenize_text_dataset_respects_indices_mapping() -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    words = ["hello", "world", "fast", "text", "tokenization", "halo", "benchmark"]
    dataset = Dataset.from_dict({"text": [f"{words[i % len(words)]} {words[(i + 1) % len(words)]}" for i in range(20)]})

    selected = dataset.select([15, 3, 0, 19, 7])
    assert selected._indices is not None
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=16,
        pack_sequences=True,
        num_proc=2,
    )
    tok_selected = tokenize_dataset(selected, tokenizer, config, "train")
    assert tok_selected["input_ids"] == _reference_tokenize(
        selected["text"], tokenizer, max_length=16, append_eos=True, truncate=False
    )

    split = dataset.train_test_split(test_size=0.25, seed=42)
    tok_train = tokenize_dataset(split["train"], tokenizer, config, "train")
    tok_test = tokenize_dataset(split["test"], tokenizer, config, "test")
    assert len(tok_train) + len(tok_test) == len(dataset)
    assert tok_train["input_ids"] == _reference_tokenize(
        split["train"]["text"], tokenizer, max_length=16, append_eos=True, truncate=False
    )
    assert tok_test["input_ids"] == _reference_tokenize(
        split["test"]["text"], tokenizer, max_length=16, append_eos=True, truncate=False
    )
