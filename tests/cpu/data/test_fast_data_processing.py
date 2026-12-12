"""Bit-exact parity tests for forked fused text tokenization + BFD packing and direct Arrow shard output."""

from __future__ import annotations

import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.pipeline.fast_text_packing import (
    _pack_bfd_batch,
    can_fast_tokenize_text,
    fast_tokenize_and_pack_text_split,
)
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source

pytestmark = pytest.mark.cpu


def _make_fast_tokenizer(*, with_eos: bool = True) -> PreTrainedTokenizerFast:
    vocab = {
        "<unk>": 0,
        "<eos>": 1,
        "a": 2,
        "b": 3,
        "c": 4,
        "d": 5,
        "e": 6,
        "f": 7,
        "g": 8,
        "h": 9,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>" if with_eos else None,
    )


def _reference_pack_texts(
    texts: list[str | None],
    tokenizer: PreTrainedTokenizerFast,
    *,
    seq_length: int,
    strategy: str,
) -> tuple[list[list[int]], list[list[int]]]:
    row_fn = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=seq_length,
        text_field="text",
        append_eos=True,
        truncate=False,
    )
    valid_ids: list[list[int]] = []
    for text in texts:
        out = row_fn({"text": text})
        if out["input_ids"] and any(out["attention_mask"]):
            valid_ids.append(out["input_ids"])

    overflow = "truncate" if strategy == "bfd" else "split"
    packed_ids: list[list[int]] = []
    packed_lens: list[list[int]] = []
    for start in range(0, len(valid_ids), 1000):
        batch = pa.table({"input_ids": valid_ids[start : start + 1000]})
        res = _pack_bfd(batch, seq_length=seq_length, on_seq_length_overflow=overflow)
        packed_ids.extend(res.column("input_ids").to_pylist())
        packed_lens.extend(res.column("seq_lengths").to_pylist())
    return packed_ids, packed_lens


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
def test_pack_bfd_batch_matches_trl_on_ties_and_overflow(strategy: str) -> None:
    rng = np.random.default_rng(7)
    seq_length = 16
    # Include deliberate length ties, exact seq_length rows, overflow rows, and short rows.
    lengths = [16, 16, 8, 8, 8, 8, 25, 19, 4, 4, 4, 4, 3, 5, 5, 5, 1, 1, 1] + rng.integers(1, 24, size=120).tolist()
    ids_list = [rng.integers(2, 100, size=n).tolist() for n in lengths]

    schema = pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])
    fast_batch = _pack_bfd_batch(ids_list, seq_length, strategy, schema)
    assert fast_batch is not None

    overflow = "truncate" if strategy == "bfd" else "split"
    trl_table = _pack_bfd(pa.table({"input_ids": ids_list}), seq_length=seq_length, on_seq_length_overflow=overflow)

    assert fast_batch.column("input_ids").to_pylist() == trl_table.column("input_ids").to_pylist()
    assert fast_batch.column("seq_lengths").to_pylist() == trl_table.column("seq_lengths").to_pylist()


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("num_proc", [1, 4])
def test_fused_tokenize_and_pack_matches_trl_across_batches_and_empty_rows(
    tmp_path, strategy: str, num_proc: int
) -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    assert can_fast_tokenize_text(tokenizer)

    rng = np.random.default_rng(123)
    vocab_words = ["a", "b", "c", "d", "e", "f", "g", "h"]
    # >2,500 rows with interspersed empty/None rows so 1,000-row batch boundaries shift after filtering.
    texts: list[str | None] = []
    for i in range(2_650):
        if i % 37 == 0:
            texts.append("")
        elif i % 53 == 0:
            texts.append(None)
        else:
            n_words = int(rng.integers(1, 22))
            texts.append(" ".join(vocab_words[int(w)] for w in rng.integers(0, len(vocab_words), size=n_words)))

    dataset = Dataset.from_dict({"id": list(range(len(texts))), "text": texts})
    seq_length = 12
    out_dir = str(tmp_path / f"baked_{strategy}_{num_proc}")
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=seq_length,
        append_eos=True,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=num_proc,
    )

    result = preprocess_dataset(dataset, tokenizer, config, output_dir=out_dir)
    expected_ids, expected_lens = _reference_pack_texts(texts, tokenizer, seq_length=seq_length, strategy=strategy)

    # Verify direct-written artifact loads cleanly via datasets.load_from_disk and matches bit-for-bit.
    reloaded = load_from_disk(out_dir)["train"]
    metadata = load_preprocessed_metadata(out_dir)
    assert metadata.packed is True
    assert metadata.total_train_examples == len(reloaded) == len(expected_ids)
    assert result["train"]["input_ids"] == expected_ids
    assert result["train"]["seq_lengths"] == expected_lens
    assert reloaded["input_ids"] == expected_ids
    assert reloaded["seq_lengths"] == expected_lens
    assert os.path.isfile(os.path.join(out_dir, "dataset_dict.json"))
    assert json.loads((tmp_path / f"baked_{strategy}_{num_proc}" / "dataset_dict.json").read_text()) == {
        "splits": ["train"]
    }


def test_fused_tokenize_and_pack_respects_dataset_indices(tmp_path) -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    words = ["a", "b", "c", "d", "e", "f", "g", "h"]
    dataset = Dataset.from_dict(
        {"text": [" ".join(words[: (i % 8) + 1]) for i in range(40)]}
    )

    selected = dataset.select([35, 2, 19, 0, 39, 11, 7, 23])
    assert selected._indices is not None
    packed, orig_len, valid_len = fast_tokenize_and_pack_text_split(
        selected,
        tokenizer,
        max_length=10,
        strategy="bfd",
        num_proc=2,
    )
    assert orig_len == len(selected)
    assert valid_len == len(selected)
    expected_ids, expected_lens = _reference_pack_texts(
        selected["text"], tokenizer, seq_length=10, strategy="bfd"
    )
    assert packed["input_ids"] == expected_ids
    assert packed["seq_lengths"] == expected_lens

    split = dataset.train_test_split(test_size=0.25, seed=42)
    out_dir = str(tmp_path / "split_baked")
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=10,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    preprocess_dataset(split, tokenizer, config, output_dir=out_dir)
    loaded = load_from_disk(out_dir)
    assert sorted(loaded.keys()) == ["test", "train"]
    for split_name in ("train", "test"):
        exp_ids, exp_lens = _reference_pack_texts(
            split[split_name]["text"], tokenizer, seq_length=10, strategy="bfd"
        )
        assert loaded[split_name]["input_ids"] == exp_ids
        assert loaded[split_name]["seq_lengths"] == exp_lens


def test_fused_tokenize_and_pack_all_rejected_raises_loud() -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=16,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        preprocess_dataset(dataset, tokenizer, config)


def test_unpacked_fast_tokenize_matches_reference_and_respects_indices() -> None:
    tokenizer = _make_fast_tokenizer(with_eos=True)
    dataset = Dataset.from_dict({"text": ["a b c", "", "d e f g h", None, "a"] * 250})
    selected = dataset.select(list(range(0, len(dataset), 3)))
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=4,
        append_eos=True,
        pack_sequences=False,
        num_proc=4,
    )
    tokenized = tokenize_dataset(selected, tokenizer, config, "train")
    row_fn = build_text_row_processor(tokenizer, max_length=4, append_eos=True, truncate=True)
    expected = [out["input_ids"] for text in selected["text"] if (out := row_fn({"text": text}))["attention_mask"][0]]
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]


def test_local_parquet_direct_column_projection_and_image_guard(tmp_path) -> None:
    plain_path = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "text": ["a", "b", "c"]}), plain_path)
    loaded = load_dataset_from_source(str(plain_path), columns=("text",))
    assert loaded["train"]["text"] == ["a", "b", "c"]
    assert loaded["train"].column_names == ["text"]

    # Must not hide an unconsumed image column so _reject_unconsumed_image_columns still fires.
    img_path = tmp_path / "with_images.parquet"
    pq.write_table(pa.table({"text": ["a", "b"], "images": [None, None]}), img_path)
    loaded_img = load_dataset_from_source(str(img_path), columns=("text",))
    assert "images" in loaded_img["train"].column_names
