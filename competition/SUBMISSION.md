# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @pradeepppc
- Branch of the public fork that holds the final code: opt-gemma-tok

## What changed and why

Halo's offline text tokenization path (`halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/text_rows.py`) tokenized 100,000 FineWeb-Edu rows one row at a time in Python across 16 forked workers, then ran a second 16-worker disk-to-disk filter pass (`_drop_rejected_rows`) to remove empty rows. Forking 16 workers unpickled Gemma 4's 32 MB `tokenizer.json` 16 times, wrote 16 scratch Arrow shards, and materialized `int64` `input_ids` plus `attention_mask` even when packing later drops `attention_mask`. Local parquet loading (`halo/data/sources/loading.py`) also ran HuggingFace's single-threaded `ParquetBuilder` disk rewrite, and `_tokenizer_content_sig` (`halo/data/pipeline/map_cache_key.py`) re-serialized `tokenizer.json` even when caching was disabled.

We add a guarded fast path for single-process `mode == "text"` with `PreTrainedTokenizerFast`: chunked `backend_tokenizer.encode_batch_fast(..., add_special_tokens=False)` in an in-process `ThreadPoolExecutor` sharing one Rust tokenizer, inline empty-row rejection with pinned `int32` Arrow `input_ids` (and compact `int8` `attention_mask` omitted when `pack_sequences=True`), direct multithreaded `pyarrow.parquet.read_table` for bounded local parquet files, and a fast cache-key path when datasets caching is off. Non-fast, proxy, distributed, padded, or truncated cases fall back to the existing `coordinated_map` path.

## Result

On reference row `gemma4-26b-a4b-tokenization-cpu16` (`base_commit` `f46dfdbb0bd1217101ed308fd449485d0602d01e`), throughput rises from 2,109,422.9 to 4,667,564.9 text-tokens/s, a 2.213x (+121.3%) gain across 3 interleaved repeats on 16 pinned CPUs in Halo 1.3.1 on Modal. Median launch-to-exit time drops from 88.6 s to 61.5 s, saving 27.1 s per launch, and all four kit checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) pass on every repeat. Across 11 CPU data test suites (`pytest -m cpu`), 166 tests pass with 0 failures, including 13 new tests in `tests/cpu/data/test_fast_text_tokenization.py`.

| Measured point | Baseline | Value | Speedup |
|---|---:|---:|---:|
| whole sample (16 pinned CPUs, 3 repeats) | 2,109,422.9 text-tokens/s | 4,667,564.9 text-tokens/s | 2.213x |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Run the full comparison against `base_commit` with `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --base f46dfdbb0bd1217101ed308fd449485d0602d01e --repeats 3`. One measure launch takes about 2 minutes from an empty scratch root.

## What it builds on

- https://github.com/whitecircle/halo
- https://huggingface.co/google/gemma-4-26B-A4B-it
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu

## Limits

The fast path applies to single-process `mode == "text"` with `PreTrainedTokenizerFast` (excluding `GigatokenTokenizerProxy`, `split_special_tokens`, padding, truncation, and token IDs outside `int32`) and local parquet files up to 1 GiB and 25% of available RAM. Chat or rendered-template modes and multi-rank distributed preprocessing use the existing `coordinated_map` path unchanged.

## Acknowledgment

- Rules read and accepted by: @pradeepppc, 2026-12-02
