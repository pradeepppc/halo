# Optimization of Halo Text Data Processing for `gpt-oss-20b`

- Track: `opt-gpt-oss`, partner track `modal`
- Category: `data-processing`
- Model: `openai/gpt-oss-20b`, reference row `gpt-oss-20b-data-processing-cpu16`
- Base commit: `f46dfdbb0bd1217101ed308fd449485d0602d01e`
- Public fork branch: `opt-gpt-oss-dp` on `pradeepppc/halo`

## What changed and why

In Halo 1.3.1, `prepare_dataset.py --mode text --pack_sequences` with `packing_strategy: bfd` runs five disk-backed passes over the 100,000-row FineWeb-Edu sample. First, `ParquetBuilder` writes an Arrow cache to disk. Second, `coordinated_map` forks 16 workers to call Python `PreTrainedTokenizerFast.__call__` row by row and write `int64` `input_ids` and `attention_mask` shards to scratch. Third, `coordinated_filter` reads and rewrites those shards to drop empty rows. Fourth, `coordinated_pack` spawns 16 workers to run TRL `_pack_bfd` and write `int64` packed shards to scratch. Fifth, single-threaded `DatasetDict.save_to_disk` rewrites the packed dataset to the staged output directory before removing the scratch files.

This change fuses the single-process text data-processing bake into one parallel pass with bit-for-bit identical packed outputs:

1. **Forked fused tokenization and exact BFD packing** in `halo/data/pipeline/fast_text_packing.py`, `halo/data/preprocessed/preparation.py`, and `halo/data/preprocessed/tokenization.py`. Empty and null strings are filtered in PyArrow while respecting `dataset._indices`. Rows are partitioned into exact 1,000-row BFD batches and processed by a `fork` worker pool spawned after tokenizer load, giving each worker its own GIL with no tokenizer or table pickling. Each worker calls `backend_tokenizer.encode_batch_fast`, appends EOS, and runs exact Best-Fit Decreasing packing using a segment tree and FIFO deque into contiguous `np.int32` buffers.
2. **Parallel direct `int32` Arrow shard writes** in `halo/data/pipeline/fast_text_packing.py` and `halo/data/preprocessed/preparation.py`. When `num_shards == 1`, each worker writes its packed `int32` `RecordBatch`es directly to `<staged>/<split>/data-XXXXX-of-YYYYY.arrow` via `pa.ipc.new_stream`. That removes scratch disk writes, single-threaded `save_to_disk` rewrites, and scratch cleanup while keeping `datasets.load_from_disk` compatibility.
3. **Bounded local Parquet load and fast cache signature** in `halo/data/sources/loading.py` and `halo/data/pipeline/map_cache_key.py`. Local `.parquet` files at most 1 GiB and 25% of available RAM load directly via `pyarrow.parquet.read_table`, and tokenizer cache hashing is skipped when `datasets` caching is disabled.

## Headline result

Measured on Modal CPU16 using `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` with 16 CPUs and 64 GiB RAM, running unmodified `scripts/benchmarks/reference/compare.py run` and `report` with 3 interleaved repeats per side and one discarded warm-up launch per side:

| Metric (`gpt-oss-20b-data-processing-cpu16`) | Base `f46dfdbb` | Head `c5421bfc` | Gain |
|---|---:|---:|---:|
| Throughput (`rows/s`) | `3,629.8` | `7,610.9` | **`2.097x` (`+109.7%`)** |
| Median launch-to-exit (`s`) | `50.0` | `35.6` | `-14.4s` |
| CPU-s per pinned CPU-s | `0.66` | `0.66` | Within 16-CPU budget |

All four reference checks passed on every repeat: `inputs ok`, `batch_digests ok`, `cold_launches ok`, and `whole_launch ok`. Across 11 CPU data suites including `tests/cpu/data/test_fast_data_processing.py`, `pytest -m cpu` reported `163 passed, 24 skipped, 0 failed`. Logs live under `competition/results/opt_gpt_oss_dp/`.

## Reproduce command

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

To compare against `base_commit`:

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base f46dfdbb0bd1217101ed308fd449485d0602d01e --repeats 3
```

## Platforms used

Modal CPU16 containers running `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` with 16 CPUs, 64 GiB RAM, and persistent Volume `halo-runs` executed the 187-test CPU pytest suite and official `compare.py` benchmarks across three independent hosts in about 25 CPU16 minutes total.

## Reused work and limitations

- Builds on [whitecircle/halo](https://github.com/whitecircle/halo), `openai/gpt-oss-20b`, and `HuggingFaceFW/fineweb-edu`.
- The fused fast path activates only for single-process `mode == "text"` bakes with `PreTrainedTokenizerFast`, `append_eos=True`, `packing_strategy` in `("bfd", "bfd_split")`, and local `.parquet` inputs at most 1 GiB and 25% of available RAM. It excludes `GigatokenTokenizerProxy`, `split_special_tokens`, padding, truncation, and vocab or EOS values outside `int32`. All other configurations fall back cleanly to `coordinated_map`, `coordinated_pack`, and `ParquetBuilder`.

## Acknowledgment

- GitHub handle: `pradeepppc`
- Date: 2026-12-12
- Confirmed acceptance to the Halo Competition, Competition Terms, branch README, Dec 13 11:59 PM PT cutoff, `halo-competition` GitHub App installation, and public submission requirements.
