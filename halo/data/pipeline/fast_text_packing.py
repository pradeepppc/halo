"""Forked 16-way parallel text tokenization and fused BFD packing with direct Arrow shard output.

Designed for single-process offline ``prepare_dataset.py --mode text`` runs on Linux:
- Zero multiprocessing pickling of the tokenizer or input Arrow table (shared copy-on-write across ``fork``).
- Per-worker Python GIL eliminates thread contention during ``enc.ids``, EOS append, BFD packing, and buffer writes.
- Fused tokenize + exact TRL ``_pack_bfd`` per 1,000-row batch writes ``int32`` Arrow IPC shards directly into the
  staged output directory, avoiding all scratch Arrow files and single-threaded ``save_to_disk`` rewrites.
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import shutil
import sys
import tempfile
from collections import deque
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetInfo, Features, Sequence, SplitDict, SplitInfo, Value
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

logger = logging.getLogger(__name__)

_FAST_TEXT_CHUNK_ROWS = 512
_INT32_MAX = (1 << 31) - 1
_MAX_OUTPUT_SHARDS = 64

# Read-only state inherited copy-on-write by forked worker processes; cleared in parent's finally block.
_FORK_STATE: dict[str, Any] = {}


def can_fast_tokenize_text(tokenizer: Any) -> bool:
    """True when ``tokenizer`` can run ``backend_tokenizer.encode_batch_fast`` directly with exact parity to
    ``tokenizer(text, add_special_tokens=False, truncation=False)`` and ``int32`` token IDs."""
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


def _can_use_fork(num_proc: int) -> bool:
    """True on Linux when ``num_proc > 1`` and Rust ``tokenizers`` Rayon parallelism is off (0 threads pre-fork)."""
    if num_proc <= 1 or sys.platform != "linux" or not hasattr(os, "fork"):
        return False
    return os.environ.get("TOKENIZERS_PARALLELISM", "").lower() not in ("true", "1", "yes")


class _SegmentTree:
    """Iterative max-segment tree over remaining capacities ``[0, size)`` for O(log L) Best-Fit Decreasing lookup.

    Leaf ``cap`` stores ``cap`` while at least one open bin has remaining capacity ``cap``, else ``0``.
    Because every leaf ``cap < length`` has value ``<= cap < length``, descending left whenever the left child's
    max is ``>= length`` finds the smallest open capacity ``cap >= length`` in O(log size).
    """

    __slots__ = ("_n", "_tree")

    def __init__(self, size: int) -> None:
        n = 1
        while n < size:
            n <<= 1
        self._n = n
        self._tree = [0] * (2 * n)

    def update(self, idx: int, val: int) -> None:
        tree = self._tree
        pos = idx + self._n
        tree[pos] = val
        pos >>= 1
        while pos:
            left = tree[pos << 1]
            right = tree[(pos << 1) | 1]
            tree[pos] = left if left >= right else right
            pos >>= 1

    def search(self, min_cap: int) -> int:
        tree = self._tree
        if tree[1] < min_cap:
            return -1
        pos = 1
        n = self._n
        while pos < n:
            left = pos << 1
            if tree[left] >= min_cap:
                pos = left
            else:
                pos = left | 1
        return pos - n


def _pack_bfd_batch(
    ids_list: list[list[int]],
    seq_length: int,
    strategy: str,
    schema: pa.Schema,
) -> pa.RecordBatch | None:
    """Pack one batch of tokenized documents into a zero-copy ``int32`` Arrow ``RecordBatch`` matching
    ``trl.data_utils._pack_bfd`` bit-for-bit (stable descending sort by length preserving ascending original index
    on ties, tightest-fit remaining capacity via ``_SegmentTree`` + FIFO ``deque``, bins emitted in creation order)."""
    if strategy == "bfd":
        docs = [ids[:seq_length] if len(ids) > seq_length else ids for ids in ids_list if ids]
    elif strategy == "bfd_split":
        docs = []
        for ids in ids_list:
            n = len(ids)
            if n == 0:
                continue
            if n <= seq_length:
                docs.append(ids)
            else:
                for start in range(0, n, seq_length):
                    docs.append(ids[start : start + seq_length])
    else:
        raise ValueError(f"Unsupported fast BFD packing strategy: {strategy!r}")

    if not docs:
        return None

    doc_lens = [len(d) for d in docs]
    order = sorted(range(len(docs)), key=doc_lens.__getitem__, reverse=True)

    tree = _SegmentTree(seq_length + 1)
    space_to_bins: dict[int, deque[int]] = {}
    bins: list[list[int]] = []

    for doc_idx in order:
        length = doc_lens[doc_idx]
        cap = tree.search(length)
        if cap == -1:
            bin_idx = len(bins)
            bins.append([doc_idx])
            rem = seq_length - length
        else:
            q = space_to_bins[cap]
            bin_idx = q.popleft()
            if not q:
                tree.update(cap, 0)
            bins[bin_idx].append(doc_idx)
            rem = cap - length
        if rem > 0:
            rq = space_to_bins.get(rem)
            if rq is None:
                space_to_bins[rem] = deque([bin_idx])
                tree.update(rem, rem)
            else:
                if not rq:
                    tree.update(rem, rem)
                rq.append(bin_idx)

    num_bins = len(bins)
    total_tokens = sum(doc_lens)
    total_docs = len(docs)

    flat_ids = np.empty(total_tokens, dtype=np.int32)
    id_offsets = np.empty(num_bins + 1, dtype=np.int32)
    flat_lens = np.empty(total_docs, dtype=np.int32)
    len_offsets = np.empty(num_bins + 1, dtype=np.int32)

    id_offsets[0] = 0
    len_offsets[0] = 0
    tok_pos = 0
    doc_pos = 0
    for b_idx, doc_indices in enumerate(bins):
        for d_idx in doc_indices:
            d = docs[d_idx]
            dl = doc_lens[d_idx]
            flat_ids[tok_pos : tok_pos + dl] = d
            tok_pos += dl
            flat_lens[doc_pos] = dl
            doc_pos += 1
        id_offsets[b_idx + 1] = tok_pos
        len_offsets[b_idx + 1] = doc_pos

    ids_arr = pa.ListArray.from_arrays(pa.array(id_offsets, type=pa.int32()), pa.array(flat_ids, type=pa.int32()))
    lens_arr = pa.ListArray.from_arrays(pa.array(len_offsets, type=pa.int32()), pa.array(flat_lens, type=pa.int32()))
    return pa.RecordBatch.from_arrays([ids_arr, lens_arr], schema=schema)


def _extract_text_column(dataset: Dataset, text_field: str) -> pa.ChunkedArray:
    """Return ``dataset``'s ``text_field`` Arrow column with ``dataset._indices`` applied if present."""
    text_col = dataset.data.column(text_field)
    if dataset._indices is not None:
        text_col = text_col.take(dataset._indices.column(0))
    return text_col


def _filter_non_empty_texts(text_col: pa.ChunkedArray) -> pa.ChunkedArray:
    """Drop null and empty string rows using single-threaded C++ PyArrow compute (fork-safe)."""
    if len(text_col) == 0:
        return text_col
    col_type = text_col.type
    if pa.types.is_null(col_type):
        return pa.chunked_array([], type=pa.string())
    if pa.types.is_string(col_type) or pa.types.is_large_string(col_type):
        lengths = pc.utf8_length(text_col)
        non_empty = pc.greater(lengths, 0)
        if text_col.null_count == 0 and pc.all(non_empty).as_py():
            return text_col
        mask = pc.and_kleene(pc.is_valid(text_col), non_empty)
        return text_col.filter(mask)
    raw = text_col.to_pylist()
    return pa.chunked_array([pa.array([t for t in raw if isinstance(t, str) and t], type=pa.string())])


def _plan_batch_tasks(num_batches: int, num_workers: int) -> list[tuple[int, int]]:
    """Partition ``num_batches`` into contiguous ``(start_batch, end_batch)`` tasks for dynamic work-stealing.

    Caps shard count at ``_MAX_OUTPUT_SHARDS`` while placing 2-batch tasks first and 1-batch tasks at the tail so
    all 16 workers finish within ~1 batch of each other.
    """
    num_tasks = min(num_batches, max(num_workers * 4, num_workers), _MAX_OUTPUT_SHARDS)
    base, rem = divmod(num_batches, num_tasks)
    tasks: list[tuple[int, int]] = []
    pos = 0
    for i in range(num_tasks):
        count = base + (1 if i < rem else 0)
        tasks.append((pos, pos + count))
        pos += count
    return tasks


def _run_pack_task(task_idx: int) -> tuple[int, str | None, int, int]:
    """Execute one contiguous range of 1,000-row batches: tokenize, BFD-pack, and write an Arrow IPC stream shard."""
    state = _FORK_STATE
    start_batch, end_batch = state["tasks"][task_idx]
    text_col: pa.ChunkedArray = state["text_col"]
    backend = state["backend"]
    eos_id: int = state["eos_id"]
    max_length: int = state["max_length"]
    strategy: str = state["strategy"]
    schema: pa.Schema = state["schema"]
    target_dir: str = state["target_dir"]
    num_tasks: int = state["num_tasks"]

    filename = f"data-{task_idx:05d}-of-{num_tasks:05d}.arrow"
    shard_path = os.path.join(target_dir, filename)
    total_rows = 0
    writer = None
    sink = None
    try:
        for batch_idx in range(start_batch, end_batch):
            row_start = batch_idx * _PACK_BATCH_ROWS
            batch_texts = text_col.slice(row_start, _PACK_BATCH_ROWS).to_pylist()
            encodings = backend.encode_batch_fast(batch_texts, add_special_tokens=False)
            ids_list = []
            for enc in encodings:
                ids = enc.ids
                ids.append(eos_id)
                ids_list.append(ids)
            record_batch = _pack_bfd_batch(ids_list, max_length, strategy, schema)
            if record_batch is None or record_batch.num_rows == 0:
                continue
            if writer is None:
                sink = pa.OSFile(shard_path, "wb")
                writer = pa.ipc.new_stream(sink, schema)
            writer.write_batch(record_batch)
            total_rows += record_batch.num_rows
    finally:
        if writer is not None:
            writer.close()
        if sink is not None:
            sink.close()

    if total_rows == 0:
        if os.path.exists(shard_path):
            os.unlink(shard_path)
        return (task_idx, None, 0, 0)
    return (task_idx, filename, total_rows, os.path.getsize(shard_path))


def _pack_worker_main(next_task: Any, result_queue: Any) -> None:
    """Forked worker loop pulling task indices atomically until exhausted."""
    num_tasks = _FORK_STATE["num_tasks"]
    results: list[tuple[int, str | None, int, int]] = []
    try:
        while True:
            with next_task.get_lock():
                task_idx = next_task.value
                if task_idx >= num_tasks:
                    break
                next_task.value = task_idx + 1
            results.append(_run_pack_task(task_idx))
        result_queue.put((results, None))
    except BaseException as exc:
        result_queue.put((results, f"{type(exc).__name__}: {exc}"))


def _write_hf_split_metadata(
    split_dir: str,
    split_name: str,
    features: Features,
    shard_filenames: list[str],
    total_rows: int,
    total_bytes: int,
) -> None:
    """Write ``dataset_info.json`` and ``state.json`` so ``datasets.load_from_disk`` memory-maps all shards."""
    info = DatasetInfo(
        features=features,
        dataset_size=total_bytes,
        splits=SplitDict(
            {split_name: SplitInfo(name=split_name, num_bytes=total_bytes, num_examples=total_rows)}
        ),
    )
    info.write_to_directory(split_dir)

    fp_hash = hashlib.md5(f"{split_name}:{total_rows}:{','.join(shard_filenames)}".encode()).hexdigest()[:16]
    state = {
        "_data_files": [{"filename": name} for name in shard_filenames],
        "_fingerprint": fp_hash,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": split_name,
    }
    with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)


def fast_tokenize_and_pack_text_split(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    *,
    max_length: int,
    text_field: str = "text",
    strategy: str = "bfd",
    split_name: str = "train",
    num_proc: int = 1,
    split_output_dir: str | None = None,
) -> tuple[Dataset, int, int]:
    """Fused 16-way forked text tokenization + exact BFD packing.

    Requires ``append_eos=True`` and ``tokenizer.eos_token_id is not None`` (every non-empty text yields ``>= 1``
    token, so pre-filtering empty/null strings preserves exact 1,000-row batch boundaries).
    When ``split_output_dir`` is given, shards are written directly there in ``datasets.save_to_disk`` layout and
    returned memory-mapped via ``Dataset.load_from_disk``. Otherwise returns an in-memory ``Dataset``.
    Returns ``(packed_dataset, original_len, valid_len)``.
    """
    original_len = len(dataset)
    if original_len == 0:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

    text_col = _filter_non_empty_texts(_extract_text_column(dataset, text_field))
    valid_len = len(text_col)
    if valid_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
            f"or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={max_length}. Inspect one raw example against the config."
        )

    features = Features({"input_ids": Sequence(Value("int32")), "seq_lengths": Sequence(Value("int32"))})
    schema = features.arrow_schema

    num_batches = (valid_len + _PACK_BATCH_ROWS - 1) // _PACK_BATCH_ROWS
    use_fork = _can_use_fork(num_proc) and num_batches > 1
    num_workers = min(num_proc, num_batches) if use_fork else 1
    tasks = _plan_batch_tasks(num_batches, num_workers)
    num_tasks = len(tasks)

    ephemeral_dir = split_output_dir is None
    target_dir = tempfile.mkdtemp(prefix=f"halo-fast-pack-{split_name}-") if ephemeral_dir else split_output_dir
    os.makedirs(target_dir, exist_ok=True)

    _FORK_STATE.clear()
    _FORK_STATE.update(
        {
            "text_col": text_col,
            "backend": tokenizer.backend_tokenizer,
            "eos_id": tokenizer.eos_token_id,
            "max_length": max_length,
            "strategy": strategy,
            "schema": schema,
            "target_dir": target_dir,
            "tasks": tasks,
            "num_tasks": num_tasks,
        }
    )

    all_results: list[tuple[int, str | None, int, int]] = []
    try:
        if use_fork:
            mp_ctx = multiprocessing.get_context("fork")
            next_task = mp_ctx.Value("i", 0)
            result_queue = mp_ctx.SimpleQueue()
            workers = [
                mp_ctx.Process(target=_pack_worker_main, args=(next_task, result_queue))
                for _ in range(num_workers)
            ]
            for worker in workers:
                worker.start()

            errors: list[str] = []
            for _ in workers:
                worker_results, error = result_queue.get()
                all_results.extend(worker_results)
                if error is not None:
                    errors.append(error)
            for worker in workers:
                worker.join()
                if worker.exitcode not in (0, None):
                    errors.append(f"worker pid={worker.pid} exited with code {worker.exitcode}")
            if errors:
                raise RuntimeError(f"Fast text tokenize+pack failed on '{split_name}': {'; '.join(errors)}")
        else:
            for task_idx in range(num_tasks):
                all_results.append(_run_pack_task(task_idx))
    except BaseException:
        if ephemeral_dir:
            shutil.rmtree(target_dir, ignore_errors=True)
        raise
    finally:
        _FORK_STATE.clear()

    all_results.sort(key=lambda item: item[0])
    shard_filenames = [name for _, name, rows, _ in all_results if name is not None and rows > 0]
    total_rows = sum(rows for _, _, rows, _ in all_results)
    total_bytes = sum(nbytes for _, _, _, nbytes in all_results)

    if ephemeral_dir:
        try:
            tables = []
            for name in shard_filenames:
                with pa.ipc.open_stream(os.path.join(target_dir, name)) as reader:
                    tables.append(reader.read_all())
            combined = (
                pa.concat_tables(tables)
                if tables
                else pa.Table.from_pydict({"input_ids": [], "seq_lengths": []}, schema=schema)
            )
            return Dataset(InMemoryTable(combined), info=DatasetInfo(features=features)), original_len, valid_len
        finally:
            shutil.rmtree(target_dir, ignore_errors=True)

    _write_hf_split_metadata(target_dir, split_name, features, shard_filenames, total_rows, total_bytes)
    return Dataset.load_from_disk(target_dir), original_len, valid_len


def _run_tokenize_task(task_idx: int) -> tuple[int, str | None, int]:
    """Execute one contiguous range of text chunks for unpacked fast tokenization."""
    state = _FORK_STATE
    start_row, end_row = state["ranges"][task_idx]
    text_col: pa.ChunkedArray = state["text_col"]
    backend = state["backend"]
    eos_id: int | None = state["eos_id"]
    add_eos: bool = state["add_eos"]
    cap: int | None = state["cap"]
    include_attention_mask: bool = state["include_attention_mask"]
    schema: pa.Schema = state["schema"]
    target_dir: str = state["target_dir"]
    num_tasks: int = state["num_tasks"]

    filename = f"tok-{task_idx:05d}-of-{num_tasks:05d}.arrow"
    shard_path = os.path.join(target_dir, filename)
    total_rows = 0
    writer = None
    sink = None
    try:
        for pos in range(start_row, end_row, _FAST_TEXT_CHUNK_ROWS):
            chunk_col = text_col.slice(pos, min(_FAST_TEXT_CHUNK_ROWS, end_row - pos))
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
                continue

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
                continue

            ids_arr = pa.array(ids_list, type=pa.list_(pa.int32()))
            if include_attention_mask:
                offsets = ids_arr.offsets
                total_tokens = offsets[-1].as_py()
                mask_arr = pa.ListArray.from_arrays(offsets, pa.array(np.ones(total_tokens, dtype=np.int8)))
                batch = pa.RecordBatch.from_arrays([ids_arr, mask_arr], schema=schema)
            else:
                batch = pa.RecordBatch.from_arrays([ids_arr], schema=schema)

            if writer is None:
                sink = pa.OSFile(shard_path, "wb")
                writer = pa.ipc.new_stream(sink, schema)
            writer.write_batch(batch)
            total_rows += batch.num_rows
    finally:
        if writer is not None:
            writer.close()
        if sink is not None:
            sink.close()

    if total_rows == 0:
        if os.path.exists(shard_path):
            os.unlink(shard_path)
        return (task_idx, None, 0)
    return (task_idx, filename, total_rows)


def _tokenize_worker_main(next_task: Any, result_queue: Any) -> None:
    num_tasks = _FORK_STATE["num_tasks"]
    results: list[tuple[int, str | None, int]] = []
    try:
        while True:
            with next_task.get_lock():
                task_idx = next_task.value
                if task_idx >= num_tasks:
                    break
                next_task.value = task_idx + 1
            results.append(_run_tokenize_task(task_idx))
        result_queue.put((results, None))
    except BaseException as exc:
        result_queue.put((results, f"{type(exc).__name__}: {exc}"))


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
    """Forked 16-way parallel text tokenization returning a compact ``int32`` Arrow ``Dataset``."""
    feature_map: dict[str, Any] = {"input_ids": Sequence(Value("int32"))}
    if include_attention_mask:
        feature_map["attention_mask"] = Sequence(Value("int8"))
    features = Features(feature_map)
    schema = features.arrow_schema

    if len(dataset) == 0:
        empty = pa.Table.from_pydict({name: [] for name in feature_map}, schema=schema)
        return Dataset(InMemoryTable(empty), info=DatasetInfo(features=features))

    text_col = _extract_text_column(dataset, text_field)
    total_len = len(text_col)
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    num_chunks = (total_len + _FAST_TEXT_CHUNK_ROWS - 1) // _FAST_TEXT_CHUNK_ROWS
    use_fork = _can_use_fork(num_proc) and num_chunks > 1
    num_workers = min(num_proc, num_chunks) if use_fork else 1
    num_tasks = min(num_chunks, max(num_workers * 4, num_workers), _MAX_OUTPUT_SHARDS) if use_fork else 1

    base, rem = divmod(num_chunks, num_tasks)
    ranges: list[tuple[int, int]] = []
    chunk_pos = 0
    for i in range(num_tasks):
        count = base + (1 if i < rem else 0)
        start_row = chunk_pos * _FAST_TEXT_CHUNK_ROWS
        end_row = min((chunk_pos + count) * _FAST_TEXT_CHUNK_ROWS, total_len)
        ranges.append((start_row, end_row))
        chunk_pos += count

    temp_dir = tempfile.mkdtemp(prefix="halo-fast-tok-")
    _FORK_STATE.clear()
    _FORK_STATE.update(
        {
            "text_col": text_col,
            "backend": tokenizer.backend_tokenizer,
            "eos_id": eos_id,
            "add_eos": add_eos,
            "cap": cap,
            "include_attention_mask": include_attention_mask,
            "schema": schema,
            "target_dir": temp_dir,
            "ranges": ranges,
            "num_tasks": num_tasks,
        }
    )

    all_results: list[tuple[int, str | None, int]] = []
    try:
        if use_fork:
            mp_ctx = multiprocessing.get_context("fork")
            next_task = mp_ctx.Value("i", 0)
            result_queue = mp_ctx.SimpleQueue()
            workers = [
                mp_ctx.Process(target=_tokenize_worker_main, args=(next_task, result_queue))
                for _ in range(num_workers)
            ]
            for worker in workers:
                worker.start()

            errors: list[str] = []
            for _ in workers:
                worker_results, error = result_queue.get()
                all_results.extend(worker_results)
                if error is not None:
                    errors.append(error)
            for worker in workers:
                worker.join()
                if worker.exitcode not in (0, None):
                    errors.append(f"worker pid={worker.pid} exited with code {worker.exitcode}")
            if errors:
                raise RuntimeError(f"Fast text tokenization failed: {'; '.join(errors)}")
        else:
            for task_idx in range(num_tasks):
                all_results.append(_run_tokenize_task(task_idx))

        all_results.sort(key=lambda item: item[0])
        tables = []
        for _, name, rows in all_results:
            if name is not None and rows > 0:
                with pa.ipc.open_stream(os.path.join(temp_dir, name)) as reader:
                    tables.append(reader.read_all())
        combined = (
            pa.concat_tables(tables)
            if tables
            else pa.Table.from_pydict({name: [] for name in feature_map}, schema=schema)
        )
        return Dataset(InMemoryTable(combined), info=DatasetInfo(features=features))
    finally:
        _FORK_STATE.clear()
        shutil.rmtree(temp_dir, ignore_errors=True)
