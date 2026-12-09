"""LIBERO-Spatial HDF5 dataset loader, train-only normalizer, and Gemma 4 VLM collator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from projects.gemma4_vla.action_codec import CHUNK_HORIZON, ActionCodec


def _task_instruction_from_hdf5(h5_path: Path, h5_file: h5py.File) -> str:
    """Extract clean natural-language task instruction from LIBERO HDF5 metadata or filename."""
    data_grp = h5_file.get("data")
    if data_grp is not None and "problem_info" in data_grp.attrs:
        try:
            info = json.loads(data_grp.attrs["problem_info"])
            lang = info.get("language_instruction")
            if isinstance(lang, str) and lang.strip():
                return lang.strip()
        except Exception:
            pass
    stem = h5_path.stem.replace("_demo", "")
    return stem.replace("_", " ").strip()


def _extract_proprio_array(obs_grp: h5py.Group) -> np.ndarray:
    """Read full demo 8-D proprioception (T, 8) in one contiguous HDF5 read."""
    if "ee_states" in obs_grp:
        ee = np.asarray(obs_grp["ee_states"][:], dtype=np.float32)[:, :6]
    else:
        ee_pos = np.asarray(obs_grp["ee_pos"][:], dtype=np.float32)[:, :3]
        ee_ori = np.asarray(obs_grp["ee_ori"][:], dtype=np.float32)[:, :3]
        ee = np.concatenate([ee_pos, ee_ori], axis=1)
    grip = np.asarray(obs_grp["gripper_states"][:], dtype=np.float32)[:, :2]
    return np.concatenate([ee, grip], axis=1).astype(np.float32)


def _extract_proprio(obs_grp: h5py.Group, idx: int) -> np.ndarray:
    """Return single-frame 8-D proprioception: ee_pos(3) + ee_ori(3) + gripper_states(2)."""
    if "ee_states" in obs_grp:
        ee = np.asarray(obs_grp["ee_states"][idx], dtype=np.float32)[:6]
    else:
        ee_pos = np.asarray(obs_grp["ee_pos"][idx], dtype=np.float32)[:3]
        ee_ori = np.asarray(obs_grp["ee_ori"][idx], dtype=np.float32)[:3]
        ee = np.concatenate([ee_pos, ee_ori], axis=0)
    grip = np.asarray(obs_grp["gripper_states"][idx], dtype=np.float32)[:2]
    return np.concatenate([ee, grip], axis=0).astype(np.float32)


def _is_noop_action(action: np.ndarray, prev_action: np.ndarray | None) -> bool:
    """Standard LIBERO no-op frame filter: tiny 6-DoF delta with unchanged gripper."""
    trans_rot_norm = float(np.linalg.norm(action[:6]))
    if trans_rot_norm > 1e-4:
        return False
    if prev_action is None:
        return True
    return abs(float(action[6] - prev_action[6])) < 1e-3


def flip_libero_image(img: np.ndarray) -> np.ndarray:
    """Flip MuJoCo upside-down RGB frame upright (180-deg flip matches LIBERO front/wrist orientation)."""
    return np.ascontiguousarray(img[::-1, ::-1])


@dataclass(frozen=True)
class FrameRef:
    h5_path: str
    demo_key: str
    frame_idx: int
    instruction: str


def index_libero_spatial(
    libero_dir: Path | list[Path],
    train_demos_per_task: int = 45,
    horizon: int = CHUNK_HORIZON,
) -> tuple[list[FrameRef], list[FrameRef], ActionCodec]:
    """Index one or more LIBERO suite directories into strictly demo-disjoint train/val splits
    and fit `ActionCodec` strictly on training frames."""
    dirs = [libero_dir] if isinstance(libero_dir, Path) else list(libero_dir)
    h5_files: list[Path] = []
    for d in dirs:
        found = sorted(d.glob("*_demo.hdf5"))
        if not found:
            raise FileNotFoundError(f"No *_demo.hdf5 files found in {d}")
        h5_files.extend(found)

    train_refs: list[FrameRef] = []
    val_refs: list[FrameRef] = []
    train_actions: list[np.ndarray] = []
    train_proprios: list[np.ndarray] = []

    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as f:
            instruction = _task_instruction_from_hdf5(h5_path, f)
            data_grp = f["data"]
            demo_keys = sorted(
                (k for k in data_grp.keys() if k.startswith("demo_")),
                key=lambda s: int(s.split("_")[1]),
            )
            for d_idx, dk in enumerate(demo_keys):
                demo = data_grp[dk]
                actions = np.asarray(demo["actions"][:], dtype=np.float32)
                is_train = d_idx < train_demos_per_task
                proprios = _extract_proprio_array(demo["obs"]) if is_train else None
                prev_act: np.ndarray | None = None

                for t in range(len(actions)):
                    act = actions[t]
                    if _is_noop_action(act, prev_act):
                        prev_act = act
                        continue
                    prev_act = act
                    ref = FrameRef(str(h5_path), dk, t, instruction)
                    if is_train:
                        train_refs.append(ref)
                        train_actions.append(act)
                        train_proprios.append(proprios[t])
                    else:
                        val_refs.append(ref)

    codec = ActionCodec.fit(
        actions=np.stack(train_actions, axis=0),
        proprios=np.stack(train_proprios, axis=0),
    )
    return train_refs, val_refs, codec


def _augment_np(
    arr: np.ndarray,
    image_size: int,
    augment: bool,
    random_crop: bool = False,
) -> Image.Image:
    """Fast single-resize crop + vectorized brightness/contrast jitter (avoids PIL double-resize & ImageEnhance)."""
    if augment and random_crop:
        h, w = arr.shape[:2]
        pad = max(4, min(h, w) // 28)
        top = random.randint(0, pad)
        left = random.randint(0, pad)
        bottom = h - random.randint(0, pad)
        right = w - random.randint(0, pad)
        if right > left + 16 and bottom > top + 16:
            arr = arr[top:bottom, left:right]

    if augment:
        b = random.uniform(0.90, 1.10)
        c = random.uniform(0.90, 1.10)
        f = arr.astype(np.float32)
        mean = f.mean()
        # Matches PIL ImageEnhance brightness + contrast without grayscale allocations
        arr = np.clip(((f - mean) * c + mean) * b, 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(arr)
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BILINEAR)
    return img


class LiberoSpatialDataset(Dataset):
    """Map-style dataset yielding (front_img, wrist_img, instruction, proprio, encoded H=8 chunk)."""

    def __init__(
        self,
        refs: list[FrameRef],
        codec: ActionCodec,
        horizon: int = CHUNK_HORIZON,
        image_size: int = 224,
        augment: bool = False,
        random_crop: bool = False,
    ) -> None:
        self.refs = refs
        self.codec = codec
        self.horizon = horizon
        self.image_size = image_size
        self.augment = augment
        self.random_crop = random_crop
        self._handles: dict[str, h5py.File] = {}
        self._demo_cache: dict[tuple[str, str], tuple[Any, Any, np.ndarray, np.ndarray]] = {}

    def _get_demo(self, path: str, demo_key: str) -> tuple[Any, Any, np.ndarray, np.ndarray]:
        key = (path, demo_key)
        cached = self._demo_cache.get(key)
        if cached is not None:
            return cached
        f = self._handles.get(path)
        if f is None:
            f = h5py.File(path, "r", rdcc_nbytes=64 * 1024 * 1024, rdcc_nslots=10007)
            self._handles[path] = f
        demo = f["data"][demo_key]
        obs = demo["obs"]
        # Read full episode actions & proprios ONCE per demo (~10 KB) instead of per frame
        actions = np.asarray(demo["actions"][:], dtype=np.float32)
        proprios = _extract_proprio_array(obs)
        entry = (obs["agentview_rgb"], obs["eye_in_hand_rgb"], actions, proprios)
        self._demo_cache[key] = entry
        return entry

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ref = self.refs[idx]
        front_ds, wrist_ds, actions, proprios = self._get_demo(ref.h5_path, ref.demo_key)

        front_np = flip_libero_image(np.asarray(front_ds[ref.frame_idx], dtype=np.uint8))
        wrist_np = flip_libero_image(np.asarray(wrist_ds[ref.frame_idx], dtype=np.uint8))
        front_img = _augment_np(front_np, self.image_size, self.augment, self.random_crop)
        wrist_img = _augment_np(wrist_np, self.image_size, self.augment, self.random_crop)

        proprio = self.codec.normalize_proprio(proprios[ref.frame_idx])

        # Slice H=8 step chunk, clamping at episode end with zero-delta hold + last gripper
        end_t = len(actions)
        t0 = ref.frame_idx
        t1 = min(t0 + self.horizon, end_t)
        valid = t1 - t0
        if valid == self.horizon:
            chunk = actions[t0:t1]
        else:
            chunk = np.zeros((self.horizon, 7), dtype=np.float32)
            chunk[:valid] = actions[t0:t1]
            chunk[valid:, 6] = actions[end_t - 1, 6]

        cont_norm, cont_bins, gripper_cls = self.codec.encode_chunk(chunk)
        return {
            "front_img": front_img,
            "wrist_img": wrist_img,
            "instruction": ref.instruction,
            "proprio": proprio,
            "cont_norm": cont_norm,
            "cont_bins": cont_bins,
            "gripper_cls": gripper_cls,
        }


class ParallelActionCollator:
    """Builds Gemma 4 multimodal processor inputs + proprio + action chunk targets."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self._prompt_cache: dict[str, str] = {}

    def _build_prompt(self, instruction: str) -> str:
        cached = self._prompt_cache.get(instruction)
        if cached is not None:
            return cached
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": f"Task: {instruction}\nPredict the next 8-step robot action chunk."},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self._prompt_cache[instruction] = prompt
        return prompt

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [self._build_prompt(ex["instruction"]) for ex in batch]
        images = [[ex["front_img"], ex["wrist_img"]] for ex in batch]

        proc_out = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        result: dict[str, torch.Tensor] = {
            "input_ids": proc_out["input_ids"],
            "attention_mask": proc_out["attention_mask"],
            "proprio": torch.tensor(np.stack([ex["proprio"] for ex in batch], axis=0), dtype=torch.float32),
            "cont_norm": torch.tensor(np.stack([ex["cont_norm"] for ex in batch], axis=0), dtype=torch.float32),
            "cont_bins": torch.tensor(np.stack([ex["cont_bins"] for ex in batch], axis=0), dtype=torch.long),
            "gripper_cls": torch.tensor(np.stack([ex["gripper_cls"] for ex in batch], axis=0), dtype=torch.long),
        }
        for key in ("pixel_values", "image_position_ids", "image_grid_thw"):
            if key in proc_out and proc_out[key] is not None:
                result[key] = proc_out[key]
        return result
