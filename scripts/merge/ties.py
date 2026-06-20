import os
import gc
import json
import math
import shutil
from collections import defaultdict

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# =========================================================
# User config
# =========================================================

BASE_MODEL_DIR = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B"
EXPERT_MODEL_DIRS = [
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Math-1.5B",
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B-Instruct",
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Coder-1.5B",
]
OUTPUT_DIR = r"D:\毕业设计\AIM\models\TIES_0.1\Qwen2.5-1.5B-TIES-MathInstructCoder"

# TIES hyperparameters
DENSITY = 0.20          # keep top 20% magnitude updates in each task vector
EXPERT_WEIGHTS = [1.0, 1.0, 1.0]   # weights for coder, math, instruct
MERGE_SCALE = 0.1       # scale on merged delta
CALC_DTYPE = torch.float32

# Copy tokenizer/config files from base model
COPY_NON_WEIGHT_FILES = True


# =========================================================
# Utilities
# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def is_float_tensor(t: torch.Tensor) -> bool:
    return torch.is_floating_point(t)


def detect_checkpoint_format(model_dir: str):
    """
    Detect whether the model directory uses sharded safetensors,
    single safetensors, sharded bin, or single bin.
    """
    st_index = os.path.join(model_dir, "model.safetensors.index.json")
    st_file = os.path.join(model_dir, "model.safetensors")
    pt_index = os.path.join(model_dir, "pytorch_model.bin.index.json")
    pt_file = os.path.join(model_dir, "pytorch_model.bin")

    if os.path.exists(st_index):
        return "safetensors_sharded", st_index
    if os.path.exists(st_file):
        return "safetensors_single", st_file
    if os.path.exists(pt_index):
        return "bin_sharded", pt_index
    if os.path.exists(pt_file):
        return "bin_single", pt_file

    raise FileNotFoundError(
        f"Cannot find model weights in: {model_dir}\n"
        f"Expected one of:\n"
        f"  model.safetensors.index.json\n"
        f"  model.safetensors\n"
        f"  pytorch_model.bin.index.json\n"
        f"  pytorch_model.bin"
    )


def load_weight_map(model_dir: str):
    """
    Return:
        fmt: checkpoint format
        weight_map: dict[param_name] = shard_filename
        shard_to_params: dict[shard_filename] = [param_names...]
        metadata: index metadata or None
    """
    fmt, ref = detect_checkpoint_format(model_dir)

    if fmt == "safetensors_sharded":
        with open(ref, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        weight_map = index_data["weight_map"]
        metadata = index_data.get("metadata", None)

    elif fmt == "bin_sharded":
        with open(ref, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        weight_map = index_data["weight_map"]
        metadata = index_data.get("metadata", None)

    elif fmt == "safetensors_single":
        filename = os.path.basename(ref)
        weight_map = {}
        with safe_open(ref, framework="pt", device="cpu") as f:
            for key in f.keys():
                weight_map[key] = filename
        metadata = None

    elif fmt == "bin_single":
        filename = os.path.basename(ref)
        state = torch.load(ref, map_location="cpu")
        weight_map = {k: filename for k in state.keys()}
        metadata = None
        del state
        gc.collect()

    else:
        raise ValueError(f"Unsupported format: {fmt}")

    shard_to_params = defaultdict(list)
    for name, shard in weight_map.items():
        shard_to_params[shard].append(name)

    return fmt, weight_map, shard_to_params, metadata


class TensorReader:
    """
    Lazy shard reader to avoid loading all model weights into RAM.
    Supports:
      - sharded safetensors
      - single safetensors
      - sharded bin
      - single bin
    """

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.fmt, self.weight_map, self.shard_to_params, self.metadata = load_weight_map(model_dir)

        self.current_shard_name = None
        self.current_shard_obj = None
        self.current_state_dict = None

    def _close_current(self):
        self.current_shard_name = None
        self.current_shard_obj = None
        self.current_state_dict = None
        gc.collect()

    def _load_shard(self, shard_name: str):
        if self.current_shard_name == shard_name:
            return

        self._close_current()
        shard_path = os.path.join(self.model_dir, shard_name)

        if self.fmt in ("safetensors_sharded", "safetensors_single"):
            self.current_shard_obj = safe_open(shard_path, framework="pt", device="cpu")
        elif self.fmt in ("bin_sharded", "bin_single"):
            self.current_state_dict = torch.load(shard_path, map_location="cpu")
        else:
            raise ValueError(f"Unsupported format: {self.fmt}")

        self.current_shard_name = shard_name

    def get_tensor(self, name: str) -> torch.Tensor:
        if name not in self.weight_map:
            raise KeyError(f"Tensor {name} not found in {self.model_dir}")

        shard_name = self.weight_map[name]
        self._load_shard(shard_name)

        if self.current_shard_obj is not None:
            return self.current_shard_obj.get_tensor(name)
        if self.current_state_dict is not None:
            return self.current_state_dict[name]

        raise RuntimeError("No shard loaded.")

    def get_all_param_names(self):
        return set(self.weight_map.keys())

    def close(self):
        self._close_current()


def copy_non_weight_files(src_dir: str, dst_dir: str):
    """
    Copy tokenizer/config and other metadata files, but skip actual weight files.
    """
    ensure_dir(dst_dir)

    skip_suffixes = (
        ".safetensors",
        ".bin",
        ".index.json",
    )
    skip_exact = {
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }

    for name in os.listdir(src_dir):
        src_path = os.path.join(src_dir, name)
        dst_path = os.path.join(dst_dir, name)

        if os.path.isdir(src_path):
            continue

        if name in skip_exact:
            continue

        if any(name.endswith(suf) for suf in skip_suffixes):
            continue

        shutil.copy2(src_path, dst_path)


def trim_topk(delta: torch.Tensor, density: float) -> torch.Tensor:
    """
    Keep only top-k absolute entries in the tensor.
    The rest are set to zero.
    """
    if density >= 1.0:
        return delta

    if density <= 0.0:
        return torch.zeros_like(delta)

    numel = delta.numel()
    k = max(1, int(numel * density))
    if k >= numel:
        return delta

    flat = delta.reshape(-1)
    abs_flat = flat.abs()

    # topk indices
    topk = torch.topk(abs_flat, k=k, largest=True, sorted=False)
    idx = topk.indices

    trimmed = torch.zeros_like(flat)
    trimmed[idx] = flat[idx]
    return trimmed.view_as(delta)


def ties_merge_deltas(trimmed_deltas, expert_weights, merge_scale=1.0):
    """
    TIES merge:
      1) Trim already done outside
      2) Elect sign using weighted sum
      3) Merge only deltas whose sign agrees with elected sign
         using weighted average
    """
    assert len(trimmed_deltas) == len(expert_weights)

    device = trimmed_deltas[0].device
    dtype = trimmed_deltas[0].dtype

    sign_score = torch.zeros_like(trimmed_deltas[0], device=device, dtype=dtype)
    for delta, w in zip(trimmed_deltas, expert_weights):
        sign_score += delta * w

    elected_sign = sign_score.sign()

    numerator = torch.zeros_like(sign_score)
    denominator = torch.zeros_like(sign_score)

    for delta, w in zip(trimmed_deltas, expert_weights):
        agree_mask = (delta != 0) & (delta.sign() == elected_sign) & (elected_sign != 0)
        if agree_mask.any():
            numerator[agree_mask] += delta[agree_mask] * w
            denominator[agree_mask] += w

    merged = torch.zeros_like(sign_score)
    nonzero_mask = denominator != 0
    merged[nonzero_mask] = numerator[nonzero_mask] / denominator[nonzero_mask]

    if merge_scale != 1.0:
        merged = merged * merge_scale

    return merged


def save_index_like_base(base_reader: TensorReader, out_dir: str):
    """
    Write output index file with the same shard structure as base.
    """
    ensure_dir(out_dir)

    if base_reader.fmt == "safetensors_sharded":
        index_name = "model.safetensors.index.json"
    elif base_reader.fmt == "bin_sharded":
        index_name = "pytorch_model.bin.index.json"
    elif base_reader.fmt == "safetensors_single":
        # single file does not require an index
        return
    elif base_reader.fmt == "bin_single":
        return
    else:
        raise ValueError(f"Unsupported format: {base_reader.fmt}")

    index_data = {
        "metadata": base_reader.metadata if base_reader.metadata is not None else {},
        "weight_map": base_reader.weight_map,
    }

    index_path = os.path.join(out_dir, index_name)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)


def validate_same_param_space(base_reader: TensorReader, expert_readers):
    base_names = base_reader.get_all_param_names()

    for i, er in enumerate(expert_readers):
        expert_names = er.get_all_param_names()
        if base_names != expert_names:
            missing_in_expert = base_names - expert_names
            extra_in_expert = expert_names - base_names
            raise ValueError(
                f"Parameter set mismatch with expert #{i}\n"
                f"Missing in expert: {list(sorted(missing_in_expert))[:10]}\n"
                f"Extra in expert: {list(sorted(extra_in_expert))[:10]}"
            )


def merge_one_shard(base_reader: TensorReader, expert_readers, shard_name: str, out_dir: str):
    param_names = base_reader.shard_to_params[shard_name]
    out_tensors = {}

    print(f"\nProcessing shard: {shard_name}")
    print(f"Number of tensors in shard: {len(param_names)}")

    for idx, name in enumerate(param_names, 1):
        base_tensor = base_reader.get_tensor(name)

        if idx % 50 == 0 or idx == len(param_names):
            print(f"  [{idx}/{len(param_names)}] {name}")

        # Copy non-floating tensors directly
        if not is_float_tensor(base_tensor):
            out_tensors[name] = base_tensor
            continue

        base_calc = base_tensor.to(dtype=CALC_DTYPE)

        trimmed_deltas = []
        for er in expert_readers:
            expert_tensor = er.get_tensor(name)
            if expert_tensor.shape != base_tensor.shape:
                raise ValueError(
                    f"Shape mismatch on tensor {name}: "
                    f"base {tuple(base_tensor.shape)} vs expert {tuple(expert_tensor.shape)}"
                )

            delta = expert_tensor.to(dtype=CALC_DTYPE) - base_calc
            trimmed = trim_topk(delta, DENSITY)
            trimmed_deltas.append(trimmed)

        merged_delta = ties_merge_deltas(
            trimmed_deltas=trimmed_deltas,
            expert_weights=EXPERT_WEIGHTS,
            merge_scale=MERGE_SCALE,
        )

        merged_tensor = base_calc + merged_delta
        out_tensors[name] = merged_tensor.to(dtype=base_tensor.dtype)

        del base_calc
        del trimmed_deltas
        del merged_delta
        del merged_tensor
        gc.collect()

    out_path = os.path.join(out_dir, shard_name)
    save_file(out_tensors, out_path)

    del out_tensors
    gc.collect()


def merge_models():
    print("========== TIES Merging Start ==========")
    print(f"Base model:   {BASE_MODEL_DIR}")
    print(f"Expert models:")
    for p in EXPERT_MODEL_DIRS:
        print(f"  - {p}")
    print(f"Output dir:   {OUTPUT_DIR}")
    print(f"DENSITY:      {DENSITY}")
    print(f"WEIGHTS:      {EXPERT_WEIGHTS}")
    print(f"MERGE_SCALE:  {MERGE_SCALE}")
    print("=======================================")

    if len(EXPERT_MODEL_DIRS) != len(EXPERT_WEIGHTS):
        raise ValueError("Length of EXPERT_MODEL_DIRS must equal length of EXPERT_WEIGHTS.")

    ensure_dir(OUTPUT_DIR)

    if COPY_NON_WEIGHT_FILES:
        print("\nCopying non-weight files from base model...")
        copy_non_weight_files(BASE_MODEL_DIR, OUTPUT_DIR)

    base_reader = TensorReader(BASE_MODEL_DIR)
    expert_readers = [TensorReader(p) for p in EXPERT_MODEL_DIRS]

    try:
        print("\nValidating parameter spaces...")
        validate_same_param_space(base_reader, expert_readers)
        print("Parameter validation passed.")

        print("\nSaving index file...")
        save_index_like_base(base_reader, OUTPUT_DIR)

        # Process shards in the base model order
        shard_names = list(base_reader.shard_to_params.keys())

        for shard_name in shard_names:
            merge_one_shard(
                base_reader=base_reader,
                expert_readers=expert_readers,
                shard_name=shard_name,
                out_dir=OUTPUT_DIR,
            )

        # Save merge config for reproducibility
        merge_cfg = {
            "method": "TIES-Merging",
            "base_model": BASE_MODEL_DIR,
            "expert_models": EXPERT_MODEL_DIRS,
            "expert_weights": EXPERT_WEIGHTS,
            "density": DENSITY,
            "merge_scale": MERGE_SCALE,
            "calc_dtype": str(CALC_DTYPE),
        }
        with open(os.path.join(OUTPUT_DIR, "merge_config.json"), "w", encoding="utf-8") as f:
            json.dump(merge_cfg, f, ensure_ascii=False, indent=2)

        print("\n========== TIES Merging Finished ==========")
        print(f"Merged model saved to:\n{OUTPUT_DIR}")

    finally:
        base_reader.close()
        for er in expert_readers:
            er.close()
        gc.collect()


if __name__ == "__main__":
    merge_models()