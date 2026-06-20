import os
import gc
import json
import time
import math
import shutil
import hashlib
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
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-coder-1.5B",
]
OUTPUT_DIR = r"D:\毕业设计\AIM\models\DARE_TIES_0.1\Qwen2.5-1.5B-DARE-TIES-mathcodeinstruct"

# -------------------------
# DARE config
# -------------------------
ENABLE_DARE = True
DARE_DROP_RATE = 0.30
DARE_RESCALE = True
DARE_SEED = 42

# -------------------------
# TIES config
# -------------------------
DENSITY = 0.30
EXPERT_WEIGHTS = [1.0, 1.0, 1.0]
MERGE_SCALE = 0.1

# -------------------------
# Runtime config
# -------------------------
CALC_DTYPE = torch.float32
COPY_NON_WEIGHT_FILES = True

# Limit CPU pressure so the whole PC does not freeze.
# A safe default on Windows is 4 or half of logical cores.
MAX_CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))
MAX_INTEROP_THREADS = 1

# Progress / safety
PRINT_EVERY_N_TENSORS = 50
SLEEP_BETWEEN_SHARDS_SEC = 0.2


# =========================================================
# Runtime helpers
# =========================================================

def configure_torch_runtime():
    torch.set_grad_enabled(False)
    torch.set_num_threads(MAX_CPU_THREADS)
    try:
        torch.set_num_interop_threads(MAX_INTEROP_THREADS)
    except Exception:
        pass

    print("========== Runtime ==========")
    print(f"torch.get_num_threads()       = {torch.get_num_threads()}")
    try:
        print(f"torch.get_num_interop_threads() = {torch.get_num_interop_threads()}")
    except Exception:
        pass
    print("=============================")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def is_float_tensor(t: torch.Tensor) -> bool:
    return torch.is_floating_point(t)


def stable_uint32(seed: int, expert_idx: int, tensor_name: str) -> int:
    """
    Generate a stable 32-bit seed independent of Python's randomized hash().
    """
    raw = f"{seed}|{expert_idx}|{tensor_name}".encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


# =========================================================
# Checkpoint format / reader
# =========================================================

def detect_checkpoint_format(model_dir: str):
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
    Lazy shard reader to reduce RAM usage.
    Only one shard stays open at a time.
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
        gc.collect()


# =========================================================
# File copy / validation
# =========================================================

def copy_non_weight_files(src_dir: str, dst_dir: str):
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


def save_index_like_base(base_reader: TensorReader, out_dir: str):
    ensure_dir(out_dir)

    if base_reader.fmt == "safetensors_sharded":
        index_name = "model.safetensors.index.json"
    elif base_reader.fmt == "bin_sharded":
        index_name = "pytorch_model.bin.index.json"
    elif base_reader.fmt in ("safetensors_single", "bin_single"):
        return
    else:
        raise ValueError(f"Unsupported format: {base_reader.fmt}")

    index_data = {
        "metadata": base_reader.metadata if base_reader.metadata is not None else {},
        "weight_map": base_reader.weight_map,
    }

    with open(os.path.join(out_dir, index_name), "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)


# =========================================================
# DARE + TIES core
# =========================================================

def apply_dare_inplace(delta: torch.Tensor, drop_rate: float, rescale: bool, seed: int, tensor_name: str, expert_idx: int):
    """
    In-place DARE:
      1) sample keep mask
      2) zero dropped entries
      3) rescale kept entries by 1 / keep_prob
    """
    if drop_rate <= 0.0:
        return delta

    if drop_rate >= 1.0:
        delta.zero_()
        return delta

    keep_prob = 1.0 - drop_rate

    gen = torch.Generator(device="cpu")
    gen.manual_seed(stable_uint32(seed, expert_idx, tensor_name))

    mask = torch.rand(delta.shape, generator=gen, device="cpu") < keep_prob
    delta.mul_(mask.to(dtype=delta.dtype))

    if rescale and keep_prob > 0.0:
        delta.div_(keep_prob)

    return delta


def trim_topk(delta: torch.Tensor, density: float) -> torch.Tensor:
    """
    Exact top-k trim by absolute value.
    Keeps merge behavior consistent with the original TIES idea.
    """
    if density >= 1.0:
        return delta

    if density <= 0.0:
        return torch.zeros_like(delta)

    flat = delta.reshape(-1)
    numel = flat.numel()
    k = max(1, int(numel * density))

    if k >= numel:
        return delta

    abs_flat = flat.abs()
    _, idx = torch.topk(abs_flat, k=k, largest=True, sorted=False)

    trimmed = torch.zeros_like(flat)
    trimmed[idx] = flat[idx]
    return trimmed.view_as(delta)


def ties_merge_deltas(trimmed_deltas, expert_weights, merge_scale=1.0):
    """
    TIES:
      1) sign election by weighted sum
      2) keep only updates agreeing with elected sign
      3) weighted average
    """
    assert len(trimmed_deltas) == len(expert_weights)

    sign_score = torch.zeros_like(trimmed_deltas[0])
    for delta, w in zip(trimmed_deltas, expert_weights):
        sign_score.add_(delta, alpha=w)

    elected_sign = sign_score.sign()

    numerator = torch.zeros_like(sign_score)
    denominator = torch.zeros_like(sign_score)

    for delta, w in zip(trimmed_deltas, expert_weights):
        agree = (delta != 0) & (delta.sign() == elected_sign) & (elected_sign != 0)
        agree_f = agree.to(dtype=sign_score.dtype)

        # numerator += delta * w where agree
        numerator.add_(delta * agree_f, alpha=w)

        # denominator += w where agree
        denominator.add_(agree_f, alpha=w)

    merged = torch.zeros_like(sign_score)
    nonzero = denominator != 0
    merged[nonzero] = numerator[nonzero] / denominator[nonzero]

    if merge_scale != 1.0:
        merged.mul_(merge_scale)

    return merged


# =========================================================
# Merge logic
# =========================================================

def merge_one_shard(base_reader: TensorReader, expert_readers, shard_name: str, out_dir: str):
    param_names = base_reader.shard_to_params[shard_name]
    out_tensors = {}

    print(f"\nProcessing shard: {shard_name}")
    print(f"Number of tensors in shard: {len(param_names)}")

    shard_start = time.time()

    with torch.inference_mode():
        for idx, name in enumerate(param_names, 1):
            base_tensor = base_reader.get_tensor(name)

            if idx % PRINT_EVERY_N_TENSORS == 0 or idx == len(param_names):
                print(f"  [{idx}/{len(param_names)}] {name}")

            # Keep non-floating tensors unchanged
            if not is_float_tensor(base_tensor):
                out_tensors[name] = base_tensor
                continue

            base_calc = base_tensor.to(dtype=CALC_DTYPE)
            processed_deltas = []

            for expert_idx, er in enumerate(expert_readers):
                expert_tensor = er.get_tensor(name)

                if expert_tensor.shape != base_tensor.shape:
                    raise ValueError(
                        f"Shape mismatch on tensor {name}: "
                        f"base {tuple(base_tensor.shape)} vs expert {tuple(expert_tensor.shape)}"
                    )

                # delta = expert - base
                delta = expert_tensor.to(dtype=CALC_DTYPE)
                delta.sub_(base_calc)

                # Step 1: DARE
                if ENABLE_DARE:
                    apply_dare_inplace(
                        delta=delta,
                        drop_rate=DARE_DROP_RATE,
                        rescale=DARE_RESCALE,
                        seed=DARE_SEED,
                        tensor_name=name,
                        expert_idx=expert_idx,
                    )

                # Step 2: TIES trim
                delta = trim_topk(delta, DENSITY)
                processed_deltas.append(delta)

            # Step 3: TIES sign election + merge
            merged_delta = ties_merge_deltas(
                trimmed_deltas=processed_deltas,
                expert_weights=EXPERT_WEIGHTS,
                merge_scale=MERGE_SCALE,
            )

            merged_tensor = base_calc + merged_delta
            out_tensors[name] = merged_tensor.to(dtype=base_tensor.dtype)

            # Let Python drop references naturally
            del base_calc
            del processed_deltas
            del merged_delta
            del merged_tensor

    out_path = os.path.join(out_dir, shard_name)
    save_file(out_tensors, out_path)

    shard_time = time.time() - shard_start
    print(f"Shard done in {shard_time:.1f}s -> {out_path}")

    del out_tensors
    gc.collect()

    if SLEEP_BETWEEN_SHARDS_SEC > 0:
        time.sleep(SLEEP_BETWEEN_SHARDS_SEC)


def merge_models():
    configure_torch_runtime()

    print("========== CPU-Friendly DARE + TIES Start ==========")
    print(f"Base model:   {BASE_MODEL_DIR}")
    print("Expert models:")
    for p in EXPERT_MODEL_DIRS:
        print(f"  - {p}")
    print(f"Output dir:   {OUTPUT_DIR}")

    print("\n[DARE]")
    print(f"  ENABLE_DARE:    {ENABLE_DARE}")
    print(f"  DARE_DROP_RATE: {DARE_DROP_RATE}")
    print(f"  DARE_RESCALE:   {DARE_RESCALE}")
    print(f"  DARE_SEED:      {DARE_SEED}")

    print("\n[TIES]")
    print(f"  DENSITY:        {DENSITY}")
    print(f"  EXPERT_WEIGHTS: {EXPERT_WEIGHTS}")
    print(f"  MERGE_SCALE:    {MERGE_SCALE}")

    print("\n[Runtime]")
    print(f"  CALC_DTYPE:              {CALC_DTYPE}")
    print(f"  MAX_CPU_THREADS:         {MAX_CPU_THREADS}")
    print(f"  MAX_INTEROP_THREADS:     {MAX_INTEROP_THREADS}")
    print(f"  SLEEP_BETWEEN_SHARDS:    {SLEEP_BETWEEN_SHARDS_SEC}")
    print("====================================================")

    if len(EXPERT_MODEL_DIRS) != len(EXPERT_WEIGHTS):
        raise ValueError("Length of EXPERT_MODEL_DIRS must equal length of EXPERT_WEIGHTS.")

    ensure_dir(OUTPUT_DIR)

    if COPY_NON_WEIGHT_FILES:
        print("\nCopying non-weight files from base model...")
        copy_non_weight_files(BASE_MODEL_DIR, OUTPUT_DIR)

    base_reader = TensorReader(BASE_MODEL_DIR)
    expert_readers = [TensorReader(p) for p in EXPERT_MODEL_DIRS]

    start_time = time.time()

    try:
        print("\nValidating parameter spaces...")
        validate_same_param_space(base_reader, expert_readers)
        print("Parameter validation passed.")

        print("\nSaving index file...")
        save_index_like_base(base_reader, OUTPUT_DIR)

        shard_names = list(base_reader.shard_to_params.keys())

        for shard_name in shard_names:
            merge_one_shard(
                base_reader=base_reader,
                expert_readers=expert_readers,
                shard_name=shard_name,
                out_dir=OUTPUT_DIR,
            )

        merge_cfg = {
            "method": "DARE+TIES-CPUFriendly",
            "base_model": BASE_MODEL_DIR,
            "expert_models": EXPERT_MODEL_DIRS,
            "enable_dare": ENABLE_DARE,
            "dare_drop_rate": DARE_DROP_RATE,
            "dare_rescale": DARE_RESCALE,
            "dare_seed": DARE_SEED,
            "density": DENSITY,
            "expert_weights": EXPERT_WEIGHTS,
            "merge_scale": MERGE_SCALE,
            "calc_dtype": str(CALC_DTYPE),
            "max_cpu_threads": MAX_CPU_THREADS,
            "max_interop_threads": MAX_INTEROP_THREADS,
        }

        with open(os.path.join(OUTPUT_DIR, "merge_config.json"), "w", encoding="utf-8") as f:
            json.dump(merge_cfg, f, ensure_ascii=False, indent=2)

        total_time = time.time() - start_time
        print("\n========== Finished ==========")
        print(f"Merged model saved to:\n{OUTPUT_DIR}")
        print(f"Total time: {total_time/60:.2f} min")

    finally:
        base_reader.close()
        for er in expert_readers:
            er.close()
        gc.collect()


if __name__ == "__main__":
    merge_models()