import os
import gc
import json
import time
import shutil
import hashlib
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

import torch
from datasets import load_dataset
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


# =========================================================
# User config
# =========================================================

BASE_MODEL_DIR = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B"
EXPERT_MODEL_DIRS = [
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Math-1.5B",
    #r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B-Instruct",
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Coder-1.5B",
]
OUTPUT_DIR = r"D:\毕业设计\AIM\models\DARE_TIES_AIM_0.1\Qwen2.5-1.5B-DARE-TIES-AIM-mathcode"

# If True, delete OUTPUT_DIR before writing.
OVERWRITE_OUTPUT_DIR = False

# -------------------------
# DARE config
# -------------------------
ENABLE_DARE = True
DARE_DROP_RATE = 0.1
DARE_RESCALE = True
DARE_SEED = 42

# -------------------------
# TIES config
# -------------------------
DENSITY = 0.30
EXPERT_WEIGHTS = [1.0,  1.3]
MERGE_SCALE = 0.15

# -------------------------
# AIM config
# Official repo recommends omega in roughly 0.2~0.6
# -------------------------
ENABLE_AIM = True
AIM_OMEGA = 0.25
AIM_NONLINEAR_POWER = 1.0
AIM_SKIP_EMBED = True
AIM_STRICT_SHAPE = False

# -------------------------
# Calibration data config
# -------------------------
CALIB_SOURCE = "hf"   # "hf", "local_jsonl", "local_txt"
CALIB_PATH_OR_NAME = "mit-han-lab/pile-val-backup"
CALIB_SPLIT = "validation"
CALIB_TEXT_FIELD = "text"
CALIB_N_SAMPLES = 256
CALIB_BLOCK_SIZE = 512
CALIB_SEED = 42

# -------------------------
# Runtime config
# -------------------------
CALC_DTYPE = torch.float32
COPY_NON_WEIGHT_FILES = True

# Limit CPU pressure so the whole PC does not freeze.
MAX_CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))
MAX_INTEROP_THREADS = 1

# Progress / safety
PRINT_EVERY_N_TENSORS = 50
SLEEP_BETWEEN_SHARDS_SEC = 0.2

# Calibration runtime
CALIB_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CALIB_MODEL_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
TRUST_REMOTE_CODE = True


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
    print(f"torch.get_num_threads()         = {torch.get_num_threads()}")
    try:
        print(f"torch.get_num_interop_threads() = {torch.get_num_interop_threads()}")
    except Exception:
        pass
    print("=============================")


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def prepare_output_dir(path: str, overwrite: bool):
    if os.path.exists(path) and overwrite:
        print(f"Deleting existing output directory: {path}")
        shutil.rmtree(path)
    ensure_dir(path)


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
        clear_memory()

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
        clear_memory()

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


def validate_same_param_space(base_reader: TensorReader, expert_readers: List[TensorReader]):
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


def save_tensor_dict(out_tensors: Dict[str, torch.Tensor], out_path: str, fmt: str):
    if fmt in ("safetensors_sharded", "safetensors_single"):
        save_file(out_tensors, out_path)
    elif fmt in ("bin_sharded", "bin_single"):
        torch.save(out_tensors, out_path)
    else:
        raise ValueError(f"Unsupported output format: {fmt}")


# =========================================================
# DARE + TIES core
# =========================================================

def apply_dare_inplace(
    delta: torch.Tensor,
    drop_rate: float,
    rescale: bool,
    seed: int,
    tensor_name: str,
    expert_idx: int,
):
    """
    In-place DARE:
      1) sample keep mask
      2) zero dropped entries
      3) optionally rescale kept entries by 1 / keep_prob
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


def ties_merge_deltas(trimmed_deltas: List[torch.Tensor], expert_weights: List[float], merge_scale: float = 1.0):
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

        numerator.add_(delta * agree_f, alpha=w)
        denominator.add_(agree_f, alpha=w)

    merged = torch.zeros_like(sign_score)
    nonzero = denominator != 0
    merged[nonzero] = numerator[nonzero] / denominator[nonzero]

    if merge_scale != 1.0:
        merged.mul_(merge_scale)

    return merged


# =========================================================
# AIM helpers
# =========================================================

def get_module_name_from_weight_name(tensor_name: str) -> Optional[str]:
    if tensor_name.endswith(".weight"):
        return tensor_name[:-7]
    return None


def nonlinear_scale(x: torch.Tensor) -> torch.Tensor:
    if AIM_NONLINEAR_POWER == 1.0:
        return x
    return x.pow(AIM_NONLINEAR_POWER)


def iter_local_texts_jsonl(path: str, text_field: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    if text_field in obj and isinstance(obj[text_field], str):
                        yield obj[text_field]
                        continue
                    for value in obj.values():
                        if isinstance(value, str):
                            yield value
                            break
                elif isinstance(obj, str):
                    yield obj
            except json.JSONDecodeError:
                yield line


def iter_local_texts_txt(path: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def get_calibration_text_iterator() -> Iterable[str]:
    if CALIB_SOURCE == "hf":
        dataset = load_dataset(CALIB_PATH_OR_NAME, split=CALIB_SPLIT)
        dataset = dataset.shuffle(seed=CALIB_SEED)
        for row in dataset:
            if CALIB_TEXT_FIELD in row and isinstance(row[CALIB_TEXT_FIELD], str):
                yield row[CALIB_TEXT_FIELD]
            else:
                for value in row.values():
                    if isinstance(value, str):
                        yield value
                        break
    elif CALIB_SOURCE == "local_jsonl":
        for text in iter_local_texts_jsonl(CALIB_PATH_OR_NAME, CALIB_TEXT_FIELD):
            yield text
    elif CALIB_SOURCE == "local_txt":
        for text in iter_local_texts_txt(CALIB_PATH_OR_NAME):
            yield text
    else:
        raise ValueError(f"Unsupported CALIB_SOURCE: {CALIB_SOURCE}")


def build_calib_blocks(tokenizer) -> List[torch.Tensor]:
    samples = []
    n_run = 0

    for text in get_calibration_text_iterator():
        text = text.strip()
        if not text:
            continue

        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) == 0 or len(token_ids) > CALIB_BLOCK_SIZE:
            continue

        sample = torch.tensor([token_ids], dtype=torch.long)
        if sample.numel() == 0:
            continue

        samples.append(sample)
        n_run += 1
        if n_run >= CALIB_N_SAMPLES:
            break

    if not samples:
        raise RuntimeError("No valid calibration samples were collected.")

    cat_samples = torch.cat(samples, dim=1)
    n_split = cat_samples.shape[1] // CALIB_BLOCK_SIZE

    if n_split == 0:
        raise RuntimeError(
            f"Collected calibration tokens are insufficient for one block of size {CALIB_BLOCK_SIZE}."
        )

    print(f"Calibration texts collected: {len(samples)}")
    print(f"Calibration token blocks: {n_split}")

    return [
        cat_samples[:, i * CALIB_BLOCK_SIZE:(i + 1) * CALIB_BLOCK_SIZE]
        for i in range(n_split)
    ]


@torch.no_grad()
def collect_activation_importance(base_model_dir: str) -> Dict[str, torch.Tensor]:
    """
    Collect average input-channel magnitudes for each module with a weight.
    This follows the official AIM implementation logic:
    get average |activation| per channel on a task-agnostic calibration set.
    """
    print("\n========== Collecting AIM activation statistics ==========")
    print(f"Calibration source:      {CALIB_SOURCE}")
    print(f"Calibration path/name:   {CALIB_PATH_OR_NAME}")
    if CALIB_SOURCE == "hf":
        print(f"Calibration split:       {CALIB_SPLIT}")
    print(f"Calibration text field:  {CALIB_TEXT_FIELD}")
    print(f"Calibration n_samples:   {CALIB_N_SAMPLES}")
    print(f"Calibration block_size:  {CALIB_BLOCK_SIZE}")
    print(f"Calibration device:      {CALIB_DEVICE}")
    print(f"Calibration model dtype: {CALIB_MODEL_DTYPE}")
    print("=========================================================")

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_dir,
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        torch_dtype=CALIB_MODEL_DTYPE,
        low_cpu_mem_usage=True,
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    model.eval()
    model.to(CALIB_DEVICE)

    input_scale_dict: Dict[str, torch.Tensor] = {}

    def stat_input_hook(module, module_inputs, module_outputs, name: str):
        x = module_inputs[0] if isinstance(module_inputs, tuple) else module_inputs
        if not torch.is_tensor(x):
            return
        if x.numel() == 0:
            return

        x_stat = x.detach().view(-1, x.shape[-1]).abs().mean(dim=0).cpu().float()
        if name not in input_scale_dict:
            input_scale_dict[name] = x_stat
        else:
            input_scale_dict[name] += x_stat

    hooks = []
    for name, module in model.named_modules():
        if hasattr(module, "weight") and (not AIM_SKIP_EMBED or "embed" not in name.lower()):
            hooks.append(
                module.register_forward_hook(
                    lambda m, x, y, n=name: stat_input_hook(m, x, y, n)
                )
            )

    blocks = build_calib_blocks(tokenizer)
    for idx, input_ids in enumerate(blocks, 1):
        input_ids = input_ids.to(CALIB_DEVICE)
        model(input_ids=input_ids, use_cache=False)
        if idx % 10 == 0 or idx == len(blocks):
            print(f"  Calibration forward [{idx}/{len(blocks)}]")

    for hook in hooks:
        hook.remove()

    model.to("cpu")
    del model
    clear_memory()

    print(f"Collected AIM stats for {len(input_scale_dict)} modules.")
    return input_scale_dict


def build_relaxation_factor(base_importance_1d: torch.Tensor, target_shape: torch.Size) -> Optional[torch.Tensor]:
    """
    Convert 1D channel importance into a broadcastable tensor.

    For most LLM linear weights, weight.shape == [out_features, in_features],
    while activation importance corresponds to input channels, i.e. last dim.
    """
    base_importance_1d = base_importance_1d.to(dtype=CALC_DTYPE).abs()

    max_value = torch.max(base_importance_1d)
    if max_value.item() > 0:
        base_importance_1d = base_importance_1d / max_value

    base_importance_1d = nonlinear_scale(base_importance_1d)

    if len(target_shape) == 1 and base_importance_1d.numel() == target_shape[0]:
        mapped_importance = base_importance_1d
    elif len(target_shape) >= 2 and base_importance_1d.numel() == target_shape[-1]:
        view_shape = [1] * len(target_shape)
        view_shape[-1] = base_importance_1d.numel()
        mapped_importance = base_importance_1d.view(*view_shape)
    elif len(target_shape) >= 2 and base_importance_1d.numel() == target_shape[0]:
        # Fallback branch for modules whose stored weight layout matches output channels first.
        view_shape = [1] * len(target_shape)
        view_shape[0] = base_importance_1d.numel()
        mapped_importance = base_importance_1d.view(*view_shape)
    else:
        if AIM_STRICT_SHAPE:
            raise ValueError(
                f"Cannot broadcast AIM importance of shape {(base_importance_1d.numel(),)} "
                f"to target tensor shape {tuple(target_shape)}"
            )
        return None

    relaxation_factor = 1.0 - (mapped_importance * (1.0 - AIM_OMEGA))
    return relaxation_factor.to(dtype=CALC_DTYPE)


def apply_aim_to_delta(
    tensor_name: str,
    merged_delta: torch.Tensor,
    activation_scales: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Apply AIM relaxation to the final merged delta.
    This matches the official performAIM.py / relax_on_merged idea.
    """
    if not ENABLE_AIM:
        return merged_delta

    if AIM_SKIP_EMBED and "embed" in tensor_name.lower():
        return merged_delta

    module_name = get_module_name_from_weight_name(tensor_name)
    if module_name is None:
        return merged_delta

    if module_name not in activation_scales:
        return merged_delta

    relaxation_factor = build_relaxation_factor(activation_scales[module_name], merged_delta.shape)
    if relaxation_factor is None:
        return merged_delta

    return merged_delta * relaxation_factor


# =========================================================
# Merge logic
# =========================================================

def merge_one_shard(
    base_reader: TensorReader,
    expert_readers: List[TensorReader],
    shard_name: str,
    out_dir: str,
    activation_scales: Optional[Dict[str, torch.Tensor]],
):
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

            # Keep non-floating tensors unchanged.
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

            # Step 4: AIM relaxation on final merged delta
            if ENABLE_AIM and activation_scales is not None:
                merged_delta = apply_aim_to_delta(name, merged_delta, activation_scales)

            merged_tensor = base_calc + merged_delta
            out_tensors[name] = merged_tensor.to(dtype=base_tensor.dtype)

            del base_calc
            del processed_deltas
            del merged_delta
            del merged_tensor

    out_path = os.path.join(out_dir, shard_name)
    save_tensor_dict(out_tensors, out_path, base_reader.fmt)

    shard_time = time.time() - shard_start
    print(f"Shard done in {shard_time:.1f}s -> {out_path}")

    del out_tensors
    clear_memory()

    if SLEEP_BETWEEN_SHARDS_SEC > 0:
        time.sleep(SLEEP_BETWEEN_SHARDS_SEC)


def merge_models():
    configure_torch_runtime()

    print("========== CPU-Friendly DARE + TIES + AIM Start ==========")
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

    print("\n[AIM]")
    print(f"  ENABLE_AIM:           {ENABLE_AIM}")
    print(f"  AIM_OMEGA:            {AIM_OMEGA}")
    print(f"  AIM_NONLINEAR_POWER:  {AIM_NONLINEAR_POWER}")
    print(f"  AIM_SKIP_EMBED:       {AIM_SKIP_EMBED}")
    print(f"  AIM_STRICT_SHAPE:     {AIM_STRICT_SHAPE}")

    print("\n[Runtime]")
    print(f"  CALC_DTYPE:              {CALC_DTYPE}")
    print(f"  MAX_CPU_THREADS:         {MAX_CPU_THREADS}")
    print(f"  MAX_INTEROP_THREADS:     {MAX_INTEROP_THREADS}")
    print(f"  SLEEP_BETWEEN_SHARDS:    {SLEEP_BETWEEN_SHARDS_SEC}")
    print(f"  OVERWRITE_OUTPUT_DIR:    {OVERWRITE_OUTPUT_DIR}")
    print("=========================================================")

    if len(EXPERT_MODEL_DIRS) != len(EXPERT_WEIGHTS):
        raise ValueError("Length of EXPERT_MODEL_DIRS must equal length of EXPERT_WEIGHTS.")

    prepare_output_dir(OUTPUT_DIR, OVERWRITE_OUTPUT_DIR)

    if COPY_NON_WEIGHT_FILES:
        print("\nCopying non-weight files from base model...")
        copy_non_weight_files(BASE_MODEL_DIR, OUTPUT_DIR)

    activation_scales = None
    if ENABLE_AIM:
        activation_scales = collect_activation_importance(BASE_MODEL_DIR)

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
                activation_scales=activation_scales,
            )

        merge_cfg = {
            "method": "DARE+TIES+AIM",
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
            "enable_aim": ENABLE_AIM,
            "aim_omega": AIM_OMEGA,
            "aim_nonlinear_power": AIM_NONLINEAR_POWER,
            "aim_skip_embed": AIM_SKIP_EMBED,
            "aim_strict_shape": AIM_STRICT_SHAPE,
            "calib_source": CALIB_SOURCE,
            "calib_path_or_name": CALIB_PATH_OR_NAME,
            "calib_split": CALIB_SPLIT,
            "calib_text_field": CALIB_TEXT_FIELD,
            "calib_n_samples": CALIB_N_SAMPLES,
            "calib_block_size": CALIB_BLOCK_SIZE,
            "calib_seed": CALIB_SEED,
            "calib_device": CALIB_DEVICE,
            "calib_model_dtype": str(CALIB_MODEL_DTYPE),
        }

        with open(os.path.join(OUTPUT_DIR, "merge_config.json"), "w", encoding="utf-8") as f:
            json.dump(merge_cfg, f, ensure_ascii=False, indent=2)

        total_time = time.time() - start_time
        print("\n========== Finished ==========")
        print(f"Merged model saved to:\n{OUTPUT_DIR}")
        print(f"Total time: {total_time / 60:.2f} min")

    finally:
        base_reader.close()
        for er in expert_readers:
            er.close()
        clear_memory()


if __name__ == "__main__":
    merge_models()
