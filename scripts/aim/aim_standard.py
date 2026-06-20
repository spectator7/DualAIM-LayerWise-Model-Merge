import os
import gc
import json
import shutil
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# =========================================================
# User config
# =========================================================

# Input models
BASE_MODEL_DIR = r"/root/autodl-tmp/models/tinyllama/TinyLlama-1.1B-base"
MERGED_MODEL_DIR = r"/root/autodl-tmp/models/tinyllama/TinyLlama-dot-v2.0-TA"
OUTPUT_DIR = r"/root/autodl-tmp/models/tinyllama/TinyLlama-AIM-dot-v2.0-TA"

# If True, OUTPUT_DIR will be deleted before writing.
OVERWRITE_OUTPUT_DIR = True

# Copy tokenizer/config files from base model.
COPY_NON_WEIGHT_FILES = True

# Save format
SAFE_SERIALIZATION = True
MAX_SHARD_SIZE = "2GB"

# -------------------------
# AIM config
# -------------------------
ENABLE_AIM = True
AIM_OMEGA = 0.40
AIM_NONLINEAR_POWER = 1.0

# Target mode:
#   "linear"   : conservative implementation; apply AIM only to nn.Linear weights.
#   "official" : closer to the official AIM repository; collect every module with .weight
#                except embedding layers, including norm layers if they have weight.
AIM_TARGET_MODE = "official"
AIM_APPLY_TO_LM_HEAD = True
AIM_SKIP_EMBED = True
AIM_SKIP_NORM = True
AIM_STRICT_SHAPE = False

# Runtime
CALC_DTYPE = torch.float32
MAX_CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))
MAX_INTEROP_THREADS = 1
PRINT_EVERY_N_TENSORS = 100

# -------------------------
# Calibration data config
# -------------------------
CALIB_SOURCE = "hf"  # "hf", "local_jsonl", "local_txt"
CALIB_PATH_OR_NAME = "mit-han-lab/pile-val-backup"
CALIB_SPLIT = "validation"
CALIB_TEXT_FIELD = "text"
CALIB_SEED = 42

# The AIM paper uses 256 sequences of around 2048 tokens in the main setting.
# For quick experiments on a 1.5B model, 32 or 64 blocks are usually enough to sanity-check.
CALIB_N_BLOCKS = 256
CALIB_BLOCK_SIZE = 2048
CALIB_MAX_TEXTS_TO_SCAN = 20000
CALIB_USE_STREAMING = False

CALIB_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CALIB_MODEL_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32


# =========================================================
# Utilities
# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def configure_runtime():
    torch.set_grad_enabled(False)
    torch.set_num_threads(MAX_CPU_THREADS)
    try:
        torch.set_num_interop_threads(MAX_INTEROP_THREADS)
    except Exception:
        pass


def is_float_tensor(t: torch.Tensor) -> bool:
    return torch.is_floating_point(t)


def prepare_output_dir(path: str, overwrite: bool):
    if os.path.isdir(path) and os.listdir(path):
        if overwrite:
            print(f"[Output] Removing existing directory: {path}")
            shutil.rmtree(path)
        else:
            raise FileExistsError(
                f"Output directory exists and is non-empty:\n{path}\n"
                f"Set OVERWRITE_OUTPUT_DIR=True to remove it automatically."
            )
    ensure_dir(path)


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
        clear_memory()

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


def save_tensor_dict(out_tensors: Dict[str, torch.Tensor], out_path: str, fmt: str):
    if fmt in ("safetensors_sharded", "safetensors_single"):
        save_file(out_tensors, out_path)
    elif fmt in ("bin_sharded", "bin_single"):
        torch.save(out_tensors, out_path)
    else:
        raise ValueError(f"Unsupported output format: {fmt}")


def save_index_like_base(base_reader: TensorReader, out_dir: str):
    """
    Write output index file with the same shard structure as base.
    """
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

    index_path = os.path.join(out_dir, index_name)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=2)


def validate_same_param_space(base_reader: TensorReader, merged_reader: TensorReader):
    base_names = base_reader.get_all_param_names()
    merged_names = merged_reader.get_all_param_names()

    if base_names != merged_names:
        missing_in_merged = base_names - merged_names
        extra_in_merged = merged_names - base_names
        raise ValueError(
            "Parameter set mismatch between base and merged model.\n"
            f"Missing in merged: {list(sorted(missing_in_merged))[:10]}\n"
            f"Extra in merged: {list(sorted(extra_in_merged))[:10]}"
        )


# =========================================================
# AIM helpers
# =========================================================

def get_module_name_from_weight_name(tensor_name: str) -> Optional[str]:
    if tensor_name.endswith(".weight"):
        return tensor_name[:-7]
    return None


def should_collect_module(name: str, module: nn.Module) -> bool:
    """
    Decide whether this module should be used for AIM activation statistics.
    """
    lower = name.lower()

    if not hasattr(module, "weight"):
        return False

    if AIM_SKIP_EMBED and "embed" in lower:
        return False

    if not AIM_APPLY_TO_LM_HEAD and lower == "lm_head":
        return False

    if AIM_TARGET_MODE == "official":
        # Official repository behavior: collect modules with .weight except embeddings.
        return True

    if AIM_TARGET_MODE == "linear":
        if AIM_SKIP_NORM and ("norm" in lower or "ln" in lower):
            return False
        return isinstance(module, nn.Linear)

    raise ValueError(f"Unsupported AIM_TARGET_MODE: {AIM_TARGET_MODE}")


def should_apply_aim_to_tensor(tensor_name: str, activation_scales: Dict[str, torch.Tensor]) -> bool:
    """
    Decide whether AIM should be applied to this tensor.
    Only module weights with collected activation statistics are adjusted.
    """
    if not ENABLE_AIM:
        return False

    lower = tensor_name.lower()
    if AIM_SKIP_EMBED and "embed" in lower:
        return False

    if AIM_TARGET_MODE == "linear" and AIM_SKIP_NORM and ("norm" in lower or "ln" in lower):
        return False

    module_name = get_module_name_from_weight_name(tensor_name)
    if module_name is None:
        return False

    return module_name in activation_scales


def nonlinear_scale(x: torch.Tensor) -> torch.Tensor:
    if AIM_NONLINEAR_POWER == 1.0:
        return x
    return x.clamp(min=0.0).pow(AIM_NONLINEAR_POWER)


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
        dataset = load_dataset(
            CALIB_PATH_OR_NAME,
            split=CALIB_SPLIT,
            streaming=CALIB_USE_STREAMING,
        )
        if not CALIB_USE_STREAMING:
            dataset = dataset.shuffle(seed=CALIB_SEED)
        else:
            dataset = dataset.shuffle(seed=CALIB_SEED, buffer_size=10_000)

        for idx, row in enumerate(dataset):
            if idx >= CALIB_MAX_TEXTS_TO_SCAN:
                break

            if CALIB_TEXT_FIELD in row and isinstance(row[CALIB_TEXT_FIELD], str):
                yield row[CALIB_TEXT_FIELD]
            else:
                for value in row.values():
                    if isinstance(value, str):
                        yield value
                        break

    elif CALIB_SOURCE == "local_jsonl":
        yield from iter_local_texts_jsonl(CALIB_PATH_OR_NAME, CALIB_TEXT_FIELD)

    elif CALIB_SOURCE == "local_txt":
        yield from iter_local_texts_txt(CALIB_PATH_OR_NAME)

    else:
        raise ValueError(f"Unsupported CALIB_SOURCE: {CALIB_SOURCE}")


def build_calib_blocks(tokenizer) -> List[torch.Tensor]:
    """
    Build fixed-length calibration blocks by continuously tokenizing text.
    This avoids discarding long calibration samples and is closer to the AIM/AWQ-style setup.
    """
    blocks: List[torch.Tensor] = []
    token_buffer: List[int] = []
    n_texts = 0
    n_tokens_seen = 0

    eos_id = tokenizer.eos_token_id

    for text in get_calibration_text_iterator():
        text = text.strip()
        if not text:
            continue

        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) == 0:
            continue

        n_texts += 1
        n_tokens_seen += len(token_ids)
        token_buffer.extend(token_ids)
        if eos_id is not None:
            token_buffer.append(eos_id)

        while len(token_buffer) >= CALIB_BLOCK_SIZE and len(blocks) < CALIB_N_BLOCKS:
            block = token_buffer[:CALIB_BLOCK_SIZE]
            token_buffer = token_buffer[CALIB_BLOCK_SIZE:]
            blocks.append(torch.tensor([block], dtype=torch.long))

        if len(blocks) >= CALIB_N_BLOCKS:
            break

    if not blocks:
        raise RuntimeError(
            "No valid calibration blocks were collected. "
            "Try reducing CALIB_BLOCK_SIZE or increasing CALIB_MAX_TEXTS_TO_SCAN."
        )

    print(f"Calibration texts scanned: {n_texts}")
    print(f"Calibration raw tokens seen: {n_tokens_seen}")
    print(f"Calibration token blocks: {len(blocks)} x {CALIB_BLOCK_SIZE}")

    return blocks


@torch.no_grad()
def collect_activation_importance(base_model_dir: str) -> Dict[str, torch.Tensor]:
    """
    Collect average absolute input-channel magnitudes for selected modules.
    For nn.Linear, this produces one saliency value per input channel.
    """
    print("\n========== Collecting AIM activation statistics ==========")
    print(f"Calibration source: {CALIB_SOURCE}")
    print(f"Calibration path/name: {CALIB_PATH_OR_NAME}")
    if CALIB_SOURCE == "hf":
        print(f"Calibration split: {CALIB_SPLIT}")
    print(f"Calibration blocks: {CALIB_N_BLOCKS}")
    print(f"Calibration block size: {CALIB_BLOCK_SIZE}")
    print(f"Calibration device: {CALIB_DEVICE}")
    print(f"Calibration dtype: {CALIB_MODEL_DTYPE}")
    print(f"AIM target mode: {AIM_TARGET_MODE}")

    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        torch_dtype=CALIB_MODEL_DTYPE,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    model.to(CALIB_DEVICE)

    # input_abs_sum[name] stores the accumulated absolute activation per input channel.
    input_abs_sum: Dict[str, torch.Tensor] = {}
    input_token_count: Dict[str, int] = defaultdict(int)

    def stat_input_hook(module, module_inputs, module_outputs, name: str):
        x = module_inputs[0] if isinstance(module_inputs, tuple) else module_inputs
        if not torch.is_tensor(x) or x.numel() == 0:
            return

        # For Linear in a transformer, x is usually [batch, seq, hidden].
        # We flatten all dimensions except the channel dimension.
        if x.ndim == 1:
            x_flat = x.detach().reshape(1, -1)
        else:
            x_flat = x.detach().reshape(-1, x.shape[-1])

        x_abs_sum = x_flat.abs().float().sum(dim=0).cpu()
        n_rows = int(x_flat.shape[0])

        if name not in input_abs_sum:
            input_abs_sum[name] = x_abs_sum
        else:
            input_abs_sum[name] += x_abs_sum
        input_token_count[name] += n_rows

    hooks = []
    collected_names = []
    for name, module in model.named_modules():
        if should_collect_module(name, module):
            collected_names.append(name)
            hooks.append(
                module.register_forward_hook(
                    lambda m, x, y, n=name: stat_input_hook(m, x, y, n)
                )
            )

    print(f"Registered AIM hooks for {len(collected_names)} modules.")

    blocks = build_calib_blocks(tokenizer)
    for idx, input_ids in enumerate(blocks, 1):
        input_ids = input_ids.to(CALIB_DEVICE)
        model(input_ids=input_ids, use_cache=False)
        if idx % 10 == 0 or idx == len(blocks):
            print(f"  Calibration forward [{idx}/{len(blocks)}]")

    for hook in hooks:
        hook.remove()

    input_scale_dict: Dict[str, torch.Tensor] = {}
    for name, summed in input_abs_sum.items():
        count = max(1, input_token_count[name])
        input_scale_dict[name] = summed / count

    model.to("cpu")
    del model
    clear_memory()

    print(f"Collected AIM stats for {len(input_scale_dict)} modules.")
    print("=========================================================")
    return input_scale_dict


def build_relaxation_factor(
    base_importance_1d: torch.Tensor,
    target_shape: torch.Size,
    tensor_name: str,
) -> Optional[torch.Tensor]:
    """
    Convert per-input-channel importance into a broadcastable tensor.

    Linear mode:
        For Linear weights with shape [out_features, in_features], input-channel
        saliency must match the last dimension.

    Official mode:
        Closer to the official repository. It also allows 1D weights such as norm
        weights when the collected activation length matches the tensor length.
    """
    base_importance_1d = base_importance_1d.to(dtype=CALC_DTYPE).abs()
    max_value = torch.max(base_importance_1d)
    if max_value.item() > 0:
        base_importance_1d = base_importance_1d / max_value

    base_importance_1d = nonlinear_scale(base_importance_1d)

    if len(target_shape) == 1:
        if AIM_TARGET_MODE == "official" and base_importance_1d.numel() == target_shape[0]:
            mapped_importance = base_importance_1d
        else:
            return None

    elif len(target_shape) >= 2:
        if base_importance_1d.numel() != target_shape[-1]:
            message = (
                f"Cannot map AIM input-channel importance of shape {(base_importance_1d.numel(),)} "
                f"to tensor {tensor_name} with shape {tuple(target_shape)}. "
                f"Expected importance length to match the last dimension."
            )
            if AIM_STRICT_SHAPE:
                raise ValueError(message)
            print(f"[AIM skip] {message}")
            return None

        view_shape = [1] * len(target_shape)
        view_shape[-1] = base_importance_1d.numel()
        mapped_importance = base_importance_1d.view(*view_shape)

    else:
        return None

    relaxation_factor = 1.0 - mapped_importance * (1.0 - AIM_OMEGA)
    return relaxation_factor.to(dtype=CALC_DTYPE)


def apply_aim_to_delta(
    tensor_name: str,
    merged_delta: torch.Tensor,
    activation_scales: Dict[str, torch.Tensor],
) -> torch.Tensor:
    if not should_apply_aim_to_tensor(tensor_name, activation_scales):
        return merged_delta

    module_name = get_module_name_from_weight_name(tensor_name)
    if module_name is None:
        return merged_delta

    relaxation_factor = build_relaxation_factor(
        activation_scales[module_name],
        merged_delta.shape,
        tensor_name=tensor_name,
    )
    if relaxation_factor is None:
        return merged_delta

    return merged_delta * relaxation_factor


# =========================================================
# AIM post-processing logic
# =========================================================

def process_one_shard(
    base_reader: TensorReader,
    merged_reader: TensorReader,
    shard_name: str,
    out_dir: str,
    activation_scales: Optional[Dict[str, torch.Tensor]],
):
    param_names = base_reader.shard_to_params[shard_name]
    out_tensors = {}

    print(f"\nProcessing shard: {shard_name}")
    print(f"Number of tensors in shard: {len(param_names)}")

    n_aim_applied = 0
    n_float_tensors = 0

    for idx, name in enumerate(param_names, 1):
        if idx % PRINT_EVERY_N_TENSORS == 0 or idx == len(param_names):
            print(f"  [{idx}/{len(param_names)}] {name}")

        base_tensor = base_reader.get_tensor(name)
        merged_tensor = merged_reader.get_tensor(name)

        if base_tensor.shape != merged_tensor.shape:
            raise ValueError(
                f"Shape mismatch on tensor {name}: "
                f"base {tuple(base_tensor.shape)} vs merged {tuple(merged_tensor.shape)}"
            )

        if not is_float_tensor(base_tensor):
            out_tensors[name] = merged_tensor
            continue

        n_float_tensors += 1
        base_calc = base_tensor.to(dtype=CALC_DTYPE)
        merged_calc = merged_tensor.to(dtype=CALC_DTYPE)
        merged_delta = merged_calc - base_calc

        applied = False
        if ENABLE_AIM and activation_scales is not None:
            old_delta = merged_delta
            merged_delta = apply_aim_to_delta(name, merged_delta, activation_scales)
            applied = merged_delta is not old_delta

        if applied:
            n_aim_applied += 1

        out_tensor = base_calc + merged_delta
        out_tensors[name] = out_tensor.to(dtype=merged_tensor.dtype)

        del base_calc
        del merged_calc
        del merged_delta
        del out_tensor
        clear_memory()

    out_path = os.path.join(out_dir, shard_name)
    save_tensor_dict(out_tensors, out_path, base_reader.fmt)

    print(f"AIM applied to {n_aim_applied}/{n_float_tensors} floating tensors in this shard.")

    del out_tensors
    clear_memory()


def aim_postprocess():
    configure_runtime()

    print("========== AIM Post-Processing Start ==========")
    print(f"Base model:   {BASE_MODEL_DIR}")
    print(f"Merged model: {MERGED_MODEL_DIR}")
    print(f"Output dir:   {OUTPUT_DIR}")
    print(f"ENABLE_AIM:   {ENABLE_AIM}")
    if ENABLE_AIM:
        print(f"AIM_OMEGA:    {AIM_OMEGA}")
        print(f"AIM_POWER:    {AIM_NONLINEAR_POWER}")
        print(f"AIM_TARGET_MODE: {AIM_TARGET_MODE}")
        print(f"AIM_APPLY_TO_LM_HEAD: {AIM_APPLY_TO_LM_HEAD}")
        print(f"AIM_SKIP_EMBED: {AIM_SKIP_EMBED}")
        print(f"AIM_SKIP_NORM:  {AIM_SKIP_NORM}")
    print("==============================================")

    prepare_output_dir(OUTPUT_DIR, OVERWRITE_OUTPUT_DIR)

    if COPY_NON_WEIGHT_FILES:
        print("\nCopying non-weight files from base model...")
        copy_non_weight_files(BASE_MODEL_DIR, OUTPUT_DIR)

    activation_scales = None
    if ENABLE_AIM:
        activation_scales = collect_activation_importance(BASE_MODEL_DIR)

    base_reader = TensorReader(BASE_MODEL_DIR)
    merged_reader = TensorReader(MERGED_MODEL_DIR)

    try:
        print("\nValidating parameter spaces...")
        validate_same_param_space(base_reader, merged_reader)
        print("Parameter validation passed.")

        print("\nSaving index file...")
        save_index_like_base(base_reader, OUTPUT_DIR)

        shard_names = list(base_reader.shard_to_params.keys())
        for shard_name in shard_names:
            process_one_shard(
                base_reader=base_reader,
                merged_reader=merged_reader,
                shard_name=shard_name,
                out_dir=OUTPUT_DIR,
                activation_scales=activation_scales,
            )

        cfg = {
            "method": "AIM_postprocess_only",
            "base_model": BASE_MODEL_DIR,
            "merged_model": MERGED_MODEL_DIR,
            "enable_aim": ENABLE_AIM,
            "aim_omega": AIM_OMEGA,
            "aim_nonlinear_power": AIM_NONLINEAR_POWER,
            "aim_target_mode": AIM_TARGET_MODE,
            "aim_apply_to_lm_head": AIM_APPLY_TO_LM_HEAD,
            "aim_skip_embed": AIM_SKIP_EMBED,
            "aim_skip_norm": AIM_SKIP_NORM,
            "aim_strict_shape": AIM_STRICT_SHAPE,
            "calc_dtype": str(CALC_DTYPE),
            "calib_source": CALIB_SOURCE,
            "calib_path_or_name": CALIB_PATH_OR_NAME,
            "calib_split": CALIB_SPLIT,
            "calib_text_field": CALIB_TEXT_FIELD,
            "calib_n_blocks": CALIB_N_BLOCKS,
            "calib_block_size": CALIB_BLOCK_SIZE,
            "calib_seed": CALIB_SEED,
            "calib_max_texts_to_scan": CALIB_MAX_TEXTS_TO_SCAN,
            "calib_use_streaming": CALIB_USE_STREAMING,
            "calib_device": CALIB_DEVICE,
            "calib_model_dtype": str(CALIB_MODEL_DTYPE),
        }
        with open(os.path.join(OUTPUT_DIR, "aim_config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)

        print("\n========== AIM Post-Processing Finished ==========")
        print(f"Saved to:\n{OUTPUT_DIR}")

    finally:
        base_reader.close()
        merged_reader.close()
        clear_memory()


if __name__ == "__main__":
    aim_postprocess()
