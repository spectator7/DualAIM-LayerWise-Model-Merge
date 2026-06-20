import os
import gc
import json
import time
import shutil
import hashlib
from typing import Dict, Iterable, List, Optional

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


# =========================================================
# User config: only edit this section
# =========================================================

BASE_MODEL_DIR = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B"

EXPERT_MODEL_DIRS = [
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Math-1.5B",
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B-Instruct",
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Coder-1.5B",
]

OUTPUT_DIR = r"D:\毕业设计\AIM\models\DARE_TA_AIM_0.1\Qwen2.5-1.5B-DARE-TA-AIM-math-instruct-coder"

# Task Arithmetic weights, one per expert.
# merged = base + sum_i weight_i * delta_i
EXPERT_WEIGHTS = [0.1, 0.1, 0.1]

# -------------------------
# DARE config
# -------------------------
ENABLE_DARE = True
DARE_DROP_RATE = 0.05
DARE_RESCALE = True
DARE_SEED = 42

# -------------------------
# AIM config
# -------------------------
ENABLE_AIM = True
AIM_OMEGA = 0.40                 # Official README recommends about 0.2 ~ 0.6
AIM_NONLINEAR_POWER = 1.0        # 1.0 means identity scaling
AIM_SKIP_EMBED = True            # Match official code path: do not relax embeddings
AIM_STRICT_SHAPE = False         # If False, silently skip tensors whose broadcast mapping is unclear

# -------------------------
# Calibration data config for AIM
# -------------------------
CALIB_SOURCE = "hf"             # "hf", "local_jsonl", "local_txt"
CALIB_PATH_OR_NAME = "mit-han-lab/pile-val-backup"
CALIB_SPLIT = "validation"
CALIB_TEXT_FIELD = "text"
CALIB_N_SAMPLES = 256
CALIB_BLOCK_SIZE = 512
CALIB_SEED = 42
CALIB_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CALIB_MODEL_DTYPE = "bf16" if torch.cuda.is_available() else "fp32"

# -------------------------
# Runtime / dtype config
# -------------------------
# Expert/base load dtype. Lower dtype saves RAM.
LOAD_DTYPE = "bf16"   # choices: fp32 / fp16 / bf16

# Final save dtype.
SAVE_DTYPE = "bf16"   # choices: fp32 / fp16 / bf16

# Merge accumulator dtype.
# To avoid repeated quantization during multi-expert merge, keep accumulator in fp32.
CALC_DTYPE = torch.float32

# Limit CPU pressure
MAX_CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))
MAX_INTEROP_THREADS = 1

# Save / copy
SAFE_SERIALIZATION = True
MAX_SHARD_SIZE = "2GB"
COPY_TOKENIZER_AND_CONFIG = True

# Output directory behavior
OVERWRITE_OUTPUT_DIR = True

# Progress
PRINT_EVERY_N_PARAMS = 100
PRINT_EVERY_N_CALIB_BLOCKS = 10


# =========================================================
# Helpers
# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def dtype_from_name(name: str):
    name = name.lower()
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def configure_runtime():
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


def prepare_output_dir(path: str, overwrite: bool):
    """
    Prepare output directory before save.

    If overwrite=True:
        remove the old directory first to avoid stale shard files.
    If overwrite=False:
        raise an error when the directory already exists and is non-empty.
    """
    if os.path.isdir(path):
        if os.listdir(path):
            if overwrite:
                print(f"[Output] Removing existing non-empty directory: {path}")
                shutil.rmtree(path)
            else:
                raise FileExistsError(
                    f"Output directory already exists and is not empty:\n{path}\n"
                    "Set OVERWRITE_OUTPUT_DIR = True to clear it automatically."
                )
    os.makedirs(path, exist_ok=True)


def stable_uint32(seed: int, expert_idx: int, tensor_name: str) -> int:
    raw = f"{seed}|{expert_idx}|{tensor_name}".encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def apply_dare_inplace(
    delta: torch.Tensor,
    drop_rate: float,
    rescale: bool,
    seed: int,
    tensor_name: str,
    expert_idx: int,
):
    """
    DARE = Drop And REscale
    Randomly drop entries in delta, and optionally rescale kept entries by 1 / keep_prob.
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


def check_all_configs(base_path: str, expert_paths: List[str]):
    print("Checking configs...")

    base_cfg = AutoConfig.from_pretrained(base_path, trust_remote_code=True)
    expert_cfgs = [AutoConfig.from_pretrained(p, trust_remote_code=True) for p in expert_paths]

    attrs_to_check = [
        "model_type",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    ]

    for attr in attrs_to_check:
        base_val = getattr(base_cfg, attr, None)
        for i, cfg in enumerate(expert_cfgs):
            expert_val = getattr(cfg, attr, None)
            if base_val != expert_val:
                raise ValueError(
                    f"Config mismatch on '{attr}' between base and expert #{i}.\n"
                    f"base={base_val}, expert={expert_val}, path={expert_paths[i]}"
                )

    print("Config check passed.")


def load_model_cpu(model_path: str, load_dtype: torch.dtype):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=load_dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    return model


def check_state_dict_compatibility(base_sd, other_sd, other_name):
    """
    Check:
    1. key set consistency
    2. tensor shape consistency
    """
    base_keys = set(base_sd.keys())
    other_keys = set(other_sd.keys())

    if base_keys != other_keys:
        missing = sorted(base_keys - other_keys)[:20]
        extra = sorted(other_keys - base_keys)[:20]
        raise ValueError(
            f"State dict keys mismatch with {other_name}.\n"
            f"Missing in {other_name}: {missing}\n"
            f"Extra in {other_name}: {extra}"
        )

    shape_mismatches = []
    for k in base_sd.keys():
        if base_sd[k].shape != other_sd[k].shape:
            shape_mismatches.append(
                f"{k}: base{tuple(base_sd[k].shape)} vs other{tuple(other_sd[k].shape)}"
            )
            if len(shape_mismatches) >= 20:
                break

    if shape_mismatches:
        raise ValueError(
            f"State dict shape mismatch with {other_name}.\n" +
            "\n".join(shape_mismatches)
        )


def copy_extra_files(src_dir: str, dst_dir: str):
    """
    Copy tokenizer/config files that are not model weights.
    """
    ensure_dir(dst_dir)

    skip_names = {
        "pytorch_model.bin",
        "model.safetensors",
        "pytorch_model.bin.index.json",
        "model.safetensors.index.json",
    }

    for name in os.listdir(src_dir):
        src_path = os.path.join(src_dir, name)
        dst_path = os.path.join(dst_dir, name)

        if os.path.isdir(src_path):
            continue
        if name in skip_names:
            continue
        if name.endswith(".bin") or name.endswith(".safetensors"):
            continue

        shutil.copy2(src_path, dst_path)


# =========================================================
# AIM helpers
# =========================================================

def iter_local_texts_jsonl(path: str, text_field: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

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
        yield from iter_local_texts_jsonl(CALIB_PATH_OR_NAME, CALIB_TEXT_FIELD)
    elif CALIB_SOURCE == "local_txt":
        yield from iter_local_texts_txt(CALIB_PATH_OR_NAME)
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
    print(f"Calibration token blocks:    {n_split}")

    return [
        cat_samples[:, i * CALIB_BLOCK_SIZE:(i + 1) * CALIB_BLOCK_SIZE]
        for i in range(n_split)
    ]


def collect_activation_importance(model, tokenizer) -> Dict[str, torch.Tensor]:
    """
    Collect average input-channel magnitudes for each module with a weight.
    This follows the official AIM idea: use the base model activations on a
    task-agnostic calibration set.
    """
    print("\n========== Collecting AIM activation statistics ==========")
    print(f"Calibration source:      {CALIB_SOURCE}")
    print(f"Calibration path/name:   {CALIB_PATH_OR_NAME}")
    if CALIB_SOURCE == "hf":
        print(f"Calibration split:       {CALIB_SPLIT}")
    print(f"Calibration device:      {CALIB_DEVICE}")
    print(f"Calibration model dtype: {CALIB_MODEL_DTYPE}")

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

    target_device = CALIB_DEVICE
    model.to(target_device)
    blocks = build_calib_blocks(tokenizer)

    with torch.inference_mode():
        for idx, input_ids in enumerate(blocks, 1):
            input_ids = input_ids.to(target_device)
            model(input_ids=input_ids, use_cache=False)
            if idx % PRINT_EVERY_N_CALIB_BLOCKS == 0 or idx == len(blocks):
                print(f"  Calibration forward [{idx}/{len(blocks)}]")

    for hook in hooks:
        hook.remove()

    model.to("cpu")
    clear_memory()

    print(f"Collected AIM stats for {len(input_scale_dict)} modules.")
    print("=========================================================")
    return input_scale_dict


def nonlinear_scale(x: torch.Tensor) -> torch.Tensor:
    if AIM_NONLINEAR_POWER == 1.0:
        return x
    return x.pow(AIM_NONLINEAR_POWER)


def build_relaxation_factor(base_importance_1d: torch.Tensor, target_shape: torch.Size) -> Optional[torch.Tensor]:
    """
    Map a 1D activation importance vector to the parameter shape.
    For linear layers this usually maps to the last dimension (input channels).
    For LayerNorm it maps directly to the 1D weight.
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


def apply_aim_relaxation_inplace(merged_model, base_model, activation_scales: Dict[str, torch.Tensor]):
    """
    Apply AIM after the original merge is complete.
    This mirrors the official performAIM.py logic:
        total_delta = merged - base
        relaxed_delta = total_delta * relaxation_factor
        final = base + relaxed_delta
    """
    if not ENABLE_AIM:
        return

    print("\nApplying AIM relaxation to merged model ...")

    base_module_dict = {
        name: mod for name, mod in base_model.named_modules()
        if hasattr(mod, "weight")
    }
    merged_module_dict = {
        name: mod for name, mod in merged_model.named_modules()
        if hasattr(mod, "weight")
    }

    names = list(merged_module_dict.keys())
    total = len(names)

    with torch.inference_mode():
        for idx, name in enumerate(names, 1):
            if idx % PRINT_EVERY_N_PARAMS == 0 or idx == total:
                print(f"  [AIM {idx}/{total}] {name}")

            merged_mod = merged_module_dict[name]
            base_mod = base_module_dict.get(name, None)
            if base_mod is None:
                continue

            if AIM_SKIP_EMBED and "embed" in name.lower():
                continue

            if name not in activation_scales:
                continue

            merged_weight = merged_mod.weight.data
            base_weight = base_mod.weight.data

            if not torch.is_floating_point(merged_weight):
                continue

            relaxation_factor = build_relaxation_factor(activation_scales[name], merged_weight.shape)
            if relaxation_factor is None:
                continue

            total_delta = merged_weight.to(CALC_DTYPE) - base_weight.to(CALC_DTYPE)
            delta_final = total_delta * relaxation_factor
            final_weight = base_weight.to(CALC_DTYPE) + delta_final
            merged_mod.weight.data = final_weight.to(merged_weight.dtype)

    clear_memory()


# =========================================================
# Merge core
# =========================================================

@torch.no_grad()
def add_task_vector_with_optional_dare_inplace(
    merged_sd,
    base_sd,
    other_sd,
    weight: float,
    other_name: str,
    expert_idx: int,
):
    """
    Task Arithmetic:
        merged += weight * (other - base)

    If ENABLE_DARE:
        delta = other - base
        delta <- DARE(delta)
        merged += weight * delta

    Important:
    merged_sd is the fp32 accumulator state dict of merged_model.
    We do NOT cast merged weights back to bf16 after each expert.
    """
    print(f"Applying expert #{expert_idx}: {other_name} with weight={weight} ...")

    keys = list(merged_sd.keys())
    total = len(keys)

    for idx, k in enumerate(keys, 1):
        if idx % PRINT_EVERY_N_PARAMS == 0 or idx == total:
            print(f"  [{idx}/{total}] {k}")

        merged_tensor = merged_sd[k]
        base_tensor = base_sd[k]
        other_tensor = other_sd[k]

        if not torch.is_floating_point(merged_tensor):
            continue

        other_fp = other_tensor.detach().cpu().to(CALC_DTYPE)
        base_fp = base_tensor.detach().cpu().to(CALC_DTYPE)

        delta = other_fp
        delta.sub_(base_fp)

        if ENABLE_DARE:
            apply_dare_inplace(
                delta=delta,
                drop_rate=DARE_DROP_RATE,
                rescale=DARE_RESCALE,
                seed=DARE_SEED,
                tensor_name=k,
                expert_idx=expert_idx,
            )

        merged_tensor.add_(delta, alpha=weight)

        del other_fp, base_fp, delta


@torch.no_grad()
def cast_model_floating_tensors_inplace(model, target_dtype: torch.dtype):
    """
    Cast model floating-point parameters/buffers in place before save.
    This avoids creating another full save container model in memory.
    """
    print(f"Casting merged model in place to save dtype: {target_dtype}")

    param_items = list(model.named_parameters(recurse=True))
    total_params = len(param_items)
    for idx, (_, param) in enumerate(param_items, 1):
        if idx % PRINT_EVERY_N_PARAMS == 0 or idx == total_params:
            print(f"  [param cast {idx}/{total_params}]")
        if torch.is_floating_point(param.data) and param.data.dtype != target_dtype:
            param.data = param.data.to(target_dtype)

    buffer_items = list(model.named_buffers(recurse=True))
    total_buffers = len(buffer_items)
    for idx, (_, buf) in enumerate(buffer_items, 1):
        if idx % PRINT_EVERY_N_PARAMS == 0 or idx == total_buffers:
            print(f"  [buffer cast {idx}/{total_buffers}]")
        if torch.is_floating_point(buf.data) and buf.data.dtype != target_dtype:
            buf.data = buf.data.to(target_dtype)

    clear_memory()


# =========================================================
# Main
# =========================================================

def main():
    configure_runtime()

    if len(EXPERT_MODEL_DIRS) == 0:
        raise ValueError("EXPERT_MODEL_DIRS is empty.")

    if len(EXPERT_MODEL_DIRS) != len(EXPERT_WEIGHTS):
        raise ValueError(
            "Length of EXPERT_MODEL_DIRS must equal length of EXPERT_WEIGHTS.\n"
            f"Got {len(EXPERT_MODEL_DIRS)} experts, but {len(EXPERT_WEIGHTS)} weights."
        )

    load_dtype = dtype_from_name(LOAD_DTYPE)
    save_dtype = dtype_from_name(SAVE_DTYPE)
    calib_model_dtype = dtype_from_name(CALIB_MODEL_DTYPE)

    print("========== DARE + Task Arithmetic + AIM Merge ==========")
    print(f"Base model: {BASE_MODEL_DIR}")
    print("Experts:")
    for p, w in zip(EXPERT_MODEL_DIRS, EXPERT_WEIGHTS):
        print(f"  - {p}   weight={w}")
    print(f"Output dir: {OUTPUT_DIR}")

    print("\n[DARE]")
    print(f"  ENABLE_DARE:        {ENABLE_DARE}")
    print(f"  DARE_DROP_RATE:     {DARE_DROP_RATE}")
    print(f"  DARE_RESCALE:       {DARE_RESCALE}")
    print(f"  DARE_SEED:          {DARE_SEED}")

    print("\n[AIM]")
    print(f"  ENABLE_AIM:         {ENABLE_AIM}")
    print(f"  AIM_OMEGA:          {AIM_OMEGA}")
    print(f"  AIM_POWER:          {AIM_NONLINEAR_POWER}")
    print(f"  AIM_SKIP_EMBED:     {AIM_SKIP_EMBED}")
    print(f"  CALIB_SOURCE:       {CALIB_SOURCE}")
    print(f"  CALIB_PATH_OR_NAME: {CALIB_PATH_OR_NAME}")

    print("\n[Dtype]")
    print(f"  LOAD_DTYPE:         {LOAD_DTYPE}")
    print(f"  SAVE_DTYPE:         {SAVE_DTYPE}")
    print(f"  CALC_DTYPE:         {CALC_DTYPE}")
    print(f"  CALIB_MODEL_DTYPE:  {CALIB_MODEL_DTYPE}")

    print("\n[Output]")
    print(f"  OVERWRITE_OUTPUT_DIR: {OVERWRITE_OUTPUT_DIR}")
    print("========================================================")

    prepare_output_dir(OUTPUT_DIR, OVERWRITE_OUTPUT_DIR)
    check_all_configs(BASE_MODEL_DIR, EXPERT_MODEL_DIRS)

    start_time = time.time()

    print("\nStep 1/7: loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR, trust_remote_code=True)

    print("Step 2/7: loading base model once (for TA reference + AIM reference) ...")
    base_model = load_model_cpu(BASE_MODEL_DIR, load_dtype)
    base_sd = base_model.state_dict()

    activation_scales = None
    if ENABLE_AIM:
        print("Step 3/7: collecting AIM activation statistics ...")
        # Temporarily cast base model to calibration dtype if needed.
        if load_dtype != calib_model_dtype:
            for _, param in base_model.named_parameters(recurse=True):
                if torch.is_floating_point(param.data):
                    param.data = param.data.to(calib_model_dtype)
            for _, buf in base_model.named_buffers(recurse=True):
                if torch.is_floating_point(buf.data):
                    buf.data = buf.data.to(calib_model_dtype)
            clear_memory()

        activation_scales = collect_activation_importance(base_model, tokenizer)

        # Cast back to load dtype for later reference comparisons.
        if load_dtype != calib_model_dtype:
            for _, param in base_model.named_parameters(recurse=True):
                if torch.is_floating_point(param.data):
                    param.data = param.data.to(load_dtype)
            for _, buf in base_model.named_buffers(recurse=True):
                if torch.is_floating_point(buf.data):
                    buf.data = buf.data.to(load_dtype)
            clear_memory()

        base_sd = base_model.state_dict()
    else:
        print("Step 3/7: AIM disabled, skipping calibration.")

    print("Step 4/7: loading merged accumulator model in fp32 ...")
    merged_model = load_model_cpu(BASE_MODEL_DIR, CALC_DTYPE)
    merged_sd = merged_model.state_dict()
    check_state_dict_compatibility(base_sd, merged_sd, "merged_accumulator")

    print("Step 5/7: loading expert models one-by-one and merging ...")
    merge_start = time.time()
    for expert_idx, (expert_path, weight) in enumerate(zip(EXPERT_MODEL_DIRS, EXPERT_WEIGHTS)):
        print(f"\n[Expert {expert_idx}] loading expert model ...")
        expert_model = load_model_cpu(expert_path, load_dtype)
        expert_sd = expert_model.state_dict()

        check_state_dict_compatibility(base_sd, expert_sd, f"expert_{expert_idx}")
        check_state_dict_compatibility(merged_sd, expert_sd, f"expert_{expert_idx}")

        add_task_vector_with_optional_dare_inplace(
            merged_sd=merged_sd,
            base_sd=base_sd,
            other_sd=expert_sd,
            weight=weight,
            other_name=expert_path,
            expert_idx=expert_idx,
        )

        del expert_model, expert_sd
        clear_memory()

    merge_time = time.time() - merge_start
    print(f"\nTask arithmetic merge finished in {merge_time / 60:.2f} min")

    if ENABLE_AIM and activation_scales is not None:
        print("Step 6/7: applying AIM to merged model ...")
        apply_aim_relaxation_inplace(merged_model, base_model, activation_scales)
    else:
        print("Step 6/7: AIM disabled, skipping relaxation.")

    print("Step 7/7: casting, saving model, tokenizer, and metadata ...")
    cast_model_floating_tensors_inplace(merged_model, save_dtype)

    merged_model.save_pretrained(
        OUTPUT_DIR,
        safe_serialization=SAFE_SERIALIZATION,
        max_shard_size=MAX_SHARD_SIZE,
    )

    if COPY_TOKENIZER_AND_CONFIG:
        tokenizer.save_pretrained(OUTPUT_DIR)
        copy_extra_files(BASE_MODEL_DIR, OUTPUT_DIR)

    merge_cfg = {
        "method": "DARE+TaskArithmetic+AIM_low_ram",
        "base_model": BASE_MODEL_DIR,
        "expert_models": EXPERT_MODEL_DIRS,
        "expert_weights": EXPERT_WEIGHTS,
        "enable_dare": ENABLE_DARE,
        "dare_drop_rate": DARE_DROP_RATE,
        "dare_rescale": DARE_RESCALE,
        "dare_seed": DARE_SEED,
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
        "calib_model_dtype": CALIB_MODEL_DTYPE,
        "load_dtype": LOAD_DTYPE,
        "save_dtype": SAVE_DTYPE,
        "calc_dtype": str(CALC_DTYPE),
        "overwrite_output_dir": OVERWRITE_OUTPUT_DIR,
    }
    with open(os.path.join(OUTPUT_DIR, "merge_config.json"), "w", encoding="utf-8") as f:
        json.dump(merge_cfg, f, ensure_ascii=False, indent=2)

    total_time = time.time() - start_time
    print(f"\nDone. Merged model saved to:\n{OUTPUT_DIR}")
    print(f"Total elapsed time: {total_time / 60:.2f} min")

    del merged_sd, merged_model, base_sd, base_model, tokenizer, activation_scales
    clear_memory()


if __name__ == "__main__":
    main()
