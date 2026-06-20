import os
import gc
import json
import time
import shutil
import hashlib
from typing import List

import torch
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

OUTPUT_DIR = r"D:\毕业设计\AIM\models\DARE_TA_0.1\Qwen2.5-1.5B-DARE-TA-math-instruct-coder"

# Task arithmetic weights, one per expert
EXPERT_WEIGHTS = [0.1, 0.1, 0.1]

# -------------------------
# DARE config
# -------------------------
ENABLE_DARE = True
DARE_DROP_RATE = 0.05
DARE_RESCALE = True
DARE_SEED = 42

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


# =========================================================
# Helpers
# =========================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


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

        # merged_tensor is already fp32 accumulator.
        # Only current tensors are temporarily converted to fp32.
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

    # Parameters
    param_items = list(model.named_parameters(recurse=True))
    total_params = len(param_items)
    for idx, (_, param) in enumerate(param_items, 1):
        if idx % PRINT_EVERY_N_PARAMS == 0 or idx == total_params:
            print(f"  [param cast {idx}/{total_params}]")
        if torch.is_floating_point(param.data) and param.data.dtype != target_dtype:
            param.data = param.data.to(target_dtype)

    # Buffers
    buffer_items = list(model.named_buffers(recurse=True))
    total_buffers = len(buffer_items)
    for idx, (_, buf) in enumerate(buffer_items, 1):
        if idx % PRINT_EVERY_N_PARAMS == 0 or idx == total_buffers:
            print(f"  [buffer cast {idx}/{total_buffers}]")
        if torch.is_floating_point(buf.data) and buf.data.dtype != target_dtype:
            buf.data = buf.data.to(target_dtype)

    gc.collect()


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

    print("========== Task Arithmetic + DARE Merge (Low RAM) ==========")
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

    print("\n[Dtype]")
    print(f"  LOAD_DTYPE:         {LOAD_DTYPE}")
    print(f"  SAVE_DTYPE:         {SAVE_DTYPE}")
    print(f"  CALC_DTYPE:         {CALC_DTYPE}")

    print("\n[Output]")
    print(f"  OVERWRITE_OUTPUT_DIR: {OVERWRITE_OUTPUT_DIR}")
    print("============================================================")

    # Step 0: prepare output dir
    prepare_output_dir(OUTPUT_DIR, OVERWRITE_OUTPUT_DIR)

    # Step 1: config check
    check_all_configs(BASE_MODEL_DIR, EXPERT_MODEL_DIRS)

    # Step 2: load merged accumulator model in fp32
    print("\nStep 1/5: loading merged accumulator model in fp32 ...")
    merged_model = load_model_cpu(BASE_MODEL_DIR, CALC_DTYPE)
    merged_sd = merged_model.state_dict()

    # Step 3: loop over experts
    print("\nStep 2/5: loading base/expert models one-by-one and merging ...")
    merge_start = time.time()

    for expert_idx, (expert_path, weight) in enumerate(zip(EXPERT_MODEL_DIRS, EXPERT_WEIGHTS)):
        print(f"\n[Expert {expert_idx}] loading base model ...")
        base_model = load_model_cpu(BASE_MODEL_DIR, load_dtype)
        base_sd = base_model.state_dict()

        print(f"[Expert {expert_idx}] loading expert model ...")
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

        del base_model, base_sd, expert_model, expert_sd
        gc.collect()

    merge_time = time.time() - merge_start
    print(f"\nMerge finished in {merge_time / 60:.2f} min")

    # Step 4: cast merged model once before save
    print("\nStep 3/5: casting merged accumulator to final save dtype ...")
    cast_model_floating_tensors_inplace(merged_model, save_dtype)

    # Step 5: save
    print("Step 4/5: saving merged model ...")
    merged_model.save_pretrained(
        OUTPUT_DIR,
        safe_serialization=SAFE_SERIALIZATION,
        max_shard_size=MAX_SHARD_SIZE,
    )

    # Step 6: tokenizer/config
    print("Step 5/5: saving tokenizer and metadata ...")
    if COPY_TOKENIZER_AND_CONFIG:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR, trust_remote_code=True)
        tokenizer.save_pretrained(OUTPUT_DIR)
        copy_extra_files(BASE_MODEL_DIR, OUTPUT_DIR)

    merge_cfg = {
        "method": "TaskArithmetic+DARE_low_ram",
        "base_model": BASE_MODEL_DIR,
        "expert_models": EXPERT_MODEL_DIRS,
        "expert_weights": EXPERT_WEIGHTS,
        "enable_dare": ENABLE_DARE,
        "dare_drop_rate": DARE_DROP_RATE,
        "dare_rescale": DARE_RESCALE,
        "dare_seed": DARE_SEED,
        "load_dtype": LOAD_DTYPE,
        "save_dtype": SAVE_DTYPE,
        "calc_dtype": str(CALC_DTYPE),
        "overwrite_output_dir": OVERWRITE_OUTPUT_DIR,
    }
    with open(os.path.join(OUTPUT_DIR, "merge_config.json"), "w", encoding="utf-8") as f:
        json.dump(merge_cfg, f, ensure_ascii=False, indent=2)

    del merged_sd, merged_model
    gc.collect()

    print(f"\nDone. Merged model saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()