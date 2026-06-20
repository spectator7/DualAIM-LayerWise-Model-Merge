import os
import gc
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoConfig, CLIPModel, CLIPVisionModel, CLIPProcessor


# =========================================================
# User config
# =========================================================

# ---------------------------------------------------------
# Input models
# ---------------------------------------------------------
# Full CLIP base model.
# This model provides:
#   1. processor / tokenizer files
#   2. text encoder
#   3. text_projection / visual_projection / logit_scale
#   4. base vision encoder if BASE_VISION_MODEL_DIR is None
BASE_FULL_CLIP_DIR = r"/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32"

# Optional base vision-only model.
# If None, the script will extract vision_model from BASE_FULL_CLIP_DIR.
# If you already saved base vision model, you can set it like:
# BASE_VISION_MODEL_DIR = r"/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32_base_vision"
BASE_VISION_MODEL_DIR = None

# Merged model.
# Recommended: use the vision_only output from your TA / TIES / DARE merge.
# Example:
#   /root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.3/vision_only
# It can also be a full_clip directory, but vision_only is cleaner.
MERGED_MODEL_DIRS = {
    "ta_alpha0.5": r"/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.5/vision_only",
}

# Output directory.
# The script will save:
#   OUTPUT_DIR/vision_only
#   OUTPUT_DIR/full_clip
#   OUTPUT_DIR/activation_scales.pt
#   OUTPUT_DIR/aim_clip_config.json
OUTPUT_ROOT = r"/root/autodl-tmp/models/clip_aim_outputs"

# If True, OUTPUT_DIR will be deleted before writing.
OVERWRITE_OUTPUT_DIR = True

# Save full CLIP model after AIM.
# If False, only save vision_only model.
SAVE_FULL_CLIP = True

# Save format
SAFE_SERIALIZATION = True


# ---------------------------------------------------------
# AIM config
# ---------------------------------------------------------
ENABLE_AIM = True

# AIM omega.
# Smaller omega means stronger relaxation on important activation channels.
# Common values to try: 0.2, 0.4, 0.6, 0.8
AIM_OMEGA = 0.60

# Nonlinear power applied to normalized activation saliency.
# 1.0 means no extra nonlinear transformation.
AIM_NONLINEAR_POWER = 1.0

# First version: only apply AIM to Linear weights in CLIP vision encoder.
# This is more stable than touching norm / embedding.
AIM_TARGET_MODE = "linear"

AIM_SKIP_EMBED = True
AIM_SKIP_NORM = True
AIM_STRICT_SHAPE = False


# ---------------------------------------------------------
# Runtime
# ---------------------------------------------------------
CALC_DTYPE = torch.float32
MAX_CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))
MAX_INTEROP_THREADS = 1
PRINT_EVERY_N_TENSORS = 50


# ---------------------------------------------------------
# Calibration data config
# ---------------------------------------------------------
# For CLIP AIM, calibration data should be images, not text.
# Recommended first setting:
#   use the same tasks as your merge target: eurosat + gtsrb + dtd
CALIB_TASKS = ["eurosat", "gtsrb", "dtd"]

# Number of calibration images per task.
# Quick test: 64 or 128
# Formal run: 256 / 512 / 1024
CALIB_IMAGES_PER_TASK = 256

CALIB_BATCH_SIZE = 32
CALIB_SEED = 42

CALIB_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CALIB_MODEL_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

CALIB_NUM_WORKERS = 4


# =========================================================
# Dataset registry
# =========================================================

TASK_REGISTRY = {
    "sun397": "tanganke/sun397",
    "stanford_cars": "tanganke/stanford_cars",
    "resisc45": "tanganke/resisc45",
    "eurosat": "tanganke/eurosat",
    "svhn": "tanganke/svhn",
    "gtsrb": "tanganke/gtsrb",
    "mnist": "tanganke/mnist",
    "dtd": "tanganke/dtd",
}


# =========================================================
# Utilities
# =========================================================

def configure_runtime():
    torch.set_grad_enabled(False)
    torch.set_num_threads(MAX_CPU_THREADS)

    try:
        torch.set_num_interop_threads(MAX_INTEROP_THREADS)
    except Exception:
        pass


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def is_float_tensor(t: torch.Tensor) -> bool:
    return torch.is_floating_point(t)


def pick_calib_split(dataset_dict) -> str:
    """Prefer train split for calibration."""
    for split in ["train", "validation", "val", "test"]:
        if split in dataset_dict:
            return split

    return list(dataset_dict.keys())[0]


def find_image_column(dataset) -> str:
    """Infer image column name."""
    for col in ["image", "img", "pixel_values"]:
        if col in dataset.column_names:
            return col

    raise RuntimeError(f"Cannot find image column. Columns: {dataset.column_names}")


def collate_calib_images(batch, image_col: str):
    images = [item[image_col] for item in batch]
    return images


def add_vision_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Convert full_clip.vision_model state dict keys to CLIPVisionModel keys.
    """
    out = {}

    for key, value in state_dict.items():
        if key.startswith("vision_model."):
            out[key] = value
        else:
            out[f"vision_model.{key}"] = value

    return out


def strip_vision_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Convert CLIPVisionModel state dict keys to full_clip.vision_model keys.
    """
    out = {}

    for key, value in state_dict.items():
        if not key.startswith("vision_model."):
            raise ValueError(f"Unexpected key without vision_model prefix: {key}")

        out[key[len("vision_model."):]] = value

    return out


# =========================================================
# Model loading
# =========================================================

def load_vision_model_from_any(
    model_dir: str,
    dtype: torch.dtype = torch.float32,
) -> Tuple[CLIPVisionModel, object]:
    """
    Load either:
      1. CLIPVisionModel directory
      2. Full CLIPModel directory, then extract its vision_model

    Return:
      CLIPVisionModel, vision_config
    """
    cfg = AutoConfig.from_pretrained(model_dir)
    model_type = getattr(cfg, "model_type", None)

    print("=" * 80)
    print(f"[Load vision model] {model_dir}")
    print(f"[Config class] {type(cfg).__name__}")
    print(f"[Model type]   {model_type}")
    print("=" * 80)

    if model_type == "clip_vision_model":
        vision_model = CLIPVisionModel.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        vision_config = vision_model.config
        vision_config.architectures = ["CLIPVisionModel"]

        return vision_model, vision_config

    if model_type == "clip":
        full_clip = CLIPModel.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        vision_config = full_clip.config.vision_config
        vision_config.architectures = ["CLIPVisionModel"]

        vision_model = CLIPVisionModel(vision_config)

        vision_state = add_vision_prefix(full_clip.vision_model.state_dict())
        missing, unexpected = vision_model.load_state_dict(vision_state, strict=False)

        if missing:
            print("[Warning] Missing keys when extracting vision model:")
            for key in missing[:20]:
                print(f"  - {key}")

        if unexpected:
            print("[Warning] Unexpected keys when extracting vision model:")
            for key in unexpected[:20]:
                print(f"  - {key}")

        if missing or unexpected:
            raise RuntimeError("Failed to extract CLIP vision model cleanly.")

        del full_clip
        clear_memory()

        return vision_model, vision_config

    raise RuntimeError(f"Unsupported model type: {model_type}")


# =========================================================
# AIM target selection
# =========================================================

def should_collect_module(name: str, module: nn.Module) -> bool:
    """
    Decide whether this module should be used for AIM activation statistics.

    First CLIP AIM version:
      - collect only nn.Linear modules
      - skip embeddings
      - skip norms by default
    """
    if not ENABLE_AIM:
        return False

    lower = name.lower()

    if AIM_SKIP_EMBED and "embed" in lower:
        return False

    if AIM_SKIP_NORM and ("norm" in lower or "ln" in lower):
        return False

    if AIM_TARGET_MODE == "linear":
        return isinstance(module, nn.Linear)

    raise ValueError(f"Unsupported AIM_TARGET_MODE for CLIP: {AIM_TARGET_MODE}")


def get_module_name_from_weight_name(tensor_name: str) -> Optional[str]:
    if tensor_name.endswith(".weight"):
        return tensor_name[:-7]

    return None


def should_apply_aim_to_tensor(
    tensor_name: str,
    activation_scales: Dict[str, torch.Tensor],
) -> bool:
    """
    Apply AIM only to weights whose module has collected activation statistics.
    """
    if not ENABLE_AIM:
        return False

    if not tensor_name.endswith(".weight"):
        return False

    lower = tensor_name.lower()

    if AIM_SKIP_EMBED and "embed" in lower:
        return False

    if AIM_SKIP_NORM and ("norm" in lower or "ln" in lower):
        return False

    module_name = get_module_name_from_weight_name(tensor_name)

    if module_name is None:
        return False

    return module_name in activation_scales


# =========================================================
# Calibration image loading
# =========================================================

def build_calib_loader_for_task(
    task_name: str,
    n_images: int,
    batch_size: int,
    seed: int,
    num_workers: int,
):
    """
    Build a calibration dataloader for one image classification task.
    """
    if task_name not in TASK_REGISTRY:
        raise ValueError(
            f"Unknown task: {task_name}. Available: {list(TASK_REGISTRY.keys())}"
        )

    hf_name = TASK_REGISTRY[task_name]

    print("")
    print("=" * 80)
    print(f"[Calibration dataset] task={task_name}, hf={hf_name}")
    print("=" * 80)

    dataset_dict = load_dataset(hf_name)
    split = pick_calib_split(dataset_dict)
    dataset = dataset_dict[split]

    image_col = find_image_column(dataset)

    if n_images is not None and n_images > 0:
        n = min(n_images, len(dataset))
        dataset = dataset.shuffle(seed=seed).select(range(n))
    else:
        dataset = dataset.shuffle(seed=seed)

    print(f"[Split]       {split}")
    print(f"[Image col]   {image_col}")
    print(f"[Num images]  {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_calib_images(batch, image_col),
    )

    return loader


# =========================================================
# AIM activation collection
# =========================================================

@torch.no_grad()
def collect_activation_importance(
    base_vision_model: CLIPVisionModel,
    processor: CLIPProcessor,
) -> Dict[str, torch.Tensor]:
    """
    Collect average absolute input-channel activation magnitude.

    For each Linear layer:
      input shape usually [batch, tokens, hidden]
      saliency shape becomes [hidden]
    """
    print("")
    print("=" * 80)
    print("[AIM] Collecting activation statistics")
    print(f"Calibration tasks      : {CALIB_TASKS}")
    print(f"Images per task        : {CALIB_IMAGES_PER_TASK}")
    print(f"Calibration batch size : {CALIB_BATCH_SIZE}")
    print(f"Calibration device     : {CALIB_DEVICE}")
    print(f"Calibration dtype      : {CALIB_MODEL_DTYPE}")
    print(f"AIM target mode        : {AIM_TARGET_MODE}")
    print("=" * 80)

    base_vision_model.eval()
    base_vision_model.to(device=CALIB_DEVICE, dtype=CALIB_MODEL_DTYPE)

    input_abs_sum: Dict[str, torch.Tensor] = {}
    input_count: Dict[str, int] = defaultdict(int)

    def stat_input_hook(module, module_inputs, module_outputs, name: str):
        x = module_inputs[0] if isinstance(module_inputs, tuple) else module_inputs

        if not torch.is_tensor(x) or x.numel() == 0:
            return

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

        input_count[name] += n_rows

    hooks = []
    collected_names = []

    for name, module in base_vision_model.named_modules():
        if should_collect_module(name, module):
            collected_names.append(name)
            hooks.append(
                module.register_forward_hook(
                    lambda m, x, y, n=name: stat_input_hook(m, x, y, n)
                )
            )

    print(f"[AIM] Registered hooks for {len(collected_names)} modules.")
    for name in collected_names[:12]:
        print(f"  - {name}")
    if len(collected_names) > 12:
        print("  ...")

    total_batches = 0

    for task_idx, task_name in enumerate(CALIB_TASKS):
        loader = build_calib_loader_for_task(
            task_name=task_name,
            n_images=CALIB_IMAGES_PER_TASK,
            batch_size=CALIB_BATCH_SIZE,
            seed=CALIB_SEED + task_idx,
            num_workers=CALIB_NUM_WORKERS,
        )

        for batch_idx, images in enumerate(loader, start=1):
            inputs = processor(
                images=images,
                return_tensors="pt",
                padding=True,
            )

            pixel_values = inputs["pixel_values"].to(
                device=CALIB_DEVICE,
                dtype=CALIB_MODEL_DTYPE,
            )

            base_vision_model(pixel_values=pixel_values, return_dict=True)

            total_batches += 1

            if batch_idx % 10 == 0:
                print(f"[AIM] task={task_name}, batch={batch_idx}")

            del pixel_values
            clear_memory()

    for hook in hooks:
        hook.remove()

    activation_scales: Dict[str, torch.Tensor] = {}

    for name, summed in input_abs_sum.items():
        count = max(1, input_count[name])
        activation_scales[name] = summed / count

    base_vision_model.to("cpu")
    clear_memory()

    print("")
    print("=" * 80)
    print(f"[AIM] Total calibration batches: {total_batches}")
    print(f"[AIM] Collected activation stats for {len(activation_scales)} modules.")
    print("=" * 80)

    return activation_scales


# =========================================================
# AIM delta processing
# =========================================================

def nonlinear_scale(x: torch.Tensor) -> torch.Tensor:
    if AIM_NONLINEAR_POWER == 1.0:
        return x

    return x.clamp(min=0.0).pow(AIM_NONLINEAR_POWER)


def build_relaxation_factor(
    base_importance_1d: torch.Tensor,
    target_shape: torch.Size,
    tensor_name: str,
) -> Optional[torch.Tensor]:
    """
    Map per-input-channel importance to a broadcastable factor.

    For Linear weight:
      weight shape = [out_features, in_features]
      importance shape = [in_features]
      relaxation factor shape = [1, in_features]
    """
    importance = base_importance_1d.to(dtype=CALC_DTYPE).abs()

    max_value = torch.max(importance)

    if max_value.item() > 0:
        importance = importance / max_value

    importance = nonlinear_scale(importance)

    if len(target_shape) < 2:
        return None

    if importance.numel() != target_shape[-1]:
        message = (
            f"Cannot map AIM importance length {importance.numel()} "
            f"to tensor {tensor_name} with shape {tuple(target_shape)}. "
            f"Expected importance length to match last dimension."
        )

        if AIM_STRICT_SHAPE:
            raise ValueError(message)

        print(f"[AIM skip] {message}")
        return None

    view_shape = [1] * len(target_shape)
    view_shape[-1] = importance.numel()

    mapped_importance = importance.view(*view_shape)

    relaxation_factor = 1.0 - mapped_importance * (1.0 - AIM_OMEGA)

    return relaxation_factor.to(dtype=CALC_DTYPE)


def apply_aim_to_state_dict(
    base_state: Dict[str, torch.Tensor],
    merged_state: Dict[str, torch.Tensor],
    activation_scales: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """
    Apply AIM to merged_delta = merged - base.

    Output:
      aim_state = base + AIM_adjusted_delta
    """
    base_keys = set(base_state.keys())
    merged_keys = set(merged_state.keys())

    if base_keys != merged_keys:
        missing = sorted(base_keys - merged_keys)
        extra = sorted(merged_keys - base_keys)

        raise RuntimeError(
            "Base and merged vision models have different parameter keys.\n"
            f"Missing in merged: {missing[:20]}\n"
            f"Extra in merged: {extra[:20]}"
        )

    aim_state: Dict[str, torch.Tensor] = {}

    n_total = 0
    n_float = 0
    n_applied = 0
    n_skipped = 0

    applied_names = []
    skipped_names = []

    print("")
    print("=" * 80)
    print("[AIM] Applying AIM to merged vision state dict")
    print("=" * 80)

    sorted_names = sorted(base_state.keys())

    for idx, name in enumerate(sorted_names, start=1):
        base_tensor = base_state[name].detach().cpu()
        merged_tensor = merged_state[name].detach().cpu()

        n_total += 1

        if base_tensor.shape != merged_tensor.shape:
            raise RuntimeError(
                f"Shape mismatch: {name}, "
                f"base={tuple(base_tensor.shape)}, "
                f"merged={tuple(merged_tensor.shape)}"
            )

        if not is_float_tensor(base_tensor):
            aim_state[name] = merged_tensor.clone()
            continue

        n_float += 1

        if should_apply_aim_to_tensor(name, activation_scales):
            module_name = get_module_name_from_weight_name(name)

            relaxation_factor = build_relaxation_factor(
                base_importance_1d=activation_scales[module_name],
                target_shape=base_tensor.shape,
                tensor_name=name,
            )

            if relaxation_factor is not None:
                base_calc = base_tensor.to(CALC_DTYPE)
                merged_calc = merged_tensor.to(CALC_DTYPE)

                merged_delta = merged_calc - base_calc
                adjusted_delta = merged_delta * relaxation_factor

                out_tensor = base_calc + adjusted_delta

                aim_state[name] = out_tensor.to(dtype=merged_tensor.dtype)

                n_applied += 1
                applied_names.append(name)

                del base_calc
                del merged_calc
                del merged_delta
                del adjusted_delta
                del out_tensor

            else:
                aim_state[name] = merged_tensor.clone()
                n_skipped += 1
                skipped_names.append(name)

        else:
            aim_state[name] = merged_tensor.clone()

        if idx % PRINT_EVERY_N_TENSORS == 0 or idx == len(sorted_names):
            print(f"[AIM] processed {idx}/{len(sorted_names)} tensors")

    stats = {
        "n_total_tensors": n_total,
        "n_float_tensors": n_float,
        "n_aim_applied": n_applied,
        "n_aim_skipped": n_skipped,
        "applied_tensor_names": applied_names,
        "skipped_tensor_names": skipped_names,
    }

    print("")
    print("=" * 80)
    print("[AIM] Apply summary")
    print(f"Total tensors : {n_total}")
    print(f"Float tensors : {n_float}")
    print(f"AIM applied   : {n_applied}")
    print(f"AIM skipped   : {n_skipped}")
    print("=" * 80)

    return aim_state, stats


# =========================================================
# Saving
# =========================================================

def save_vision_only_model(
    aim_state: Dict[str, torch.Tensor],
    vision_config,
    output_dir: str,
):
    print("")
    print("=" * 80)
    print("[Save] AIM vision-only model")
    print(f"[Output] {output_dir}")
    print("=" * 80)

    ensure_dir(output_dir)

    vision_model = CLIPVisionModel(vision_config)

    missing, unexpected = vision_model.load_state_dict(aim_state, strict=False)

    if missing:
        print("[Warning] Missing keys while loading AIM vision model:")
        for key in missing[:20]:
            print(f"  - {key}")

    if unexpected:
        print("[Warning] Unexpected keys while loading AIM vision model:")
        for key in unexpected[:20]:
            print(f"  - {key}")

    if missing or unexpected:
        raise RuntimeError("Failed to load AIM state into CLIPVisionModel cleanly.")

    vision_model.save_pretrained(output_dir, safe_serialization=SAFE_SERIALIZATION)

    print("[Done] Vision-only AIM model saved.")


def save_full_clip_model(
    base_full_clip_dir: str,
    aim_state: Dict[str, torch.Tensor],
    output_dir: str,
):
    print("")
    print("=" * 80)
    print("[Save] Full CLIP model with AIM vision encoder")
    print(f"[Base full CLIP] {base_full_clip_dir}")
    print(f"[Output]         {output_dir}")
    print("=" * 80)

    ensure_dir(output_dir)

    full_clip = CLIPModel.from_pretrained(
        base_full_clip_dir,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    full_clip_vision_state = strip_vision_prefix(aim_state)

    missing, unexpected = full_clip.vision_model.load_state_dict(
        full_clip_vision_state,
        strict=False,
    )

    if missing:
        print("[Warning] Missing keys while loading full CLIP vision_model:")
        for key in missing[:20]:
            print(f"  - {key}")

    if unexpected:
        print("[Warning] Unexpected keys while loading full CLIP vision_model:")
        for key in unexpected[:20]:
            print(f"  - {key}")

    if missing or unexpected:
        raise RuntimeError("Failed to load AIM state into full CLIP vision_model cleanly.")

    full_clip.save_pretrained(output_dir, safe_serialization=SAFE_SERIALIZATION)

    try:
        processor = CLIPProcessor.from_pretrained(base_full_clip_dir)
        processor.save_pretrained(output_dir)
        print("[Done] Processor saved.")
    except Exception as exc:
        print(f"[Warning] Failed to save processor: {exc}")

    print("[Done] Full CLIP AIM model saved.")


def save_metadata(stats: Dict):
    metadata = {
        "method": "AIM_postprocess_for_CLIP_vision",
        "base_full_clip_dir": BASE_FULL_CLIP_DIR,
        "base_vision_model_dir": BASE_VISION_MODEL_DIR,
        "merged_model_dir": MERGED_MODEL_DIR,
        "output_dir": OUTPUT_DIR,
        "save_full_clip": SAVE_FULL_CLIP,
        "enable_aim": ENABLE_AIM,
        "aim_omega": AIM_OMEGA,
        "aim_nonlinear_power": AIM_NONLINEAR_POWER,
        "aim_target_mode": AIM_TARGET_MODE,
        "aim_skip_embed": AIM_SKIP_EMBED,
        "aim_skip_norm": AIM_SKIP_NORM,
        "aim_strict_shape": AIM_STRICT_SHAPE,
        "calc_dtype": str(CALC_DTYPE),
        "calib_tasks": CALIB_TASKS,
        "calib_images_per_task": CALIB_IMAGES_PER_TASK,
        "calib_batch_size": CALIB_BATCH_SIZE,
        "calib_seed": CALIB_SEED,
        "calib_device": CALIB_DEVICE,
        "calib_model_dtype": str(CALIB_MODEL_DTYPE),
        "calib_num_workers": CALIB_NUM_WORKERS,
        "stats": stats,
    }

    path = os.path.join(OUTPUT_DIR, "aim_clip_config.json")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"[Done] AIM metadata saved to: {path}")


# =========================================================
# Main AIM post-processing logic
# =========================================================

def aim_postprocess():
    configure_runtime()

    print("=" * 80)
    print("CLIP Batch AIM Post-Processing Start")
    print("=" * 80)
    print(f"Base full CLIP dir    : {BASE_FULL_CLIP_DIR}")
    print(f"Base vision model dir : {BASE_VISION_MODEL_DIR}")
    print(f"Output root           : {OUTPUT_ROOT}")
    print(f"Models to process     : {list(MERGED_MODEL_DIRS.keys())}")
    print(f"Overwrite output dir  : {OVERWRITE_OUTPUT_DIR}")
    print(f"Save full CLIP        : {SAVE_FULL_CLIP}")
    print(f"ENABLE_AIM            : {ENABLE_AIM}")
    print(f"AIM_OMEGA             : {AIM_OMEGA}")
    print(f"AIM_POWER             : {AIM_NONLINEAR_POWER}")
    print(f"AIM_TARGET_MODE       : {AIM_TARGET_MODE}")
    print(f"AIM_SKIP_EMBED        : {AIM_SKIP_EMBED}")
    print(f"AIM_SKIP_NORM         : {AIM_SKIP_NORM}")
    print("=" * 80)

    ensure_dir(OUTPUT_ROOT)

    # ---------------------------------------------------------
    # Load base vision model once
    # ---------------------------------------------------------
    if BASE_VISION_MODEL_DIR is not None:
        base_vision_source = BASE_VISION_MODEL_DIR
    else:
        base_vision_source = BASE_FULL_CLIP_DIR

    base_vision_model, vision_config = load_vision_model_from_any(
        model_dir=base_vision_source,
        dtype=torch.float32,
    )

    # ---------------------------------------------------------
    # Collect activation statistics once
    # Since AIM calibration only depends on base model + calibration data,
    # all TA alpha models can share the same activation_scales.
    # ---------------------------------------------------------
    processor = CLIPProcessor.from_pretrained(BASE_FULL_CLIP_DIR)

    if ENABLE_AIM:
        activation_scales = collect_activation_importance(
            base_vision_model=base_vision_model,
            processor=processor,
        )
    else:
        activation_scales = {}

    # ---------------------------------------------------------
    # Save base state once
    # ---------------------------------------------------------
    base_vision_model.to("cpu")

    base_state = {
        key: value.detach().cpu().clone()
        for key, value in base_vision_model.state_dict().items()
    }

    del base_vision_model
    clear_memory()

    # ---------------------------------------------------------
    # Process each merged model
    # ---------------------------------------------------------
    for model_name, merged_model_dir in MERGED_MODEL_DIRS.items():
        output_dir = os.path.join(
            OUTPUT_ROOT,
            f"{model_name}_aim_omega{AIM_OMEGA:g}"
        )

        print("")
        print("#" * 80)
        print(f"[Batch AIM] Processing model: {model_name}")
        print(f"[Merged] {merged_model_dir}")
        print(f"[Output] {output_dir}")
        print("#" * 80)

        prepare_output_dir(output_dir, OVERWRITE_OUTPUT_DIR)

        vision_output_dir = os.path.join(output_dir, "vision_only")
        full_clip_output_dir = os.path.join(output_dir, "full_clip")

        # Save shared activation scales for reproducibility.
        torch.save(
            activation_scales,
            os.path.join(output_dir, "activation_scales.pt")
        )

        # Load merged vision state
        merged_vision_model, _ = load_vision_model_from_any(
            model_dir=merged_model_dir,
            dtype=torch.float32,
        )

        merged_state = {
            key: value.detach().cpu().clone()
            for key, value in merged_vision_model.state_dict().items()
        }

        del merged_vision_model
        clear_memory()

        # Apply AIM
        if ENABLE_AIM:
            aim_state, stats = apply_aim_to_state_dict(
                base_state=base_state,
                merged_state=merged_state,
                activation_scales=activation_scales,
            )
        else:
            aim_state = merged_state
            stats = {
                "n_total_tensors": len(merged_state),
                "n_float_tensors": sum(
                    1 for t in merged_state.values() if is_float_tensor(t)
                ),
                "n_aim_applied": 0,
                "n_aim_skipped": 0,
                "applied_tensor_names": [],
                "skipped_tensor_names": [],
            }

        # Save vision-only AIM model
        save_vision_only_model(
            aim_state=aim_state,
            vision_config=vision_config,
            output_dir=vision_output_dir,
        )

        # Save full CLIP AIM model
        if SAVE_FULL_CLIP:
            save_full_clip_model(
                base_full_clip_dir=BASE_FULL_CLIP_DIR,
                aim_state=aim_state,
                output_dir=full_clip_output_dir,
            )

        # Save metadata for each model
        metadata = {
            "method": "AIM_postprocess_for_CLIP_vision_batch",
            "model_name": model_name,
            "base_full_clip_dir": BASE_FULL_CLIP_DIR,
            "base_vision_model_dir": BASE_VISION_MODEL_DIR,
            "merged_model_dir": merged_model_dir,
            "output_dir": output_dir,
            "save_full_clip": SAVE_FULL_CLIP,
            "enable_aim": ENABLE_AIM,
            "aim_omega": AIM_OMEGA,
            "aim_nonlinear_power": AIM_NONLINEAR_POWER,
            "aim_target_mode": AIM_TARGET_MODE,
            "aim_skip_embed": AIM_SKIP_EMBED,
            "aim_skip_norm": AIM_SKIP_NORM,
            "aim_strict_shape": AIM_STRICT_SHAPE,
            "calc_dtype": str(CALC_DTYPE),
            "calib_tasks": CALIB_TASKS,
            "calib_images_per_task": CALIB_IMAGES_PER_TASK,
            "calib_batch_size": CALIB_BATCH_SIZE,
            "calib_seed": CALIB_SEED,
            "calib_device": CALIB_DEVICE,
            "calib_model_dtype": str(CALIB_MODEL_DTYPE),
            "calib_num_workers": CALIB_NUM_WORKERS,
            "stats": stats,
        }

        with open(os.path.join(output_dir, "aim_clip_config.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print("")
        print("=" * 80)
        print(f"[Done] AIM finished for {model_name}")
        print(f"Vision-only AIM model saved to:\n{vision_output_dir}")
        if SAVE_FULL_CLIP:
            print(f"Full CLIP AIM model saved to:\n{full_clip_output_dir}")
        print("=" * 80)

        del merged_state
        del aim_state
        clear_memory()

    print("")
    print("=" * 80)
    print("CLIP Batch AIM Post-Processing Finished")
    print(f"All outputs saved under:\n{OUTPUT_ROOT}")
    print("=" * 80)


if __name__ == "__main__":
    aim_postprocess()