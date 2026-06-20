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
# Base CLIP model
# ---------------------------------------------------------
BASE_FULL_CLIP_DIR = r"/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32"

# Optional base vision-only model.
# If None, the script extracts vision_model from BASE_FULL_CLIP_DIR.
BASE_VISION_MODEL_DIR = None


# ---------------------------------------------------------
# Merged models to process
# ---------------------------------------------------------
# For parameter sensitivity plot, it is recommended to fix one TA model first.
# Example: use ta_alpha0.3 as the input merged model.
#
# The script supports both:
#   1. vision_only path
#   2. full_clip path
#
# Recommended: use vision_only if available.
MERGED_MODEL_DIRS = {
    "ta_alpha0.3": r"/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.5/vision_only",
}

# If you later want to process more TA alpha models, you can use:
# MERGED_MODEL_DIRS = {
#     "ta_alpha0.1": r"/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.1/vision_only",
#     "ta_alpha0.2": r"/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.2/vision_only",
#     "ta_alpha0.3": r"/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.3/vision_only",
#     "ta_alpha0.5": r"/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.5/vision_only",
# }

# Single-task expert vision models used for Dual-AIM expert activation statistics.
EXPERT_MODEL_DIRS = [
    r"/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32_eurosat",
    r"/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32_gtsrb",
    r"/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32_dtd",
]

OUTPUT_ROOT = r"/root/autodl-tmp/models/clip_dual_aim_outputs"

OVERWRITE_OUTPUT_DIR = True
SAVE_FULL_CLIP = True
SAFE_SERIALIZATION = True


# ---------------------------------------------------------
# Parameter sensitivity experiment
# ---------------------------------------------------------
RUN_PARAMETER_SWEEP = True

# These produce 3 lines in the final line plot.
LAMBDA_EXPERT_LIST = [0.2, 0.6, 0.9]

# These produce 5 points on each line.
OMEGA_BASE_LIST = [0.20, 0.30, 0.40, 0.55, 0.70]


# ---------------------------------------------------------
# Calibration image data
# ---------------------------------------------------------
CALIB_TASKS = ["eurosat", "gtsrb", "dtd"]

# Quick test: 64 / 128
# Formal run: 256 / 512 / 1024
CALIB_IMAGES_PER_TASK = 256
CALIB_BATCH_SIZE = 32
CALIB_SEED = 42
CALIB_NUM_WORKERS = 4


# ---------------------------------------------------------
# Runtime
# ---------------------------------------------------------
CALIB_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
CALC_DTYPE = torch.float32

MAX_CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))
MAX_INTEROP_THREADS = 1
PRINT_EVERY_N_LAYERS = 20
PRINT_EVERY_N_TENSORS = 50


# ---------------------------------------------------------
# Dual-AIM: channel-level effective importance
# Larger importance => stronger protection => smaller update.
# ---------------------------------------------------------
ENABLE_DUAL_AIM = True
ENABLE_LAYERWISE_OMEGA = True

# CLIP first version: only Linear weights in vision encoder.
APPLY_LINEAR_ONLY = True
APPLY_TO_EMBED = False
APPLY_TO_NORM = False

# Effective importance:
#   importance = lambda_base * base_importance
#              - lambda_expert * expert_support
#              + lambda_conflict * expert_conflict
LAMBDA_BASE = 1.00
LAMBDA_EXPERT = 0.70
LAMBDA_CONFLICT = 0.60

# Expert-support function:
#   max_positive_gap  : support exists only when expert activation > base activation
#   mean_positive_gap : average positive gap across experts
#   max_raw           : directly use strongest expert activation
EXPERT_SUPPORT_MODE = "max_positive_gap"

BASE_POWER = 1.0
SUPPORT_POWER = 1.0
CONFLICT_POWER = 1.0
IMPORTANCE_POWER = 1.0


# ---------------------------------------------------------
# Layer-wise omega
# omega smaller => stronger protection
# omega larger  => more merged update allowed
# ---------------------------------------------------------
OMEGA_BASE = 0.40
OMEGA_MIN = 0.15
OMEGA_MAX = 0.75

# support high       -> omega increases
# conflict high      -> omega decreases
# base concentration -> omega decreases
# delta shift high   -> omega decreases
ALPHA_SUPPORT = 0.20
BETA_CONFLICT = 0.20
GAMMA_BASE_CONC = 0.15
ETA_DELTA_SHIFT = 0.10

BASE_CONC_TOPK_RATIO = 0.10
BASE_CONC_RAW_CLIP = 5.0
DELTA_SHIFT_CLIP = 1.0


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
    "mnist": "ylecun/mnist",
    "dtd": "tanganke/dtd",
}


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


def safe_pow(x: torch.Tensor, power: float) -> torch.Tensor:
    if power == 1.0:
        return x

    return x.clamp(min=0.0).pow(power)


def format_float_for_name(x: float) -> str:
    """
    Convert float to a clean string for folder names.
    Example:
        0.3  -> 0p3
        0.55 -> 0p55
        1.0  -> 1
    """
    return f"{x:g}".replace(".", "p")


def topk_concentration_raw(x: torch.Tensor, top_ratio: float) -> float:
    """
    Return top-k mean / global mean.
    raw = 1 means no concentration; larger raw means more concentrated.
    """
    if x.numel() == 0:
        return 1.0

    x = x.detach().float().abs()
    k = max(1, int(x.numel() * top_ratio))
    vals, _ = torch.topk(x, k=min(k, x.numel()), largest=True, sorted=False)
    denom = x.mean().item() + 1e-8

    return float(vals.mean().item() / denom)


def concentration_score(x: torch.Tensor, top_ratio: float) -> Tuple[float, float]:
    raw = topk_concentration_raw(x, top_ratio)
    clipped = max(1.0, min(BASE_CONC_RAW_CLIP, raw))
    score = (clipped - 1.0) / (BASE_CONC_RAW_CLIP - 1.0 + 1e-8)

    return float(score), float(raw)


def pick_calib_split(dataset_dict) -> str:
    for split in ["train", "validation", "val", "test"]:
        if split in dataset_dict:
            return split

    return list(dataset_dict.keys())[0]


def find_image_column(dataset) -> str:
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
      2. Full CLIPModel directory, then extract vision_model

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
# Module selection
# =========================================================

def is_embedding_name(module_name: str) -> bool:
    lower = module_name.lower()
    return "embed" in lower


def is_norm_name(module_name: str) -> bool:
    lower = module_name.lower()
    return "norm" in lower or "ln" in lower


def should_apply_module(module_name: str, module: Optional[nn.Module] = None) -> bool:
    lower = module_name.lower()

    if not APPLY_TO_EMBED and is_embedding_name(lower):
        return False

    if not APPLY_TO_NORM and is_norm_name(lower):
        return False

    if APPLY_LINEAR_ONLY:
        if module is None:
            return True
        return isinstance(module, nn.Linear)

    return True


def get_module_name_from_weight_name(tensor_name: str) -> Optional[str]:
    if tensor_name.endswith(".weight"):
        return tensor_name[:-7]

    return None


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

    print(f"[Split]      {split}")
    print(f"[Image col]  {image_col}")
    print(f"[Num images] {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_calib_images(batch, image_col),
    )

    return loader


# =========================================================
# Activation collection
# =========================================================

@torch.no_grad()
def collect_activation_stats(
    model_dir: str,
    model_tag: str,
    processor: CLIPProcessor,
) -> Dict[str, torch.Tensor]:
    """
    Collect average absolute input activation for each selected Linear module.
    """
    print("")
    print("=" * 80)
    print(f"[Collect activations] {model_tag}")
    print(f"[Model dir] {model_dir}")
    print("=" * 80)

    model, _ = load_vision_model_from_any(
        model_dir=model_dir,
        dtype=torch.float32,
    )

    model.eval()
    model.to(device=CALIB_DEVICE, dtype=MODEL_DTYPE)

    input_abs_sum: Dict[str, torch.Tensor] = {}
    input_count: Dict[str, int] = defaultdict(int)

    def hook_fn(module, module_inputs, module_outputs, name: str):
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

    for name, module in model.named_modules():
        if should_apply_module(name, module):
            collected_names.append(name)
            hooks.append(
                module.register_forward_hook(
                    lambda m, x, y, n=name: hook_fn(m, x, y, n)
                )
            )

    print(f"[Hooks] Registered {len(collected_names)} modules.")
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
                dtype=MODEL_DTYPE,
            )

            model(pixel_values=pixel_values, return_dict=True)

            total_batches += 1

            if batch_idx % 10 == 0:
                print(f"[Forward] model={model_tag}, task={task_name}, batch={batch_idx}")

            del pixel_values
            clear_memory()

    for hook in hooks:
        hook.remove()

    stats: Dict[str, torch.Tensor] = {}

    for name, summed in input_abs_sum.items():
        count = max(1, input_count[name])
        stats[name] = summed / count

    model.to("cpu")
    del model
    clear_memory()

    print(f"[Done] Collected {len(stats)} module activation vectors for {model_tag}")

    return stats


# =========================================================
# Dual-AIM statistics
# =========================================================

def normalize_together(
    base_raw: torch.Tensor,
    expert_raws: List[torch.Tensor],
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """
    Normalize base and expert activations using one shared maximum.
    """
    all_tensors = [base_raw.detach().float().abs().cpu()]
    all_tensors.extend([e.detach().float().abs().cpu() for e in expert_raws])

    max_val = max(float(t.max().item()) for t in all_tensors if t.numel() > 0)

    if max_val <= 0:
        base_vec = torch.zeros_like(all_tensors[0])
        expert_vecs = [torch.zeros_like(e) for e in all_tensors[1:]]
        return base_vec, expert_vecs

    base_vec = all_tensors[0] / max_val
    expert_vecs = [e / max_val for e in all_tensors[1:]]

    return base_vec, expert_vecs


def compute_support(base_vec: torch.Tensor, expert_vecs: List[torch.Tensor]) -> torch.Tensor:
    if len(expert_vecs) == 0:
        return torch.zeros_like(base_vec)

    experts = torch.stack(expert_vecs, dim=0)

    if EXPERT_SUPPORT_MODE == "max_positive_gap":
        return torch.relu(experts - base_vec.unsqueeze(0)).max(dim=0).values

    if EXPERT_SUPPORT_MODE == "mean_positive_gap":
        return torch.relu(experts - base_vec.unsqueeze(0)).mean(dim=0)

    if EXPERT_SUPPORT_MODE == "max_raw":
        return experts.max(dim=0).values

    raise ValueError(f"Unsupported EXPERT_SUPPORT_MODE: {EXPERT_SUPPORT_MODE}")


def compute_conflict(base_vec: torch.Tensor, expert_vecs: List[torch.Tensor]) -> torch.Tensor:
    if len(expert_vecs) <= 1:
        return torch.zeros_like(base_vec)

    experts = torch.stack(expert_vecs, dim=0)
    return experts.std(dim=0, unbiased=False)


def build_importance_maps(
    base_stats: Dict[str, torch.Tensor],
    expert_stats_list: List[Dict[str, torch.Tensor]],
):
    importance_maps: Dict[str, torch.Tensor] = {}
    layer_omega_base: Dict[str, float] = {}
    layer_debug: Dict[str, Dict[str, float]] = {}

    layer_names = sorted(base_stats.keys())

    print("")
    print("=" * 80)
    print("[Build importance maps]")
    print(f"[Num layers] {len(layer_names)}")
    print(f"[LAMBDA_EXPERT] {LAMBDA_EXPERT}")
    print(f"[OMEGA_BASE]    {OMEGA_BASE}")
    print("=" * 80)

    for idx, layer_name in enumerate(layer_names, start=1):
        if idx % PRINT_EVERY_N_LAYERS == 0 or idx == len(layer_names):
            print(f"  [layer stats {idx}/{len(layer_names)}] {layer_name}")

        if not should_apply_module(layer_name, module=None):
            continue

        base_raw = base_stats[layer_name]
        expert_raws = []
        skipped_experts = 0

        if ENABLE_DUAL_AIM:
            for expert_stats in expert_stats_list:
                if layer_name not in expert_stats:
                    skipped_experts += 1
                    continue

                expert_raw = expert_stats[layer_name]

                if expert_raw.shape != base_raw.shape:
                    skipped_experts += 1
                    continue

                expert_raws.append(expert_raw)

        base_vec, expert_vecs = normalize_together(base_raw, expert_raws)

        support = compute_support(base_vec, expert_vecs) if ENABLE_DUAL_AIM else torch.zeros_like(base_vec)
        conflict = compute_conflict(base_vec, expert_vecs) if ENABLE_DUAL_AIM else torch.zeros_like(base_vec)

        base_part = safe_pow(base_vec, BASE_POWER)
        support_part = safe_pow(support, SUPPORT_POWER)
        conflict_part = safe_pow(conflict, CONFLICT_POWER)

        eff_importance = (
            LAMBDA_BASE * base_part
            - LAMBDA_EXPERT * support_part
            + LAMBDA_CONFLICT * conflict_part
        )

        eff_importance = eff_importance.clamp(min=0.0, max=1.0)
        eff_importance = safe_pow(eff_importance, IMPORTANCE_POWER)

        importance_maps[layer_name] = eff_importance.cpu()

        base_conc_score, base_conc_raw = concentration_score(base_vec, BASE_CONC_TOPK_RATIO)
        support_mean = float(support.mean().item()) if support.numel() else 0.0
        conflict_mean = float(conflict.mean().item()) if conflict.numel() else 0.0

        omega_l = OMEGA_BASE

        if ENABLE_LAYERWISE_OMEGA:
            omega_l = (
                OMEGA_BASE
                + ALPHA_SUPPORT * support_mean
                - BETA_CONFLICT * conflict_mean
                - GAMMA_BASE_CONC * base_conc_score
            )

        omega_l = max(OMEGA_MIN, min(OMEGA_MAX, omega_l))

        layer_omega_base[layer_name] = float(omega_l)

        layer_debug[layer_name] = {
            "n_experts_used": int(len(expert_vecs)),
            "n_experts_skipped": int(skipped_experts),
            "base_concentration_raw": float(base_conc_raw),
            "base_concentration_score": float(base_conc_score),
            "support_mean": float(support_mean),
            "support_max": float(support.max().item()) if support.numel() else 0.0,
            "conflict_mean": float(conflict_mean),
            "conflict_max": float(conflict.max().item()) if conflict.numel() else 0.0,
            "omega_layer_before_delta_shift": float(omega_l),
            "importance_mean": float(eff_importance.mean().item()) if eff_importance.numel() else 0.0,
            "importance_max": float(eff_importance.max().item()) if eff_importance.numel() else 0.0,
        }

    return importance_maps, layer_omega_base, layer_debug


# =========================================================
# Relaxation
# =========================================================

def build_broadcast_importance(
    importance_1d: torch.Tensor,
    target_shape: torch.Size,
) -> Optional[torch.Tensor]:
    """
    Broadcast input-channel importance to Linear weight shape [out_features, in_features].
    """
    importance_1d = importance_1d.to(dtype=CALC_DTYPE)

    if len(target_shape) < 2:
        return None

    if importance_1d.numel() != target_shape[-1]:
        return None

    view_shape = [1] * len(target_shape)
    view_shape[-1] = importance_1d.numel()

    return importance_1d.view(*view_shape)


def update_layer_debug_with_delta(
    layer_debug: Dict[str, Dict[str, float]],
    module_name: str,
    delta_shift: float,
    omega_eff: float,
):
    if module_name not in layer_debug:
        return

    item = layer_debug[module_name]
    item["delta_shift_raw"] = float(delta_shift)
    item["delta_shift_score"] = float(
        min(DELTA_SHIFT_CLIP, max(0.0, delta_shift)) / (DELTA_SHIFT_CLIP + 1e-8)
    )
    item["omega_effective_after_delta_shift"] = float(omega_eff)


@torch.no_grad()
def apply_dual_aim_relaxation_to_state_dict(
    base_state: Dict[str, torch.Tensor],
    merged_state: Dict[str, torch.Tensor],
    importance_maps: Dict[str, torch.Tensor],
    layer_omega_base: Dict[str, float],
    layer_debug: Dict[str, Dict[str, float]],
):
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

    relaxed_state: Dict[str, torch.Tensor] = {}

    total = len(merged_state)
    n_applied = 0
    n_skipped = 0
    applied_names = []
    skipped_names = []

    print("")
    print("=" * 80)
    print("[Apply Dual-AIM + Layer-wise Omega]")
    print("=" * 80)

    for idx, key in enumerate(sorted(merged_state.keys()), start=1):
        if idx % PRINT_EVERY_N_TENSORS == 0 or idx == total:
            print(f"  [relax {idx}/{total}] {key}")

        base_tensor = base_state[key].detach().cpu()
        merged_tensor = merged_state[key].detach().cpu()

        if base_tensor.shape != merged_tensor.shape:
            raise RuntimeError(
                f"Shape mismatch: {key}, "
                f"base={tuple(base_tensor.shape)}, merged={tuple(merged_tensor.shape)}"
            )

        if not key.endswith(".weight"):
            relaxed_state[key] = merged_tensor.clone()
            continue

        module_name = get_module_name_from_weight_name(key)

        if module_name is None or not should_apply_module(module_name, module=None):
            relaxed_state[key] = merged_tensor.clone()
            continue

        if module_name not in importance_maps:
            relaxed_state[key] = merged_tensor.clone()
            n_skipped += 1
            skipped_names.append(key)
            continue

        if not torch.is_floating_point(merged_tensor):
            relaxed_state[key] = merged_tensor.clone()
            n_skipped += 1
            skipped_names.append(key)
            continue

        base_fp = base_tensor.to(CALC_DTYPE)
        merged_fp = merged_tensor.to(CALC_DTYPE)
        delta = merged_fp - base_fp

        importance = build_broadcast_importance(
            importance_1d=importance_maps[module_name],
            target_shape=delta.shape,
        )

        if importance is None:
            relaxed_state[key] = merged_tensor.clone()
            n_skipped += 1
            skipped_names.append(key)
            del base_fp, merged_fp, delta
            continue

        omega_l = layer_omega_base.get(module_name, OMEGA_BASE)

        delta_shift = float(delta.norm().item() / (base_fp.norm().item() + 1e-8))
        delta_shift_score = min(DELTA_SHIFT_CLIP, max(0.0, delta_shift)) / (DELTA_SHIFT_CLIP + 1e-8)

        if ENABLE_LAYERWISE_OMEGA:
            omega_eff = omega_l - ETA_DELTA_SHIFT * delta_shift_score
        else:
            omega_eff = OMEGA_BASE

        omega_eff = max(OMEGA_MIN, min(OMEGA_MAX, omega_eff))

        # Equivalent to: 1 - importance * (1 - omega_eff)
        relaxation = omega_eff + (1.0 - omega_eff) * (1.0 - importance)

        relaxed = base_fp + delta * relaxation
        relaxed_state[key] = relaxed.to(dtype=merged_tensor.dtype)

        update_layer_debug_with_delta(layer_debug, module_name, delta_shift, omega_eff)

        n_applied += 1
        applied_names.append(key)

        del base_fp, merged_fp, delta, importance, relaxation, relaxed

    stats = {
        "n_total_tensors": total,
        "n_applied": n_applied,
        "n_skipped": n_skipped,
        "applied_tensor_names": applied_names,
        "skipped_tensor_names": skipped_names,
    }

    print("")
    print("=" * 80)
    print("[Relaxation summary]")
    print(f"Applied: {n_applied}")
    print(f"Skipped: {n_skipped}")
    print("=" * 80)

    return relaxed_state, stats


# =========================================================
# Saving
# =========================================================

def save_vision_only_model(
    state: Dict[str, torch.Tensor],
    vision_config,
    output_dir: str,
):
    print("")
    print("=" * 80)
    print("[Save] Vision-only Dual-AIM model")
    print(f"[Output] {output_dir}")
    print("=" * 80)

    ensure_dir(output_dir)

    model = CLIPVisionModel(vision_config)

    missing, unexpected = model.load_state_dict(state, strict=False)

    if missing:
        print("[Warning] Missing keys:")
        for key in missing[:20]:
            print(f"  - {key}")

    if unexpected:
        print("[Warning] Unexpected keys:")
        for key in unexpected[:20]:
            print(f"  - {key}")

    if missing or unexpected:
        raise RuntimeError("Failed to load relaxed state into CLIPVisionModel cleanly.")

    model.save_pretrained(output_dir, safe_serialization=SAFE_SERIALIZATION)

    print("[Done] Vision-only model saved.")


def save_full_clip_model(
    base_full_clip_dir: str,
    vision_state: Dict[str, torch.Tensor],
    output_dir: str,
):
    print("")
    print("=" * 80)
    print("[Save] Full CLIP with Dual-AIM vision encoder")
    print(f"[Base full CLIP] {base_full_clip_dir}")
    print(f"[Output]         {output_dir}")
    print("=" * 80)

    ensure_dir(output_dir)

    full_clip = CLIPModel.from_pretrained(
        base_full_clip_dir,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    full_clip_vision_state = strip_vision_prefix(vision_state)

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
        raise RuntimeError("Failed to load relaxed state into full CLIP vision_model cleanly.")

    full_clip.save_pretrained(output_dir, safe_serialization=SAFE_SERIALIZATION)

    try:
        processor = CLIPProcessor.from_pretrained(base_full_clip_dir)
        processor.save_pretrained(output_dir)
        print("[Done] Processor saved.")
    except Exception as exc:
        print(f"[Warning] Failed to save processor: {exc}")

    print("[Done] Full CLIP model saved.")


def save_metadata(
    output_dir: str,
    model_name: str,
    merged_model_dir: str,
    layer_debug: Dict[str, Dict[str, float]],
    stats: Dict,
):
    cfg = {
        "method": "DualAIM_LayerWiseOmega_for_CLIP_vision_parameter_sweep",
        "model_name": model_name,
        "base_full_clip_dir": BASE_FULL_CLIP_DIR,
        "base_vision_model_dir": BASE_VISION_MODEL_DIR,
        "merged_model_dir": merged_model_dir,
        "expert_model_dirs": EXPERT_MODEL_DIRS,
        "output_dir": output_dir,
        "calib_tasks": CALIB_TASKS,
        "calib_images_per_task": CALIB_IMAGES_PER_TASK,
        "calib_batch_size": CALIB_BATCH_SIZE,
        "model_dtype": str(MODEL_DTYPE),
        "calc_dtype": str(CALC_DTYPE),
        "run_parameter_sweep": RUN_PARAMETER_SWEEP,
        "lambda_expert_list": LAMBDA_EXPERT_LIST if RUN_PARAMETER_SWEEP else None,
        "omega_base_list": OMEGA_BASE_LIST if RUN_PARAMETER_SWEEP else None,
        "enable_dual_aim": ENABLE_DUAL_AIM,
        "enable_layerwise_omega": ENABLE_LAYERWISE_OMEGA,
        "apply_linear_only": APPLY_LINEAR_ONLY,
        "apply_to_embed": APPLY_TO_EMBED,
        "apply_to_norm": APPLY_TO_NORM,
        "lambda_base": LAMBDA_BASE,
        "lambda_expert": LAMBDA_EXPERT,
        "lambda_conflict": LAMBDA_CONFLICT,
        "expert_support_mode": EXPERT_SUPPORT_MODE,
        "base_power": BASE_POWER,
        "support_power": SUPPORT_POWER,
        "conflict_power": CONFLICT_POWER,
        "importance_power": IMPORTANCE_POWER,
        "omega_base": OMEGA_BASE,
        "omega_min": OMEGA_MIN,
        "omega_max": OMEGA_MAX,
        "alpha_support": ALPHA_SUPPORT,
        "beta_conflict": BETA_CONFLICT,
        "gamma_base_conc": GAMMA_BASE_CONC,
        "eta_delta_shift": ETA_DELTA_SHIFT,
        "base_conc_topk_ratio": BASE_CONC_TOPK_RATIO,
        "base_conc_raw_clip": BASE_CONC_RAW_CLIP,
        "delta_shift_clip": DELTA_SHIFT_CLIP,
        "stats": stats,
    }

    with open(os.path.join(output_dir, "dual_aim_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    with open(os.path.join(output_dir, "dual_aim_layer_stats.json"), "w", encoding="utf-8") as f:
        json.dump(layer_debug, f, ensure_ascii=False, indent=2)

    print(f"[Done] Saved metadata to {output_dir}")


# =========================================================
# Main
# =========================================================

def main():
    global LAMBDA_EXPERT, OMEGA_BASE

    configure_runtime()

    print("=" * 80)
    print("CLIP Dual-AIM / Layer-wise Omega Parameter Sweep")
    print("=" * 80)
    print(f"BASE_FULL_CLIP_DIR     = {BASE_FULL_CLIP_DIR}")
    print(f"BASE_VISION_MODEL_DIR  = {BASE_VISION_MODEL_DIR}")
    print(f"OUTPUT_ROOT            = {OUTPUT_ROOT}")
    print(f"RUN_PARAMETER_SWEEP    = {RUN_PARAMETER_SWEEP}")
    print(f"LAMBDA_EXPERT_LIST     = {LAMBDA_EXPERT_LIST}")
    print(f"OMEGA_BASE_LIST        = {OMEGA_BASE_LIST}")
    print("Merged models:")
    for name, path in MERGED_MODEL_DIRS.items():
        print(f"  - {name}: {path}")
    print("Expert models:")
    for path in EXPERT_MODEL_DIRS:
        print(f"  - {path}")
    print(f"ENABLE_DUAL_AIM        = {ENABLE_DUAL_AIM}")
    print(f"ENABLE_LAYERWISE_OMEGA = {ENABLE_LAYERWISE_OMEGA}")
    print(f"CALIB_TASKS            = {CALIB_TASKS}")
    print("=" * 80)

    ensure_dir(OUTPUT_ROOT)

    processor = CLIPProcessor.from_pretrained(BASE_FULL_CLIP_DIR)

    # ---------------------------------------------------------
    # Load base vision source
    # ---------------------------------------------------------
    if BASE_VISION_MODEL_DIR is not None:
        base_source = BASE_VISION_MODEL_DIR
    else:
        base_source = BASE_FULL_CLIP_DIR

    base_model, vision_config = load_vision_model_from_any(
        model_dir=base_source,
        dtype=torch.float32,
    )

    base_state = {
        key: value.detach().cpu().clone()
        for key, value in base_model.state_dict().items()
    }

    del base_model
    clear_memory()

    # ---------------------------------------------------------
    # Collect base activation statistics once
    # ---------------------------------------------------------
    base_stats = collect_activation_stats(
        model_dir=base_source,
        model_tag="base",
        processor=processor,
    )

    # ---------------------------------------------------------
    # Collect expert activation statistics once
    # ---------------------------------------------------------
    expert_stats_list: List[Dict[str, torch.Tensor]] = []

    if ENABLE_DUAL_AIM:
        for i, expert_dir in enumerate(EXPERT_MODEL_DIRS):
            expert_stats = collect_activation_stats(
                model_dir=expert_dir,
                model_tag=f"expert_{i}",
                processor=processor,
            )
            expert_stats_list.append(expert_stats)
    else:
        print("[Info] ENABLE_DUAL_AIM=False, skipping expert activation collection.")

    # Save shared activation stats once.
    torch.save(base_stats, os.path.join(OUTPUT_ROOT, "base_activation_stats.pt"))
    torch.save(expert_stats_list, os.path.join(OUTPUT_ROOT, "expert_activation_stats.pt"))

    # ---------------------------------------------------------
    # Parameter sweep setup
    # ---------------------------------------------------------
    if RUN_PARAMETER_SWEEP:
        lambda_expert_values = LAMBDA_EXPERT_LIST
        omega_base_values = OMEGA_BASE_LIST
    else:
        lambda_expert_values = [LAMBDA_EXPERT]
        omega_base_values = [OMEGA_BASE]

    # ---------------------------------------------------------
    # Sweep LAMBDA_EXPERT and OMEGA_BASE
    # ---------------------------------------------------------
    for lambda_expert_value in lambda_expert_values:
        for omega_base_value in omega_base_values:

            LAMBDA_EXPERT = float(lambda_expert_value)
            OMEGA_BASE = float(omega_base_value)

            lambda_tag = format_float_for_name(LAMBDA_EXPERT)
            omega_tag = format_float_for_name(OMEGA_BASE)

            print("")
            print("=" * 80)
            print("[Parameter setting]")
            print(f"LAMBDA_EXPERT = {LAMBDA_EXPERT}")
            print(f"OMEGA_BASE    = {OMEGA_BASE}")
            print("=" * 80)

            # Importance maps depend on LAMBDA_EXPERT and OMEGA_BASE,
            # so they must be rebuilt for every parameter setting.
            importance_maps, layer_omega_base, layer_debug_base = build_importance_maps(
                base_stats=base_stats,
                expert_stats_list=expert_stats_list,
            )

            # Save parameter-specific shared maps.
            param_stats_dir = os.path.join(
                OUTPUT_ROOT,
                f"_shared_lam{lambda_tag}_omega{omega_tag}"
            )
            ensure_dir(param_stats_dir)
            torch.save(importance_maps, os.path.join(param_stats_dir, "importance_maps.pt"))
            torch.save(layer_omega_base, os.path.join(param_stats_dir, "layer_omega_base.pt"))

            # ---------------------------------------------------------
            # Process each merged model under this parameter setting
            # ---------------------------------------------------------
            for model_name, merged_model_dir in MERGED_MODEL_DIRS.items():
                output_dir = os.path.join(
                    OUTPUT_ROOT,
                    f"{model_name}_dual_lam{lambda_tag}_omega{omega_tag}"
                )

                print("")
                print("#" * 80)
                print(f"[Process] {model_name}")
                print(f"[Merged] {merged_model_dir}")
                print(f"[LAMBDA_EXPERT] {LAMBDA_EXPERT}")
                print(f"[OMEGA_BASE]    {OMEGA_BASE}")
                print(f"[Output] {output_dir}")
                print("#" * 80)

                prepare_output_dir(output_dir, OVERWRITE_OUTPUT_DIR)

                vision_output_dir = os.path.join(output_dir, "vision_only")
                full_clip_output_dir = os.path.join(output_dir, "full_clip")

                merged_model, _ = load_vision_model_from_any(
                    model_dir=merged_model_dir,
                    dtype=torch.float32,
                )

                merged_state = {
                    key: value.detach().cpu().clone()
                    for key, value in merged_model.state_dict().items()
                }

                del merged_model
                clear_memory()

                # layer_debug is model-specific because delta_shift is model-specific.
                layer_debug = json.loads(json.dumps(layer_debug_base))

                relaxed_state, stats = apply_dual_aim_relaxation_to_state_dict(
                    base_state=base_state,
                    merged_state=merged_state,
                    importance_maps=importance_maps,
                    layer_omega_base=layer_omega_base,
                    layer_debug=layer_debug,
                )

                save_vision_only_model(
                    state=relaxed_state,
                    vision_config=vision_config,
                    output_dir=vision_output_dir,
                )

                if SAVE_FULL_CLIP:
                    save_full_clip_model(
                        base_full_clip_dir=BASE_FULL_CLIP_DIR,
                        vision_state=relaxed_state,
                        output_dir=full_clip_output_dir,
                    )

                save_metadata(
                    output_dir=output_dir,
                    model_name=model_name,
                    merged_model_dir=merged_model_dir,
                    layer_debug=layer_debug,
                    stats=stats,
                )

                del merged_state
                del relaxed_state
                clear_memory()

    print("")
    print("=" * 80)
    print("Done.")
    print(f"All outputs saved under:\n{OUTPUT_ROOT}")
    print("=" * 80)


if __name__ == "__main__":
    main()