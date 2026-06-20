import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoConfig,
    CLIPModel,
    CLIPVisionModel,
    CLIPProcessor,
)


# ============================================================
# Default paths
# ============================================================

DEFAULT_BASE_CLIP_DIR = "/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32"

DEFAULT_MODEL_REGISTRY = {
    "base": "/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32",

    "expert_eurosat": "/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32_eurosat",
    "expert_gtsrb": "/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32_gtsrb",
    "expert_dtd": "/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32_dtd",

    #"ta8_mtl": "/root/autodl-tmp/models/clip_merge/clip-vit-base-patch32_TA8_mtl",

    # Change this if your merged model is saved elsewhere.
    "ta_alpha0.1": "/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.1/full_clip",
    "ta_alpha0.2": "/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.2/full_clip",
    "ta_alpha0.3": "/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.3/full_clip",
    "ta_alpha0.5": "/root/autodl-tmp/models/clip_merge_outputs/clip_ta_eurosat_gtsrb_dtd_alpha0.5/full_clip",
    "aim_ta_alpha0.1":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.1_aim_omega0.4/full_clip",
    "aim_ta_alpha0.2":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.2_aim_omega0.4/full_clip",
    "aim_ta_alpha0.3":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.3_aim_omega0.4/full_clip",
    "aim_ta_alpha0.5":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.5_aim_omega0.4/full_clip",
    "aim_ta_alpha0.5_omega0.1":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.5_aim_omega0.1/full_clip",
    "aim_ta_alpha0.5_omega0.2":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.5_aim_omega0.2/full_clip",
    "aim_ta_alpha0.5_omega0.3":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.5_aim_omega0.3/full_clip",
    "aim_ta_alpha0.5_omega0.5":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.5_aim_omega0.5/full_clip",
    "aim_ta_alpha0.5_omega0.6":"/root/autodl-tmp/models/clip_aim_outputs/ta_alpha0.5_aim_omega0.6/full_clip",
    "dual_aim_ta_alpha0.5_lam0.2_ome0.2":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p2_omega0p2/full_clip",
    "dual_aim_ta_alpha0.5_lam0.2_ome0.3":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p2_omega0p3/full_clip",
    "dual_aim_ta_alpha0.5_lam0.2_ome0.4":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p2_omega0p4/full_clip",
    "dual_aim_ta_alpha0.5_lam0.2_ome0.7":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p2_omega0p7/full_clip",
    "dual_aim_ta_alpha0.5_lam0.2_ome0.55":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p2_omega0p55/full_clip",
    "dual_aim_ta_alpha0.6_lam0.2_ome0.2":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p6_omega0p2/full_clip",
    "dual_aim_ta_alpha0.6_lam0.2_ome0.3":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p6_omega0p3/full_clip",
    "dual_aim_ta_alpha0.6_lam0.2_ome0.4":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p6_omega0p4/full_clip",
    "dual_aim_ta_alpha0.6_lam0.2_ome0.7":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p6_omega0p7/full_clip",
    "dual_aim_ta_alpha0.6_lam0.2_ome0.55":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p6_omega0p55/full_clip",
    "dual_aim_ta_alpha0.5_lam0.9_ome0.2":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p9_omega0p2/full_clip",
    "dual_aim_ta_alpha0.5_lam0.9_ome0.3":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p9_omega0p3/full_clip",
    "dual_aim_ta_alpha0.5_lam0.9_ome0.4":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p9_omega0p4/full_clip",
    "dual_aim_ta_alpha0.5_lam0.9_ome0.7":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p9_omega0p7/full_clip",
    "dual_aim_ta_alpha0.5_lam0.9_ome0.55":"/root/autodl-tmp/models/clip_dual_aim_outputs/ta_alpha0.5_dual_lam0p9_omega0p55/full_clip",
    
}


# ============================================================
# Dataset registry
# ============================================================

TASKS = {
    "sun397": {
        "hf_name": "tanganke/sun397",
        "prompt_type": "scene",
    },
    "stanford_cars": {
        "hf_name": "tanganke/stanford_cars",
        "prompt_type": "car",
    },
    "resisc45": {
        "hf_name": "tanganke/resisc45",
        "prompt_type": "satellite",
    },
    "eurosat": {
        "hf_name": "tanganke/eurosat",
        "prompt_type": "satellite",
    },
    "svhn": {
        "hf_name": "tanganke/svhn",
        "prompt_type": "digit",
    },
    "gtsrb": {
        "hf_name": "tanganke/gtsrb",
        "prompt_type": "traffic_sign",
    },
    "mnist": {
        "hf_name": "ylecun/mnist",
        "prompt_type": "digit",
    },
    "dtd": {
        "hf_name": "tanganke/dtd",
        "prompt_type": "texture",
    },
}

DEFAULT_TARGET_TASKS = ["sun397","mnist","eurosat", "gtsrb", "dtd"]

DEFAULT_ALL_TASKS = [
    "sun397",
    "stanford_cars",
    "resisc45",
    "eurosat",
    "svhn",
    "gtsrb",
    "mnist",
    "dtd",
]


# ============================================================
# General helpers
# ============================================================

def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_filename(name: str) -> str:
    """Convert model name to a safe file name."""
    name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
    return name.strip("_")


def normalize_class_name(name: str) -> str:
    """Convert dataset class name to a clean prompt phrase."""
    name = str(name)
    name = name.replace("_", " ")
    name = name.replace("-", " ")
    name = name.replace("/", " or ")
    return name.strip()


def build_prompts(class_names: List[str], prompt_type: str) -> List[str]:
    """
    Requirement:
        class_names are dataset label names.

    Modify:
        Convert class names into natural-language prompts.

    Effect:
        Return text prompts for zero-shot CLIP classification.
    """
    prompts = []

    for name in class_names:
        label = normalize_class_name(name)

        if prompt_type == "satellite":
            prompt = f"a centered satellite photo of {label}."
        elif prompt_type == "traffic_sign":
            prompt = f"a photo of a {label} traffic sign."
        elif prompt_type == "digit":
            prompt = f"a photo of the digit {label}."
        elif prompt_type == "texture":
            prompt = f"a photo of a {label} texture."
        elif prompt_type == "scene":
            prompt = f"a photo of a {label} scene."
        elif prompt_type == "car":
            prompt = f"a photo of a {label} car."
        else:
            prompt = f"a photo of a {label}."

        prompts.append(prompt)

    return prompts


def pick_split(dataset_dict) -> str:
    """Pick the best available evaluation split."""
    for split in ["test", "validation", "val"]:
        if split in dataset_dict:
            return split
    return list(dataset_dict.keys())[0]


def find_image_and_label_columns(dataset) -> Tuple[str, str]:
    """
    Requirement:
        Dataset should contain one image column and one label column.

    Modify:
        No modification.

    Effect:
        Return image column name and label column name.
    """
    columns = dataset.column_names

    image_candidates = ["image", "img", "pixel_values"]
    label_candidates = ["label", "labels", "fine_label", "category", "class"]

    image_col = None
    label_col = None

    for col in image_candidates:
        if col in columns:
            image_col = col
            break

    for col in label_candidates:
        if col in columns:
            label_col = col
            break

    if image_col is None:
        raise RuntimeError(f"Cannot find image column. Columns: {columns}")

    if label_col is None:
        raise RuntimeError(f"Cannot find label column. Columns: {columns}")

    return image_col, label_col


def get_class_names(dataset, label_col: str) -> List[str]:
    """
    Requirement:
        Label column should ideally be ClassLabel.

    Modify:
        No modification.

    Effect:
        Return class names as strings.
    """
    feature = dataset.features[label_col]

    if hasattr(feature, "names") and feature.names is not None:
        return list(feature.names)

    labels = dataset[label_col]
    unique_labels = sorted(set(int(x) for x in labels))
    return [str(x) for x in unique_labels]


def collate_images(batch, image_col: str, label_col: str):
    images = [item[image_col] for item in batch]
    labels = [int(item[label_col]) for item in batch]
    return images, torch.tensor(labels, dtype=torch.long)


# ============================================================
# Robust CLIP feature helpers
# ============================================================

def normalize_features(x: torch.Tensor) -> torch.Tensor:
    """Normalize feature vectors safely."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def apply_projection(projection, features: torch.Tensor) -> torch.Tensor:
    """
    Apply CLIP projection layer only when the feature dimension matches.

    Some CLIP implementations return hidden features before projection.
    Some return already-projected features. This function avoids applying
    the projection twice.
    """
    if projection is None:
        return features

    # Case 1: projection is nn.Linear
    if hasattr(projection, "in_features") and hasattr(projection, "out_features"):
        in_features = projection.in_features
        out_features = projection.out_features
        feature_dim = features.shape[-1]

        # Need projection: hidden_dim -> projection_dim
        if feature_dim == in_features:
            return projection(features)

        # Already projected: projection_dim
        if feature_dim == out_features:
            return features

        raise RuntimeError(
            f"Projection shape mismatch: feature_dim={feature_dim}, "
            f"in_features={in_features}, out_features={out_features}"
        )

    # Case 2: projection is a raw Tensor matrix
    if isinstance(projection, torch.Tensor):
        feature_dim = features.shape[-1]

        # Usually [hidden_dim, projection_dim]
        if projection.ndim == 2:
            if feature_dim == projection.shape[0]:
                return features @ projection

            if feature_dim == projection.shape[1]:
                return features

        raise RuntimeError(
            f"Projection tensor shape mismatch: feature_dim={feature_dim}, "
            f"projection_shape={tuple(projection.shape)}"
        )

    # Case 3: callable but no shape information
    if callable(projection):
        try:
            return projection(features)
        except RuntimeError as exc:
            raise RuntimeError(
                "Projection is callable but failed. This usually means the "
                "features may already be projected."
            ) from exc

    raise RuntimeError(f"Unsupported projection type: {type(projection)}")


@torch.no_grad()
def encode_text_features(
    model: CLIPModel,
    inputs,
) -> torch.Tensor:
    """
    Extract CLIP text features in a stable way.

    Requirement:
        inputs should contain tokenized text from CLIPProcessor.

    Modify:
        Do not use model.get_text_features(), because some environments return
        BaseModelOutputWithPooling instead of projected Tensor.

    Effect:
        Return projected text features as a Tensor.
    """
    text_inputs = {}

    for key in ["input_ids", "attention_mask", "position_ids"]:
        if key in inputs:
            text_inputs[key] = inputs[key]

    text_outputs = model.text_model(**text_inputs, return_dict=True)

    if not hasattr(text_outputs, "pooler_output") or text_outputs.pooler_output is None:
        raise RuntimeError("Cannot extract text pooler_output from text_model output.")

    text_features = text_outputs.pooler_output

    if hasattr(model, "text_projection") and model.text_projection is not None:
        text_features = model.text_projection(text_features)

    return text_features


@torch.no_grad()
def encode_image_features(
    model: CLIPModel,
    inputs,
) -> torch.Tensor:
    """
    Extract CLIP image features in a stable way.

    Requirement:
        inputs should contain processed images from CLIPProcessor.

    Modify:
        Do not use model.get_image_features(), because some environments may return
        already-projected features or model output objects.

    Effect:
        Return projected image features as a Tensor.
    """
    vision_inputs = {}

    for key in ["pixel_values", "interpolate_pos_encoding"]:
        if key in inputs:
            vision_inputs[key] = inputs[key]

    vision_outputs = model.vision_model(**vision_inputs, return_dict=True)

    if not hasattr(vision_outputs, "pooler_output") or vision_outputs.pooler_output is None:
        raise RuntimeError("Cannot extract image pooler_output from vision_model output.")

    image_features = vision_outputs.pooler_output

    if hasattr(model, "visual_projection") and model.visual_projection is not None:
        image_features = model.visual_projection(image_features)

    return image_features

# ============================================================
# Model loading
# ============================================================

def load_clip_for_eval(
    model_dir: str,
    base_clip_dir: str,
    device: str,
    dtype: torch.dtype,
) -> CLIPModel:
    """
    Requirement:
        model_dir can be either:
        1. A full CLIPModel directory.
        2. A CLIPVisionModel directory.

    Modify:
        If model_dir is CLIPVisionModel, load base full CLIP and replace its vision_model.

    Effect:
        Return a full CLIPModel ready for zero-shot classification.
    """
    cfg = AutoConfig.from_pretrained(model_dir)
    model_type = getattr(cfg, "model_type", None)

    print("=" * 80)
    print(f"[Load model] {model_dir}")
    print(f"[Config type] {type(cfg).__name__}")
    print(f"[Model type]  {model_type}")
    print("=" * 80)

    if model_type == "clip":
        model = CLIPModel.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

    elif model_type == "clip_vision_model":
        print("[Info] Vision-only model detected.")
        print("[Info] Loading base full CLIP, then replacing vision_model.")

        model = CLIPModel.from_pretrained(
            base_clip_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        vision_model = CLIPVisionModel.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        model.vision_model.load_state_dict(
            vision_model.vision_model.state_dict(),
            strict=True,
        )

        del vision_model

    else:
        raise RuntimeError(f"Unsupported model_type: {model_type}")

    model.to(device)
    model.eval()
    return model


# ============================================================
# Evaluation functions
# ============================================================

@torch.no_grad()
def build_text_features(
    model: CLIPModel,
    processor: CLIPProcessor,
    prompts: List[str],
    device: str,
    batch_size: int = 128,
) -> torch.Tensor:
    """
    Requirement:
        Prompts should correspond to class names.

    Modify:
        No model modification.

    Effect:
        Return normalized text features with shape [num_classes, hidden_dim].
    """
    all_features = []

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]

        inputs = processor(
            text=chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        text_features = encode_text_features(model, inputs)
        text_features = normalize_features(text_features)

        all_features.append(text_features.cpu())

    return torch.cat(all_features, dim=0)


@torch.no_grad()
def evaluate_one_task(
    model: CLIPModel,
    processor: CLIPProcessor,
    task_name: str,
    batch_size: int,
    device: str,
    limit: Optional[int] = None,
    num_workers: int = 4,
) -> Dict:
    """
    Requirement:
        Dataset must be available through Hugging Face datasets.

    Modify:
        No model modification.

    Effect:
        Return accuracy and task metadata.
    """
    task_cfg = TASKS[task_name]
    hf_name = task_cfg["hf_name"]
    prompt_type = task_cfg["prompt_type"]

    print("")
    print("=" * 80)
    print(f"[Task] {task_name}")
    print(f"[Dataset] {hf_name}")
    print("=" * 80)

    dataset_dict = load_dataset(hf_name)
    split = pick_split(dataset_dict)
    dataset = dataset_dict[split]

    image_col, label_col = find_image_and_label_columns(dataset)
    class_names = get_class_names(dataset, label_col)
    prompts = build_prompts(class_names, prompt_type)

    if limit is not None and limit > 0:
        n = min(limit, len(dataset))
        dataset = dataset.select(range(n))

    print(f"[Split]          {split}")
    print(f"[Num samples]    {len(dataset)}")
    print(f"[Image col]      {image_col}")
    print(f"[Label col]      {label_col}")
    print(f"[Num classes]    {len(class_names)}")
    print(f"[Example prompt] {prompts[0] if prompts else 'N/A'}")

    text_features = build_text_features(
        model=model,
        processor=processor,
        prompts=prompts,
        device=device,
    ).to(device)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_images(batch, image_col, label_col),
    )

    correct = 0
    total = 0

    for step, (images, labels) in enumerate(dataloader, start=1):
        labels = labels.to(device)

        inputs = processor(
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(device)

        image_features = encode_image_features(model, inputs)
        image_features = normalize_features(image_features)

        logit_scale = model.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()

        preds = logits.argmax(dim=-1)

        correct += (preds == labels).sum().item()
        total += labels.numel()

        if step % 50 == 0:
            current_acc = correct / total if total > 0 else 0.0
            print(
                f"[Progress] task={task_name}, "
                f"step={step}, samples={total}, acc={current_acc:.4f}"
            )

    acc = correct / total if total > 0 else 0.0

    print(f"[Result] {task_name}: acc = {acc:.4f}")

    return {
        "task": task_name,
        "hf_dataset": hf_name,
        "split": split,
        "num_samples": total,
        "num_classes": len(class_names),
        "accuracy": acc,
    }


# ============================================================
# Result saving and resume
# ============================================================

def compute_summary(
    results: List[Dict],
    target_tasks: List[str],
) -> Dict:
    """Compute target average, all-task average, and non-target average."""
    task_to_acc = {item["task"]: item["accuracy"] for item in results}

    all_accs = list(task_to_acc.values())
    target_accs = [task_to_acc[t] for t in target_tasks if t in task_to_acc]
    non_target_accs = [
        acc for task, acc in task_to_acc.items()
        if task not in set(target_tasks)
    ]

    summary = {
        "all_avg": sum(all_accs) / len(all_accs) if all_accs else None,
        "target_avg": sum(target_accs) / len(target_accs) if target_accs else None,
        "non_target_avg": sum(non_target_accs) / len(non_target_accs) if non_target_accs else None,
        "completed_tasks": sorted(list(task_to_acc.keys())),
    }

    return summary


def save_results(
    output_dir: str,
    model_name: str,
    model_path: str,
    results: List[Dict],
    summary: Dict,
) -> None:
    """Save per-model results to JSON and CSV."""
    ensure_dir(output_dir)

    file_name = safe_filename(model_name)

    json_path = os.path.join(output_dir, f"{file_name}.json")
    csv_path = os.path.join(output_dir, f"{file_name}.csv")

    payload = {
        "model_name": model_name,
        "model_path": model_path,
        "results": results,
        "summary": summary,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model_name",
            "task",
            "accuracy",
            "num_samples",
            "num_classes",
            "split",
            "hf_dataset",
        ])

        for item in results:
            writer.writerow([
                model_name,
                item["task"],
                item["accuracy"],
                item["num_samples"],
                item["num_classes"],
                item["split"],
                item["hf_dataset"],
            ])

    print(f"[Saved] {json_path}")
    print(f"[Saved] {csv_path}")


def load_existing_results(output_dir: str, model_name: str) -> List[Dict]:
    """
    Requirement:
        The result file should be saved by save_results().

    Modify:
        No modification.

    Effect:
        Return existing task-level results. Return empty list if no file exists.
    """
    file_name = safe_filename(model_name)
    json_path = os.path.join(output_dir, f"{file_name}.json")

    if not os.path.exists(json_path):
        return []

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        results = payload.get("results", [])
        if not isinstance(results, list):
            return []

        valid_results = []
        for item in results:
            if isinstance(item, dict) and "task" in item and "accuracy" in item:
                valid_results.append(item)

        return valid_results

    except Exception as exc:
        print(f"[Warning] Failed to load existing result file: {json_path}")
        print(f"[Warning] {exc}")
        return []


def save_global_summary(
    output_dir: str,
    rows: List[Dict],
    tasks: List[str],
) -> None:
    """Save global summary across all evaluated models."""
    ensure_dir(output_dir)

    summary_csv = os.path.join(output_dir, "summary.csv")
    summary_json = os.path.join(output_dir, "summary.json")

    if not rows:
        return

    fieldnames = ["model_name", "model_path"] + tasks + [
        "target_avg",
        "non_target_avg",
        "all_avg",
    ]

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print("")
    print("=" * 80)
    print(f"[Saved global summary] {summary_csv}")
    print(f"[Saved global summary] {summary_json}")
    print("=" * 80)


# ============================================================
# Argument parsing
# ============================================================

def parse_model_args(model_args: Optional[List[str]]) -> Dict[str, str]:
    """
    Requirement:
        Model arguments should use:
            --models name=path name2=path2

    Modify:
        No modification.

    Effect:
        Return model registry.
    """
    if not model_args:
        return DEFAULT_MODEL_REGISTRY

    registry = {}

    for item in model_args:
        if "=" not in item:
            raise ValueError(f"Invalid model spec: {item}. Expected name=path.")

        name, path = item.split("=", 1)
        registry[name.strip()] = path.strip()

    return registry


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate CLIP merge models on zero-shot image classification tasks with resume support."
    )

    parser.add_argument(
        "--base_clip_dir",
        type=str,
        default=DEFAULT_BASE_CLIP_DIR,
        help="Path to full base CLIP model. Used for processor and for wrapping vision-only models.",
    )

    parser.add_argument(
        "--models",
        type=str,
        nargs="*",
        default=None,
        help="Model specs in the format name=path. If omitted, default registry is used.",
    )

    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=DEFAULT_TARGET_TASKS,
        choices=list(TASKS.keys()),
        help="Tasks to evaluate. Default: eurosat gtsrb dtd.",
    )

    parser.add_argument(
        "--target_tasks",
        type=str,
        nargs="+",
        default=DEFAULT_TARGET_TASKS,
        choices=list(TASKS.keys()),
        help="Tasks used to compute target_avg.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="/root/autodl-tmp/results/clip_merge_eval",
        help="Directory to save evaluation results.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Image batch size.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional sample limit per task for quick testing. Use no limit for final results.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device.",
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Model dtype.",
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Dataloader workers.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing per-model result files and skip completed tasks.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-evaluation even if previous results exist.",
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    if args.device == "cpu" and args.dtype != "float32":
        print("[Warning] CPU device detected. Switching dtype to float32.")
        args.dtype = "float32"

    if args.dtype == "float16":
        dtype = torch.float16
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    model_registry = parse_model_args(args.models)

    print("=" * 80)
    print("CLIP Merge Evaluation with Resume Support")
    print("=" * 80)
    print(f"Base CLIP dir : {args.base_clip_dir}")
    print(f"Tasks         : {args.tasks}")
    print(f"Target tasks  : {args.target_tasks}")
    print(f"Output dir    : {args.output_dir}")
    print(f"Batch size    : {args.batch_size}")
    print(f"Limit         : {args.limit}")
    print(f"Device        : {args.device}")
    print(f"Dtype         : {args.dtype}")
    print(f"Resume        : {args.resume}")
    print(f"Force         : {args.force}")
    print("=" * 80)

    ensure_dir(args.output_dir)

    processor = CLIPProcessor.from_pretrained(args.base_clip_dir)

    all_model_summaries = []

    for model_name, model_path in model_registry.items():
        if not os.path.exists(model_path):
            print("")
            print("=" * 80)
            print(f"[Skip] Model path does not exist: {model_name}")
            print(f"[Path] {model_path}")
            print("=" * 80)
            continue

        print("")
        print("#" * 80)
        print(f"[Evaluate model] {model_name}")
        print(f"[Path] {model_path}")
        print("#" * 80)

        existing_results = []

        if args.resume and not args.force:
            existing_results = load_existing_results(args.output_dir, model_name)

        completed_task_to_result = {
            item["task"]: item
            for item in existing_results
            if "task" in item and "accuracy" in item
        }

        results = []

        for task_name in args.tasks:
            if task_name in completed_task_to_result:
                print("")
                print("=" * 80)
                print(f"[Resume] Skip completed task: model={model_name}, task={task_name}")
                print(f"[Existing acc] {completed_task_to_result[task_name]['accuracy']:.4f}")
                print("=" * 80)
                results.append(completed_task_to_result[task_name])

        tasks_to_run = [
            task_name
            for task_name in args.tasks
            if task_name not in completed_task_to_result
        ]

        if len(tasks_to_run) == 0:
            print("")
            print("=" * 80)
            print(f"[Resume] All requested tasks already completed for model: {model_name}")
            print("=" * 80)

            summary = compute_summary(results, args.target_tasks)

        else:
            model = load_clip_for_eval(
                model_dir=model_path,
                base_clip_dir=args.base_clip_dir,
                device=args.device,
                dtype=dtype,
            )

            for task_name in tasks_to_run:
                result = evaluate_one_task(
                    model=model,
                    processor=processor,
                    task_name=task_name,
                    batch_size=args.batch_size,
                    device=args.device,
                    limit=args.limit,
                    num_workers=args.num_workers,
                )

                results.append(result)

                task_order = {task: idx for idx, task in enumerate(args.tasks)}
                results = sorted(results, key=lambda x: task_order.get(x["task"], 999))

                partial_summary = compute_summary(results, args.target_tasks)

                save_results(
                    output_dir=args.output_dir,
                    model_name=model_name,
                    model_path=model_path,
                    results=results,
                    summary=partial_summary,
                )

                print("")
                print("=" * 80)
                print(f"[Checkpoint saved] model={model_name}, finished task={task_name}")
                print("=" * 80)

            summary = compute_summary(results, args.target_tasks)

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print("")
        print("=" * 80)
        print(f"[Summary] {model_name}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("=" * 80)

        save_results(
            output_dir=args.output_dir,
            model_name=model_name,
            model_path=model_path,
            results=results,
            summary=summary,
        )

        row = {
            "model_name": model_name,
            "model_path": model_path,
            "target_avg": summary.get("target_avg"),
            "non_target_avg": summary.get("non_target_avg"),
            "all_avg": summary.get("all_avg"),
        }

        task_to_acc = {item["task"]: item["accuracy"] for item in results}
        for task_name in args.tasks:
            row[task_name] = task_to_acc.get(task_name)

        all_model_summaries.append(row)

        save_global_summary(
            output_dir=args.output_dir,
            rows=all_model_summaries,
            tasks=args.tasks,
        )

    print("")
    print("=" * 80)
    print("[All Done]")
    print(f"Results saved under: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()