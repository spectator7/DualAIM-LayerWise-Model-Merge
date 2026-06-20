#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TinyLlama HV-Gain evaluation script: compact core version.

Core idea:
1. Evaluate reference models and merged models task by task.
2. Save raw results after every completed task.
3. Resume from existing raw results if interrupted.
4. Aggregate task metrics into 4 objective dimensions:
   - Commonsense
   - MathLight
   - Code
   - Language
5. Compute HV Gain of each merged model against the reference population.

Recommended for TinyLlama 1.1B:
- Avoid using HumanEval / MATH / MMLU as main HV objectives because they often suffer
  from floor effects on 1.1B models.
- Use compact but discriminative tasks first.
"""

import csv
import inspect
import json
import os
import time
from collections import OrderedDict
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from lm_eval.evaluator import simple_evaluate


# =========================================================
# User config: edit this section only
# =========================================================

# Models used as the reference population for HV Gain.
REFERENCE_MODELS = {
    "base": r"/root/autodl-tmp/models/tinyllama/TinyLlama-1.1B-base",
    "chat": r"/root/autodl-tmp/models/tinyllama/TinyLlama-1.1B-Chat-v1.0",
    "mathcode": r"/root/autodl-tmp/models/tinyllama/TinyLlama-1.1B-MathCode",

    
}

# Models you want to compare.
EVAL_MODELS = {
    "merge_TA": r"/root/autodl-tmp/models/tinyllama/TinyLlama-dot-v2.0-TA",
    "AIM": r"/root/autodl-tmp/models/tinyllama/TinyLlama-AIM-dot-v2.0-TA",
    "DualAIM":r"/root/autodl-tmp/models/DualAIM/TinyLlama-dot-v2.0-TA",
    "FixedOmegeAIM":r"/root/autodl-tmp/models/DualAIM/TinyLlama-TA-fixed-omega",
    "NoDualAIM":r"/root/autodl-tmp/models/DualAIM/TinyLlama-TA-NoDual",
}

OUTPUT_DIR = r"/root/autodl-tmp/eval_results/tinyllama_hv_core_eval"
OVERWRITE_OUTPUT_DIR = False
RESUME_IF_POSSIBLE = True
SKIP_COMPLETED_MODELS = True
CONTINUE_ON_ERROR = True

# If True, task-level failures are saved and the script continues to the next task.
# This is useful because lm-eval task names can differ slightly across versions.
CONTINUE_ON_TASK_ERROR = True

# HuggingFace backend settings.
DEVICE = "cuda:0"
DTYPE = "bfloat16"  # "float32", "float16", or "bfloat16"
TRUST_REMOTE_CODE = True
APPLY_CHAT_TEMPLATE = False

# Default runtime settings.
# Each model is evaluated one task at a time, and each task can override these.
BATCH_SIZE_DEFAULT = "auto"

# For first-round TinyLlama experiments, use a compact 7-task suite.
# This is much faster and less noisy than HumanEval / MATH / MMLU as main objectives.
TASK_RUNTIME_OVERRIDES = {
    "HellaSwag": {
        "batch_size": 32,
        "gen_kwargs": {},
    },
    "PIQA": {
        "batch_size": 64,
        "gen_kwargs": {},
    },
    "ARC-Challenge": {
        "batch_size": 64,
        "gen_kwargs": {},
    },
    "GSM8K": {
        "batch_size": 4,
        "gen_kwargs": {"max_new_tokens": 256},
    },
    "MathQA": {
        "batch_size": 32,
        "gen_kwargs": {},
    },
    "MBPP": {
        "batch_size": 4,
        "gen_kwargs": {},
    },
    "LAMBADA": {
        "batch_size": 32,
        "gen_kwargs": {},
    },
}

# Default generation settings for generative tasks.
GEN_KWARGS_DEFAULT = {
    "do_sample": False,
    "temperature": 0.0,
    "top_p": 1.0,
}

# Seeds are optional because different lm-eval versions expose different names.
# The script only passes supported seed arguments.
SEED = 42

# Global default limit. Set to None for full evaluation.
LIMIT = None

# Per-task limit override. If a task name appears here, it overrides LIMIT only for that task.
# For quick first-round screening, use partial limits. For final numbers, set these to None.
TASK_LIMIT_OVERRIDES = {
    "HellaSwag": 1000,
    "PIQA": None,
    "ARC-Challenge": None,
    "GSM8K": 300,
    "MathQA": 1000,
    "MBPP": None,
    "LAMBADA": 1000,
}

# Extra model_args appended to pretrained=...,dtype=...
# Example: MODEL_ARGS_EXTRA = "max_length=2048"
MODEL_ARGS_EXTRA = ""

# Optional: set a clean integer string if you saw:
# "libgomp: Invalid value for environment variable OMP_NUM_THREADS".
FORCE_OMP_NUM_THREADS = "4"


# =========================================================
# Core tasks and HV objective definition
# =========================================================

# These are display names used by this script.
PAPER_METRIC_NAMES = [
    "HellaSwag",
    "PIQA",
    "ARC-Challenge",
    "GSM8K",
    "MathQA",
    "MBPP",
    "LAMBADA",
]

# HV is computed on objective dimensions, not on all raw task metrics directly.
# This avoids overly high-dimensional and unstable HV when the model population is small.
HV_OBJECTIVE_SPECS = OrderedDict([
    ("Commonsense", ["HellaSwag", "PIQA", "ARC-Challenge"]),
    ("MathLight", ["GSM8K", "MathQA"]),
    ("Code", ["MBPP"]),
    ("Language", ["LAMBADA"]),
])

HV_OBJECTIVE_NAMES = list(HV_OBJECTIVE_SPECS.keys())

# Task aliases are included because lm-eval task names can differ by version.
# The script will try names in order until one works.
TASK_SPECS = OrderedDict([
    (
        "HellaSwag",
        {
            "task_names": ["hellaswag"],
            "metric_candidates": [
                "acc_norm,none",
                "acc_norm",
                "acc,none",
                "acc",
            ],
        },
    ),
    (
        "PIQA",
        {
            "task_names": ["piqa"],
            "metric_candidates": [
                "acc,none",
                "acc",
                "acc_norm,none",
                "acc_norm",
            ],
        },
    ),
    (
        "ARC-Challenge",
        {
            "task_names": ["arc_challenge"],
            "metric_candidates": [
                "acc_norm,none",
                "acc_norm",
                "acc,none",
                "acc",
            ],
        },
    ),
    (
        "GSM8K",
        {
            "task_names": ["gsm8k"],
            "metric_candidates": [
                "exact_match,strict-match",
                "exact_match,flexible-extract",
                "exact_match,get-answer",
                "exact_match,none",
                "exact_match",
                "acc,none",
                "acc",
            ],
        },
    ),
    (
        "MathQA",
        {
            "task_names": ["mathqa"],
            "metric_candidates": [
                "acc_norm,none",
                "acc_norm",
                "acc,none",
                "acc",
            ],
        },
    ),
    (
        "MBPP",
        {
            "task_names": ["mbpp"],
            "metric_candidates": [
                "pass@1,none",
                "pass@1",
                "pass_at_1,none",
                "pass_at_1",
                "exact_match,none",
                "exact_match",
            ],
        },
    ),
    (
        "LAMBADA",
        {
            "task_names": ["lambada_openai", "lambada_standard", "lambada"],
            "metric_candidates": [
                "acc,none",
                "acc",
                "acc_norm,none",
                "acc_norm",
            ],
        },
    ),
])


# =========================================================
# Paths / constants
# =========================================================

PROGRESS_JSON = "progress.json"
SUMMARY_CSV = "summary.csv"
SUMMARY_JSON = "summary.json"
FAILED_JSON = "failed_models.json"
FAILED_TASKS_JSON = "failed_tasks.json"


# =========================================================
# Helper functions
# =========================================================

def configure_env():
    if FORCE_OMP_NUM_THREADS is not None:
        os.environ["OMP_NUM_THREADS"] = str(FORCE_OMP_NUM_THREADS)

    # Required by code-generation tasks in many lm-eval versions.
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")

    # Avoid excessive tokenizer warnings.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return obj.item()
        except Exception:
            pass
    return repr(obj)


def atomic_json_dump(obj: Any, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def prepare_output_dir(path: str, overwrite: bool, resume: bool):
    path = os.path.normpath(path)
    if not os.path.isdir(path):
        ensure_dir(path)
        return

    has_files = bool(os.listdir(path))
    if not has_files:
        return

    if resume:
        print(f"[Resume] Reusing existing output directory: {path}")
        return

    if overwrite:
        print(f"[Output] Clearing existing output directory: {path}")
        for root, dirs, files in os.walk(path, topdown=False):
            for file in files:
                os.remove(os.path.join(root, file))
            for d in dirs:
                os.rmdir(os.path.join(root, d))
        return

    raise FileExistsError(
        f"Output directory already exists and is not empty:\n{path}\n"
        "Set RESUME_IF_POSSIBLE=True to continue, or OVERWRITE_OUTPUT_DIR=True to clear it."
    )


def build_model_args(pretrained_path: str) -> str:
    parts = [
        f"pretrained={pretrained_path}",
        f"dtype={DTYPE}",
    ]
    if TRUST_REMOTE_CODE:
        parts.append("trust_remote_code=True")
    if MODEL_ARGS_EXTRA.strip():
        parts.append(MODEL_ARGS_EXTRA.strip())
    return ",".join(parts)


def find_metric_value(task_result: Dict[str, Any], candidates: List[str]) -> float:
    # Exact match first.
    for key in candidates:
        if key in task_result:
            return float(task_result[key])

    # Prefix match for lm-eval variants such as "pass@1,create_test".
    for key, value in task_result.items():
        for cand in candidates:
            prefix = cand.split(",")[0]
            if key.startswith(prefix):
                return float(value)

    raise KeyError(
        f"Cannot find any of these metrics: {candidates}. "
        f"Available keys: {list(task_result.keys())}"
    )


def normalize_score(x: float) -> float:
    # Raw lm-eval metrics are usually in [0, 1].
    # This script stores table values as percentages, so convert back for HV.
    return x / 100.0 if x > 1.0 else x


def denormalize_for_table(x: float) -> float:
    return x * 100.0 if x <= 1.0 else x


def safe_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / float(len(values))


def dominates(a: List[float], b: List[float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_filter(points: List[List[float]]) -> List[List[float]]:
    kept = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i != j and dominates(q, p):
                dominated = True
                break
        if not dominated:
            kept.append(p)
    return kept


def hypervolume_from_origin(points: List[List[float]]) -> float:
    """
    Exact inclusion-exclusion HV for a small number of points and dimensions.
    Reference point is the origin. All objectives must be higher-is-better in [0, 1].

    This is suitable here because the population is small:
    base / chat / mathcode / a few merged models.
    """
    if not points:
        return 0.0

    pts = pareto_filter(points)
    n = len(pts)
    hv = 0.0

    for mask in range(1, 1 << n):
        mins = None
        bits = 0

        for i in range(n):
            if (mask >> i) & 1:
                bits += 1
                if mins is None:
                    mins = pts[i][:]
                else:
                    mins = [min(a, b) for a, b in zip(mins, pts[i])]

        vol = 1.0
        for v in mins:
            vol *= max(0.0, v)

        hv += vol if bits % 2 == 1 else -vol

    return hv


def hv_gain(reference_points: List[List[float]], merged_point: List[float]) -> float:
    """
    Returns normalized HV Gain:
        (HV(reference + merged) - HV(reference)) ** (1 / num_objectives)

    The root makes values easier to compare across objective dimensionality.
    """
    d = len(merged_point)
    hv_before = hypervolume_from_origin(reference_points)
    hv_after = hypervolume_from_origin(reference_points + [merged_point])
    delta = max(0.0, hv_after - hv_before)
    return delta ** (1.0 / d)


def raw_result_path(output_dir: str, model_name: str) -> str:
    return os.path.join(output_dir, f"{model_name}_raw.json")


def file_exists_and_valid_json(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        return False


def load_json(path: str, default: Any) -> Any:
    if not os.path.isfile(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def has_all_paper_metrics(metric_row: Optional[Dict[str, float]]) -> bool:
    if not isinstance(metric_row, dict):
        return False
    return all(name in metric_row for name in PAPER_METRIC_NAMES)


def extract_available_metrics(raw_data: Dict) -> Dict[str, float]:
    out = {}
    task_results = raw_data.get("results", {})

    for display_name, spec in TASK_SPECS.items():
        aliases = spec["task_names"]
        matched_task_name = None

        for task_name in aliases:
            if task_name in task_results:
                matched_task_name = task_name
                break

        if matched_task_name is None:
            continue

        try:
            metric_value = find_metric_value(
                task_results[matched_task_name],
                spec["metric_candidates"],
            )
            out[display_name] = denormalize_for_table(metric_value)
        except Exception:
            continue

    return out


def compute_objectives(metric_row: Dict[str, float]) -> Dict[str, float]:
    """
    Compute objective values from task metrics.
    Stored objective values are percentages for readability.
    HV conversion happens later in to_hv_point_from_objectives().
    """
    objectives = {}

    for objective_name, metric_names in HV_OBJECTIVE_SPECS.items():
        values = []
        for metric_name in metric_names:
            if metric_name not in metric_row:
                continue
            values.append(normalize_score(metric_row[metric_name]))

        if len(values) == len(metric_names):
            objectives[objective_name] = denormalize_for_table(safe_mean(values))

    return objectives


def has_all_objectives(objective_row: Optional[Dict[str, float]]) -> bool:
    if not isinstance(objective_row, dict):
        return False
    return all(name in objective_row for name in HV_OBJECTIVE_NAMES)


def to_hv_point_from_objectives(objective_row: Dict[str, float]) -> List[float]:
    return [normalize_score(objective_row[name]) for name in HV_OBJECTIVE_NAMES]


def write_summary_csv(rows: List[Dict[str, Any]], path: str):
    fieldnames = (
        [
            "model_name",
            "model_path",
            "is_reference",
            "status",
            "completed_tasks",
        ]
        + PAPER_METRIC_NAMES
        + HV_OBJECTIVE_NAMES
        + [
            "HV_Gain",
            "last_update",
        ]
    )

    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_gen_kwargs(gen_kwargs: Dict[str, Any]) -> str:
    items = []
    for k, v in gen_kwargs.items():
        if isinstance(v, bool):
            v = str(v).lower()
        items.append(f"{k}={v}")
    return ",".join(items)


def get_task_runtime(display_name: str) -> Tuple[Any, Dict[str, Any], Optional[int]]:
    override = TASK_RUNTIME_OVERRIDES.get(display_name, {})
    batch_size = override.get("batch_size", BATCH_SIZE_DEFAULT)

    gen_kwargs = dict(GEN_KWARGS_DEFAULT)
    gen_kwargs.update(override.get("gen_kwargs", {}))

    limit = TASK_LIMIT_OVERRIDES.get(display_name, LIMIT)
    return batch_size, gen_kwargs, limit


def make_empty_aggregate(model_name: str, model_path: str) -> Dict[str, Any]:
    return {
        "_meta": {
            "model_name": model_name,
            "model_path": model_path,
            "saved_at": now_str(),
        },
        "results": {},
        "configs": {},
        "versions": {},
        "n-shot": {},
        "completed_display_tasks": [],
        "task_runs": {},
        "failed_task_runs": {},
    }


def merge_task_result_into_aggregate(
    aggregate: Dict[str, Any],
    display_name: str,
    used_task_name: str,
    single_result: Dict[str, Any],
    batch_size: Any,
    gen_kwargs: Dict[str, Any],
    limit: Optional[int],
):
    aggregate.setdefault("results", {}).update(single_result.get("results", {}))
    aggregate.setdefault("configs", {}).update(to_jsonable(single_result.get("configs", {})))
    aggregate.setdefault("versions", {}).update(to_jsonable(single_result.get("versions", {})))
    aggregate.setdefault("n-shot", {}).update(to_jsonable(single_result.get("n-shot", {})))

    aggregate.setdefault("task_runs", {})[display_name] = {
        "used_task_name": used_task_name,
        "batch_size": batch_size,
        "gen_kwargs": gen_kwargs,
        "limit": limit,
        "saved_at": now_str(),
    }

    # If this task previously failed, clear its failure after success.
    failed_task_runs = aggregate.setdefault("failed_task_runs", {})
    if display_name in failed_task_runs:
        del failed_task_runs[display_name]

    completed = aggregate.setdefault("completed_display_tasks", [])
    if display_name not in completed:
        completed.append(display_name)

    aggregate["_meta"]["saved_at"] = now_str()


def mark_task_failed_in_aggregate(
    aggregate: Dict[str, Any],
    display_name: str,
    error_message: str,
):
    aggregate.setdefault("failed_task_runs", {})[display_name] = {
        "error": error_message,
        "saved_at": now_str(),
    }
    aggregate["_meta"]["saved_at"] = now_str()


def get_completed_display_tasks(aggregate: Optional[Dict[str, Any]]) -> Set[str]:
    if not isinstance(aggregate, dict):
        return set()
    completed = aggregate.get("completed_display_tasks", [])
    if isinstance(completed, list):
        return set(completed)
    return set()


def get_failed_display_tasks(aggregate: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(aggregate, dict):
        return {}
    failed = aggregate.get("failed_task_runs", {})
    if isinstance(failed, dict):
        return failed
    return {}


def build_summary_rows(
    all_models: Dict[str, str],
    reference_models: Dict[str, str],
    eval_models: Dict[str, str],
    metrics_by_model: Dict[str, Dict[str, float]],
    objectives_by_model: Dict[str, Dict[str, float]],
    status_by_model: Dict[str, str],
    failed_by_model: Dict[str, str],
    completed_tasks_by_model: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    rows = []

    reference_ready = all(
        has_all_objectives(objectives_by_model.get(name))
        for name in reference_models
    )

    reference_points = []
    if reference_ready:
        reference_points = [
            to_hv_point_from_objectives(objectives_by_model[name])
            for name in reference_models.keys()
        ]

    ordered_names = list(reference_models.keys()) + list(eval_models.keys())

    for model_name in ordered_names:
        is_reference = model_name in reference_models
        status = status_by_model.get(model_name, "pending")
        metric_row = metrics_by_model.get(model_name, {})
        objective_row = objectives_by_model.get(model_name, {})
        completed = completed_tasks_by_model.get(model_name, [])

        row = {
            "model_name": model_name,
            "model_path": all_models[model_name],
            "is_reference": is_reference,
            "status": status,
            "completed_tasks": ", ".join(completed),
            "HV_Gain": "",
            "last_update": now_str(),
        }

        for metric_name in PAPER_METRIC_NAMES:
            row[metric_name] = ""
            if metric_name in metric_row:
                row[metric_name] = round(metric_row[metric_name], 4)

        for objective_name in HV_OBJECTIVE_NAMES:
            row[objective_name] = ""
            if objective_name in objective_row:
                row[objective_name] = round(objective_row[objective_name], 4)

        if (not is_reference) and reference_ready and has_all_objectives(objective_row):
            gain = hv_gain(reference_points, to_hv_point_from_objectives(objective_row))
            row["HV_Gain"] = round(gain, 6)

        if model_name in failed_by_model:
            row["status"] = f"failed: {failed_by_model[model_name]}"

        rows.append(row)

    return rows


def save_progress(
    output_dir: str,
    all_models: Dict[str, str],
    metrics_by_model: Dict[str, Dict[str, float]],
    objectives_by_model: Dict[str, Dict[str, float]],
    status_by_model: Dict[str, str],
    failed_by_model: Dict[str, str],
    failed_tasks_by_model: Dict[str, Dict[str, Any]],
    reference_models: Dict[str, str],
    eval_models: Dict[str, str],
    completed_tasks_by_model: Dict[str, List[str]],
):
    progress = {
        "saved_at": now_str(),
        "metrics_by_model": metrics_by_model,
        "objectives_by_model": objectives_by_model,
        "status_by_model": status_by_model,
        "failed_by_model": failed_by_model,
        "failed_tasks_by_model": failed_tasks_by_model,
        "completed_tasks_by_model": completed_tasks_by_model,
        "all_models": all_models,
        "paper_metric_names": PAPER_METRIC_NAMES,
        "hv_objective_specs": HV_OBJECTIVE_SPECS,
    }

    atomic_json_dump(progress, os.path.join(output_dir, PROGRESS_JSON))
    atomic_json_dump(failed_by_model, os.path.join(output_dir, FAILED_JSON))
    atomic_json_dump(failed_tasks_by_model, os.path.join(output_dir, FAILED_TASKS_JSON))

    rows = build_summary_rows(
        all_models=all_models,
        reference_models=reference_models,
        eval_models=eval_models,
        metrics_by_model=metrics_by_model,
        objectives_by_model=objectives_by_model,
        status_by_model=status_by_model,
        failed_by_model=failed_by_model,
        completed_tasks_by_model=completed_tasks_by_model,
    )

    write_summary_csv(rows, os.path.join(output_dir, SUMMARY_CSV))
    atomic_json_dump(rows, os.path.join(output_dir, SUMMARY_JSON))


def try_load_existing_result(output_dir: str, model_name: str) -> Optional[Dict[str, Any]]:
    path = raw_result_path(output_dir, model_name)
    if not file_exists_and_valid_json(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_simple_evaluate_signature() -> Set[str]:
    try:
        return set(inspect.signature(simple_evaluate).parameters.keys())
    except Exception:
        return set()


def inject_supported_seed_args(kwargs: Dict[str, Any], supported_params: Set[str]):
    if "seed" in supported_params:
        kwargs["seed"] = SEED
        return

    mapping = {
        "random_seed": SEED,
        "numpy_random_seed": SEED,
        "torch_random_seed": SEED,
        "fewshot_random_seed": SEED,
    }

    for key, value in mapping.items():
        if key in supported_params:
            kwargs[key] = value


def filter_kwargs_for_simple_evaluate(
    kwargs: Dict[str, Any],
    supported_params: Set[str],
) -> Dict[str, Any]:
    if not supported_params:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in supported_params}


def run_simple_evaluate_for_task_name(
    model_name: str,
    model_path: str,
    display_name: str,
    task_name: str,
    supported_params: Set[str],
) -> Dict[str, Any]:
    batch_size, gen_kwargs, limit = get_task_runtime(display_name)

    kwargs: Dict[str, Any] = {
        "model": "hf",
        "model_args": build_model_args(model_path),
        "tasks": [task_name],
        "device": DEVICE,
        "batch_size": batch_size,
        "confirm_run_unsafe_code": True,
        "apply_chat_template": APPLY_CHAT_TEMPLATE,
        "log_samples": False,
    }

    if gen_kwargs:
        kwargs["gen_kwargs"] = format_gen_kwargs(gen_kwargs)
    if limit is not None:
        kwargs["limit"] = limit

    inject_supported_seed_args(kwargs, supported_params)
    kwargs = filter_kwargs_for_simple_evaluate(kwargs, supported_params)

    print(f"\n{'=' * 80}")
    print(f"Evaluating model: {model_name}")
    print(f"Display task: {display_name}")
    print(f"lm-eval task: {task_name}")
    print(f"Path: {model_path}")
    print(f"Batch size: {batch_size}")
    print(f"Task limit: {limit}")
    print(f"Gen kwargs: {gen_kwargs}")
    print(f"simple_evaluate kwargs: {sorted(list(kwargs.keys()))}")
    print(f"{'=' * 80}")

    start = time.time()
    results = simple_evaluate(**kwargs)
    elapsed = time.time() - start

    print(f"Task done: {display_name} ({task_name})")
    print(f"Elapsed: {elapsed / 60:.2f} min")

    return results


def run_one_task(
    model_name: str,
    model_path: str,
    display_name: str,
    spec: Dict[str, Any],
    supported_params: Set[str],
) -> Tuple[Dict[str, Any], str]:
    task_names = spec["task_names"]
    last_error = None

    for task_name in task_names:
        try:
            result = run_simple_evaluate_for_task_name(
                model_name=model_name,
                model_path=model_path,
                display_name=display_name,
                task_name=task_name,
                supported_params=supported_params,
            )
            return result, task_name
        except Exception as e:
            last_error = e
            print(f"[Warning] {model_name} / {display_name} with task name '{task_name}' failed: {repr(e)}")

            # Continue to the next alias. This mainly helps LAMBADA naming differences.
            continue

    raise RuntimeError(
        f"All lm-eval task aliases failed for {display_name}: {task_names}. "
        f"Last error: {repr(last_error)}"
    )


def save_aggregate_raw(output_dir: str, model_name: str, aggregate: Dict[str, Any]):
    raw_path = raw_result_path(output_dir, model_name)
    atomic_json_dump(aggregate, raw_path)


def print_run_header():
    print("========== TinyLlama compact HV-Gain evaluation ==========")
    print("Reference models for HV Gain:")
    for name, path in REFERENCE_MODELS.items():
        print(f"  - {name}: {path}")
    print("Models to compare:")
    for name, path in EVAL_MODELS.items():
        print(f"  - {name}: {path}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Resume mode: {RESUME_IF_POSSIBLE}")
    print(f"Skip completed models: {SKIP_COMPLETED_MODELS}")
    print(f"Default batch size: {BATCH_SIZE_DEFAULT}")
    print(f"Global default limit: {LIMIT}")
    print("\nCore tasks:")
    for display_name in PAPER_METRIC_NAMES:
        bs, gk, task_limit = get_task_runtime(display_name)
        aliases = TASK_SPECS[display_name]["task_names"]
        print(
            f"  - {display_name}: aliases={aliases}, "
            f"batch_size={bs}, limit={task_limit}, gen_kwargs={gk}"
        )
    print("\nHV objectives:")
    for obj_name, metric_names in HV_OBJECTIVE_SPECS.items():
        print(f"  - {obj_name}: {metric_names}")
    print("==========================================================")


def main():
    configure_env()
    prepare_output_dir(OUTPUT_DIR, OVERWRITE_OUTPUT_DIR, RESUME_IF_POSSIBLE)

    supported_params = get_simple_evaluate_signature()
    print(f"[Info] simple_evaluate supported params: {sorted(list(supported_params))}")

    all_models = {}
    all_models.update(REFERENCE_MODELS)
    all_models.update(EVAL_MODELS)

    progress_path = os.path.join(OUTPUT_DIR, PROGRESS_JSON)
    old_progress = load_json(progress_path, {}) if RESUME_IF_POSSIBLE else {}

    metrics_by_model = old_progress.get("metrics_by_model", {}) if isinstance(old_progress, dict) else {}
    objectives_by_model = old_progress.get("objectives_by_model", {}) if isinstance(old_progress, dict) else {}
    status_by_model = old_progress.get("status_by_model", {}) if isinstance(old_progress, dict) else {}
    failed_by_model = old_progress.get("failed_by_model", {}) if isinstance(old_progress, dict) else {}
    failed_tasks_by_model = old_progress.get("failed_tasks_by_model", {}) if isinstance(old_progress, dict) else {}
    completed_tasks_by_model = old_progress.get("completed_tasks_by_model", {}) if isinstance(old_progress, dict) else {}

    print_run_header()

    ordered_names = list(REFERENCE_MODELS.keys()) + list(EVAL_MODELS.keys())

    # Sync any raw files already on disk.
    for model_name in ordered_names:
        existing = try_load_existing_result(OUTPUT_DIR, model_name)
        if existing is None:
            continue

        metric_row = extract_available_metrics(existing)
        objective_row = compute_objectives(metric_row)

        metrics_by_model[model_name] = metric_row
        objectives_by_model[model_name] = objective_row
        completed_tasks_by_model[model_name] = sorted(list(get_completed_display_tasks(existing)))
        failed_tasks_by_model[model_name] = get_failed_display_tasks(existing)

        if has_all_paper_metrics(metric_row):
            status_by_model[model_name] = "done"
        else:
            status_by_model[model_name] = (
                f"partial ({len(completed_tasks_by_model[model_name])}/{len(PAPER_METRIC_NAMES)})"
            )

        print(f"[Resume] Loaded existing raw result for {model_name}: {status_by_model[model_name]}")

    save_progress(
        output_dir=OUTPUT_DIR,
        all_models=all_models,
        metrics_by_model=metrics_by_model,
        objectives_by_model=objectives_by_model,
        status_by_model=status_by_model,
        failed_by_model=failed_by_model,
        failed_tasks_by_model=failed_tasks_by_model,
        reference_models=REFERENCE_MODELS,
        eval_models=EVAL_MODELS,
        completed_tasks_by_model=completed_tasks_by_model,
    )

    for model_name in ordered_names:
        model_path = all_models[model_name]

        existing = try_load_existing_result(OUTPUT_DIR, model_name)
        aggregate = existing if isinstance(existing, dict) else make_empty_aggregate(model_name, model_path)
        completed_tasks = get_completed_display_tasks(aggregate)

        if SKIP_COMPLETED_MODELS and len(completed_tasks) == len(PAPER_METRIC_NAMES):
            print(f"[Skip] {model_name} is already completed.")
            status_by_model[model_name] = "done"
            completed_tasks_by_model[model_name] = sorted(list(completed_tasks))
            continue

        for display_name, spec in TASK_SPECS.items():
            if display_name in completed_tasks:
                print(f"[Skip Task] {model_name} / {display_name} already completed.")
                continue

            status_by_model[model_name] = f"running ({len(completed_tasks)}/{len(PAPER_METRIC_NAMES)})"
            completed_tasks_by_model[model_name] = sorted(list(completed_tasks))

            save_progress(
                output_dir=OUTPUT_DIR,
                all_models=all_models,
                metrics_by_model=metrics_by_model,
                objectives_by_model=objectives_by_model,
                status_by_model=status_by_model,
                failed_by_model=failed_by_model,
                failed_tasks_by_model=failed_tasks_by_model,
                reference_models=REFERENCE_MODELS,
                eval_models=EVAL_MODELS,
                completed_tasks_by_model=completed_tasks_by_model,
            )

            try:
                single_result, used_task_name = run_one_task(
                    model_name=model_name,
                    model_path=model_path,
                    display_name=display_name,
                    spec=spec,
                    supported_params=supported_params,
                )

                batch_size, gen_kwargs, task_limit = get_task_runtime(display_name)

                merge_task_result_into_aggregate(
                    aggregate=aggregate,
                    display_name=display_name,
                    used_task_name=used_task_name,
                    single_result=single_result,
                    batch_size=batch_size,
                    gen_kwargs=gen_kwargs,
                    limit=task_limit,
                )

                save_aggregate_raw(OUTPUT_DIR, model_name, aggregate)

                completed_tasks = get_completed_display_tasks(aggregate)
                completed_tasks_by_model[model_name] = sorted(list(completed_tasks))

                metric_row = extract_available_metrics(aggregate)
                objective_row = compute_objectives(metric_row)

                metrics_by_model[model_name] = metric_row
                objectives_by_model[model_name] = objective_row
                failed_tasks_by_model[model_name] = get_failed_display_tasks(aggregate)

                if len(completed_tasks) == len(PAPER_METRIC_NAMES):
                    status_by_model[model_name] = "done"
                    if model_name in failed_by_model:
                        del failed_by_model[model_name]
                else:
                    status_by_model[model_name] = (
                        f"partial ({len(completed_tasks)}/{len(PAPER_METRIC_NAMES)})"
                    )

                save_progress(
                    output_dir=OUTPUT_DIR,
                    all_models=all_models,
                    metrics_by_model=metrics_by_model,
                    objectives_by_model=objectives_by_model,
                    status_by_model=status_by_model,
                    failed_by_model=failed_by_model,
                    failed_tasks_by_model=failed_tasks_by_model,
                    reference_models=REFERENCE_MODELS,
                    eval_models=EVAL_MODELS,
                    completed_tasks_by_model=completed_tasks_by_model,
                )

            except KeyboardInterrupt:
                completed_tasks_by_model[model_name] = sorted(list(completed_tasks))
                status_by_model[model_name] = (
                    f"interrupted ({len(completed_tasks)}/{len(PAPER_METRIC_NAMES)})"
                )
                failed_by_model[model_name] = "KeyboardInterrupt"

                save_aggregate_raw(OUTPUT_DIR, model_name, aggregate)

                save_progress(
                    output_dir=OUTPUT_DIR,
                    all_models=all_models,
                    metrics_by_model=metrics_by_model,
                    objectives_by_model=objectives_by_model,
                    status_by_model=status_by_model,
                    failed_by_model=failed_by_model,
                    failed_tasks_by_model=failed_tasks_by_model,
                    reference_models=REFERENCE_MODELS,
                    eval_models=EVAL_MODELS,
                    completed_tasks_by_model=completed_tasks_by_model,
                )

                print(
                    f"\n[Interrupted] Progress saved. "
                    f"Rerun the script to continue from {model_name} / {display_name}."
                )
                return

            except Exception as e:
                error_text = repr(e)
                print(f"[Error] {model_name} / {display_name} failed: {error_text}")

                mark_task_failed_in_aggregate(
                    aggregate=aggregate,
                    display_name=display_name,
                    error_message=error_text,
                )
                save_aggregate_raw(OUTPUT_DIR, model_name, aggregate)

                failed_tasks_by_model[model_name] = get_failed_display_tasks(aggregate)
                completed_tasks_by_model[model_name] = sorted(list(completed_tasks))

                metric_row = extract_available_metrics(aggregate)
                objective_row = compute_objectives(metric_row)

                metrics_by_model[model_name] = metric_row
                objectives_by_model[model_name] = objective_row

                if CONTINUE_ON_TASK_ERROR:
                    status_by_model[model_name] = (
                        f"partial_with_failed_tasks "
                        f"({len(completed_tasks)}/{len(PAPER_METRIC_NAMES)})"
                    )
                else:
                    status_by_model[model_name] = (
                        f"failed ({len(completed_tasks)}/{len(PAPER_METRIC_NAMES)})"
                    )
                    failed_by_model[model_name] = error_text

                save_progress(
                    output_dir=OUTPUT_DIR,
                    all_models=all_models,
                    metrics_by_model=metrics_by_model,
                    objectives_by_model=objectives_by_model,
                    status_by_model=status_by_model,
                    failed_by_model=failed_by_model,
                    failed_tasks_by_model=failed_tasks_by_model,
                    reference_models=REFERENCE_MODELS,
                    eval_models=EVAL_MODELS,
                    completed_tasks_by_model=completed_tasks_by_model,
                )

                if not CONTINUE_ON_ERROR or not CONTINUE_ON_TASK_ERROR:
                    raise

                # Continue to next task.
                continue

    print("\n========== Final Summary ==========")
    final_rows = build_summary_rows(
        all_models=all_models,
        reference_models=REFERENCE_MODELS,
        eval_models=EVAL_MODELS,
        metrics_by_model=metrics_by_model,
        objectives_by_model=objectives_by_model,
        status_by_model=status_by_model,
        failed_by_model=failed_by_model,
        completed_tasks_by_model=completed_tasks_by_model,
    )

    for row in final_rows:
        print(row)

    print("===================================")
    print(f"Saved progress JSON:      {os.path.join(OUTPUT_DIR, PROGRESS_JSON)}")
    print(f"Saved summary CSV:        {os.path.join(OUTPUT_DIR, SUMMARY_CSV)}")
    print(f"Saved summary JSON:       {os.path.join(OUTPUT_DIR, SUMMARY_JSON)}")
    print(f"Saved failed models JSON: {os.path.join(OUTPUT_DIR, FAILED_JSON)}")
    print(f"Saved failed tasks JSON:  {os.path.join(OUTPUT_DIR, FAILED_TASKS_JSON)}")


if __name__ == "__main__":
    main()
