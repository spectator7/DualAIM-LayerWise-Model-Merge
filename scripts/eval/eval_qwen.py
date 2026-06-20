import csv
import inspect
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from lm_eval.evaluator import simple_evaluate


# =========================================================
# User config: edit this section only
# =========================================================

# Models used as the reference population for HV Gain.
REFERENCE_MODELS = {
    "base": r"/root/autodl-tmp/models/pure_init/Qwen2.5-1.5B",
    "math": r"/root/autodl-tmp/models/pure_init/Qwen2.5-Math-1.5B",
    "instruct": r"/root/autodl-tmp/models/pure_init/Qwen2.5-1.5B-Instruct",
    "coder": r"/root/autodl-tmp/models/pure_init/Qwen2.5-Coder-1.5B",
}

# Models you want to compare.
EVAL_MODELS = {
    "dare_ta_i_c": r"/root/autodl-tmp/models/DARE_TA_0.1/DARE-TA-instruct-coder",
    "dare_ta_m_c": r"/root/autodl-tmp/models/DARE_TA_0.1/DARE-TA-math-coder",
    "dare_ta_m_c_i": r"/root/autodl-tmp/models/DARE_TA_0.1/DARE-TA-math-coder-instruct",
    "dare_ta_m_i": r"/root/autodl-tmp/models/DARE_TA_0.1/DARE-TA-math-instruct",
    "dare_ties_m_i": r"/root/autodl-tmp/models/DARE_TIES_0.1/DARE-TIES-math-instruct",
    "dare_ties_i_c": r"/root/autodl-tmp/models/DARE_TIES_0.1/DARE-TIES-instruct-coder",
    "dare_ties_m_c": r"/root/autodl-tmp/models/DARE_TIES_0.1/DARE-TIES-math-coder",
    "dare_ties_1_m_i_c": r"/root/autodl-tmp/models/DARE_TIES_0.1/DARE-TIES-math-instruct-coder",
    "dare_ta_i_c_aim": r"/root/autodl-tmp/models/DARE_TA_AIM_0.1/instruct-coder-aim",
    "dare_ta_m_c_aim": r"/root/autodl-tmp/models/DARE_TA_AIM_0.1/math-coder-aim",
    "dare_ta_m_i_c_aim": r"/root/autodl-tmp/models/DARE_TA_AIM_0.1/math-coder-instruct-aim",
    "dare_ta_m_i_aim": r"/root/autodl-tmp/models/DARE_TA_AIM_0.1/math-instruct-aim",
    "dare_ta_i_c_dual": r"/root/autodl-tmp/models/DualAIM/DARE-TA-instructcoder",
    "dare_ta_m_c_dual": r"/root/autodl-tmp/models/DualAIM/DARE-TA-mathcode",
    "dare_ta_m_i_c_dual": r"/root/autodl-tmp/models/DualAIM/DARE-TA-mathcodeinstruct",
    "dare_ta_m_i_dual": r"/root/autodl-tmp/models/DualAIM/DARE-TA-mathinstruct",
    "ta_i_c": r"/root/autodl-tmp/models/TA/TA-instruct-coder",
    "ta_m_i_c": r"/root/autodl-tmp/models/TA/TA-instruct-math-coder",
    "ta_m_c": r"/root/autodl-tmp/models/TA/TA-math-coder",
    "ta_m_i": r"/root/autodl-tmp/models/TA/TA-math-instruct",
    

}

OUTPUT_DIR = r"/root/autodl-tmp/eval_results/_eval"
OVERWRITE_OUTPUT_DIR = False
RESUME_IF_POSSIBLE = True
SKIP_COMPLETED_MODELS = True
CONTINUE_ON_ERROR = True

# HuggingFace backend settings
DEVICE = "cuda:0"
DTYPE = "bfloat16"  # "float32", "float16", or "bfloat16"
TRUST_REMOTE_CODE = True
APPLY_CHAT_TEMPLATE = False

# Default runtime settings.
# A model is evaluated one task at a time, and each task can override these.
BATCH_SIZE_DEFAULT = "auto"

# Conservative starting point for 1.5B on a 32GB GPU.
# You can freely add/remove entries here.
TASK_RUNTIME_OVERRIDES = {
    "HumanEval": {"batch_size": 16, "gen_kwargs": {}},
    "MBPP": {"batch_size": 16, "gen_kwargs": {}},
    "MMLU": {"batch_size": 64, "gen_kwargs": {}},
    "MATH": {"batch_size": 16, "gen_kwargs": {"max_new_tokens": 512}},
    "GSM8K": {"batch_size": 12, "gen_kwargs": {"max_new_tokens": 512}},
    "IFEval": {"batch_size": 16, "gen_kwargs": {"max_new_tokens": 512}},
}

# Default generation settings for generative tasks.
GEN_KWARGS_DEFAULT = {
    "do_sample": False,
    "temperature": 0.0,
    "top_p": 1.0,
}

# Seeds are optional because different lm-eval versions expose different names.
# The script will only pass supported seed arguments.
SEED = 42

# Global default limit. Set to None for full evaluation.
LIMIT = None

# Per-task limit override. If a task name appears here, it overrides LIMIT only for that task.
TASK_LIMIT_OVERRIDES = {
    "HumanEval": None,
    "MBPP": None,
    "MMLU": None,   # 跑完整 mmlu_stem
    "MATH": None,   # 跑完整 MATH-500（500题）
    "GSM8K": 500,
    "IFEval": 300,
}

MODEL_ARGS_EXTRA = ""

# Optional: set a clean integer string if you saw
# "libgomp: Invalid value for environment variable OMP_NUM_THREADS".
FORCE_OMP_NUM_THREADS = "4"

TASK_SPECS = {
    "HumanEval": {
        "task_name": "humaneval",
        "metric_candidates": ["pass@1", "pass@1,none"],
    },
    "MBPP": {
        "task_name": "mbpp",
        "metric_candidates": ["pass@1", "pass@1,none"],
    },
    "MMLU": {
        "task_name": "mmlu_stem",
        "metric_candidates": ["acc,none", "acc_norm,none", "acc"],
    },
    "MATH": {
        "task_name": "hendrycks_math500",
        "metric_candidates": [
            "exact_match,flexible-extract",
            "exact_match,strict-match",
            "exact_match",
            "acc,none",
            "acc",
        ],
    },
    "GSM8K": {
        "task_name": "gsm8k",
        "metric_candidates": [
            "exact_match,strict-match",
            "exact_match,flexible-extract",
            "exact_match",
            "acc,none",
            "acc",
        ],
    },
    "IFEval": {
        "task_name": "ifeval",
        "metric_candidates": [
            "prompt_level_strict_acc,none",
            "inst_level_strict_acc,none",
            "prompt_level_strict_acc",
            "inst_level_strict_acc",
        ],
    },
}

# =========================================================
# Paths / constants
# =========================================================

PROGRESS_JSON = "progress.json"
SUMMARY_CSV = "summary.csv"
SUMMARY_JSON = "summary.json"
FAILED_JSON = "failed_models.json"

PAPER_METRIC_NAMES = ["HumanEval", "MBPP", "MMLU", "MATH", "GSM8K", "IFEval"]


# =========================================================
# Helper functions
# =========================================================


def configure_env():
    if FORCE_OMP_NUM_THREADS is not None:
        os.environ["OMP_NUM_THREADS"] = str(FORCE_OMP_NUM_THREADS)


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


def atomic_json_dump(obj, path: str):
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


def find_metric_value(task_result: Dict[str, float], candidates: List[str]) -> float:
    for key in candidates:
        if key in task_result:
            return float(task_result[key])

    for key, value in task_result.items():
        for cand in candidates:
            prefix = cand.split(",")[0]
            if key.startswith(prefix):
                return float(value)

    raise KeyError(
        f"Cannot find any of these metrics: {candidates}. Available keys: {list(task_result.keys())}"
    )


def normalize_score(x: float) -> float:
    return x / 100.0 if x > 1.0 else x


def denormalize_for_table(x: float) -> float:
    return x * 100.0 if x <= 1.0 else x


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


def load_json(path: str, default):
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
        task_name = spec["task_name"]
        if task_name not in task_results:
            continue
        try:
            metric_value = find_metric_value(task_results[task_name], spec["metric_candidates"])
            out[display_name] = denormalize_for_table(metric_value)
        except Exception:
            continue
    return out


def to_hv_point(metric_row: Dict[str, float]) -> List[float]:
    ordered = [metric_row[name] for name in PAPER_METRIC_NAMES]
    return [normalize_score(x) for x in ordered]


def write_summary_csv(rows: List[Dict], path: str):
    fieldnames = [
        "model_name",
        "model_path",
        "is_reference",
        "status",
        "completed_tasks",
        "HumanEval",
        "MBPP",
        "MMLU",
        "MATH",
        "GSM8K",
        "IFEval",
        "HV_Gain",
        "last_update",
    ]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_gen_kwargs(gen_kwargs: Dict) -> str:
    items = []
    for k, v in gen_kwargs.items():
        if isinstance(v, bool):
            v = str(v).lower()
        items.append(f"{k}={v}")
    return ",".join(items)


def get_task_runtime(display_name: str) -> Tuple[object, Dict, Optional[int]]:
    override = TASK_RUNTIME_OVERRIDES.get(display_name, {})
    batch_size = override.get("batch_size", BATCH_SIZE_DEFAULT)

    gen_kwargs = dict(GEN_KWARGS_DEFAULT)
    gen_kwargs.update(override.get("gen_kwargs", {}))

    limit = TASK_LIMIT_OVERRIDES.get(display_name, LIMIT)
    return batch_size, gen_kwargs, limit


def make_empty_aggregate(model_name: str, model_path: str) -> Dict:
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
    }


def merge_task_result_into_aggregate(
    aggregate: Dict,
    display_name: str,
    task_name: str,
    single_result: Dict,
    batch_size,
    gen_kwargs: Dict,
    limit: Optional[int],
):
    aggregate.setdefault("results", {}).update(single_result.get("results", {}))
    aggregate.setdefault("configs", {}).update(to_jsonable(single_result.get("configs", {})))
    aggregate.setdefault("versions", {}).update(to_jsonable(single_result.get("versions", {})))
    aggregate.setdefault("n-shot", {}).update(to_jsonable(single_result.get("n-shot", {})))
    aggregate.setdefault("task_runs", {})[display_name] = {
        "task_name": task_name,
        "batch_size": batch_size,
        "gen_kwargs": gen_kwargs,
        "limit": limit,
        "saved_at": now_str(),
    }

    completed = aggregate.setdefault("completed_display_tasks", [])
    if display_name not in completed:
        completed.append(display_name)
    aggregate["_meta"]["saved_at"] = now_str()


def get_completed_display_tasks(aggregate: Optional[Dict]) -> Set[str]:
    if not isinstance(aggregate, dict):
        return set()
    completed = aggregate.get("completed_display_tasks", [])
    if isinstance(completed, list):
        return set(completed)
    return set()


def build_summary_rows(
    all_models: Dict[str, str],
    reference_models: Dict[str, str],
    eval_models: Dict[str, str],
    metrics_by_model: Dict[str, Dict[str, float]],
    status_by_model: Dict[str, str],
    failed_by_model: Dict[str, str],
    completed_tasks_by_model: Dict[str, List[str]],
) -> List[Dict]:
    rows = []

    reference_ready = all(has_all_paper_metrics(metrics_by_model.get(name)) for name in reference_models)
    reference_points = []
    if reference_ready:
        reference_points = [to_hv_point(metrics_by_model[name]) for name in reference_models.keys()]

    ordered_names = list(reference_models.keys()) + list(eval_models.keys())
    for model_name in ordered_names:
        is_reference = model_name in reference_models
        status = status_by_model.get(model_name, "pending")
        metric_row = metrics_by_model.get(model_name, {})
        completed = completed_tasks_by_model.get(model_name, [])

        row = {
            "model_name": model_name,
            "model_path": all_models[model_name],
            "is_reference": is_reference,
            "status": status,
            "completed_tasks": ", ".join(completed),
            "HumanEval": "",
            "MBPP": "",
            "MMLU": "",
            "MATH": "",
            "GSM8K": "",
            "IFEval": "",
            "HV_Gain": "",
            "last_update": now_str(),
        }

        for metric_name in PAPER_METRIC_NAMES:
            if metric_name in metric_row:
                row[metric_name] = round(metric_row[metric_name], 4)

        if (not is_reference) and reference_ready and has_all_paper_metrics(metric_row):
            gain = hv_gain(reference_points, to_hv_point(metric_row))
            row["HV_Gain"] = round(gain, 6)

        if model_name in failed_by_model:
            row["status"] = f"failed: {failed_by_model[model_name]}"

        rows.append(row)
    return rows


def save_progress(
    output_dir: str,
    all_models: Dict[str, str],
    metrics_by_model: Dict[str, Dict[str, float]],
    status_by_model: Dict[str, str],
    failed_by_model: Dict[str, str],
    reference_models: Dict[str, str],
    eval_models: Dict[str, str],
    completed_tasks_by_model: Dict[str, List[str]],
):
    progress = {
        "saved_at": now_str(),
        "metrics_by_model": metrics_by_model,
        "status_by_model": status_by_model,
        "failed_by_model": failed_by_model,
        "completed_tasks_by_model": completed_tasks_by_model,
        "all_models": all_models,
    }
    atomic_json_dump(progress, os.path.join(output_dir, PROGRESS_JSON))
    atomic_json_dump(failed_by_model, os.path.join(output_dir, FAILED_JSON))

    rows = build_summary_rows(
        all_models=all_models,
        reference_models=reference_models,
        eval_models=eval_models,
        metrics_by_model=metrics_by_model,
        status_by_model=status_by_model,
        failed_by_model=failed_by_model,
        completed_tasks_by_model=completed_tasks_by_model,
    )
    write_summary_csv(rows, os.path.join(output_dir, SUMMARY_CSV))
    atomic_json_dump(rows, os.path.join(output_dir, SUMMARY_JSON))


def try_load_existing_result(output_dir: str, model_name: str) -> Optional[Dict]:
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
    added_any = False
    for key, value in mapping.items():
        if key in supported_params:
            kwargs[key] = value
            added_any = True
    if added_any:
        return


def filter_kwargs_for_simple_evaluate(kwargs: Dict[str, Any], supported_params: Set[str]) -> Dict[str, Any]:
    if not supported_params:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in supported_params}


def run_one_task(
    model_name: str,
    model_path: str,
    display_name: str,
    spec: Dict,
    supported_params: Set[str],
) -> Dict:
    task_name = spec["task_name"]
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
    print(f"Task: {display_name} ({task_name})")
    print(f"Path: {model_path}")
    print(f"Batch size: {batch_size}")
    print(f"Task limit: {limit}")
    print(f"Gen kwargs: {gen_kwargs}")
    print(f"simple_evaluate kwargs: {sorted(list(kwargs.keys()))}")
    print(f"{'=' * 80}")

    start = time.time()
    results = simple_evaluate(**kwargs)
    elapsed = time.time() - start

    print(f"Task done: {display_name}")
    print(f"Elapsed: {elapsed / 60:.2f} min")
    return results


def save_aggregate_raw(output_dir: str, model_name: str, aggregate: Dict):
    raw_path = raw_result_path(output_dir, model_name)
    atomic_json_dump(aggregate, raw_path)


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
    status_by_model = old_progress.get("status_by_model", {}) if isinstance(old_progress, dict) else {}
    failed_by_model = old_progress.get("failed_by_model", {}) if isinstance(old_progress, dict) else {}
    completed_tasks_by_model = old_progress.get("completed_tasks_by_model", {}) if isinstance(old_progress, dict) else {}

    print("========== AIM-style multi-model evaluation (task-wise, resumable) ==========")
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
    print("Per-task overrides:")
    for display_name in PAPER_METRIC_NAMES:
        bs, gk, task_limit = get_task_runtime(display_name)
        print(f"  - {display_name}: batch_size={bs}, limit={task_limit}, gen_kwargs={gk}")
    print("=============================================================================")

    ordered_names = list(REFERENCE_MODELS.keys()) + list(EVAL_MODELS.keys())

    # Sync any raw files that already exist on disk.
    for model_name in ordered_names:
        existing = try_load_existing_result(OUTPUT_DIR, model_name)
        if existing is None:
            continue

        metrics_by_model[model_name] = extract_available_metrics(existing)
        completed_tasks_by_model[model_name] = sorted(list(get_completed_display_tasks(existing)))
        if has_all_paper_metrics(metrics_by_model[model_name]):
            status_by_model[model_name] = "done"
        else:
            status_by_model[model_name] = f"partial ({len(completed_tasks_by_model[model_name])}/{len(PAPER_METRIC_NAMES)})"
        print(f"[Resume] Loaded existing raw result for {model_name}: {status_by_model[model_name]}")

    save_progress(
        output_dir=OUTPUT_DIR,
        all_models=all_models,
        metrics_by_model=metrics_by_model,
        status_by_model=status_by_model,
        failed_by_model=failed_by_model,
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
                status_by_model=status_by_model,
                failed_by_model=failed_by_model,
                reference_models=REFERENCE_MODELS,
                eval_models=EVAL_MODELS,
                completed_tasks_by_model=completed_tasks_by_model,
            )

            try:
                single_result = run_one_task(model_name, model_path, display_name, spec, supported_params)
                batch_size, gen_kwargs, task_limit = get_task_runtime(display_name)
                merge_task_result_into_aggregate(
                    aggregate=aggregate,
                    display_name=display_name,
                    task_name=spec["task_name"],
                    single_result=single_result,
                    batch_size=batch_size,
                    gen_kwargs=gen_kwargs,
                    limit=task_limit,
                )
                save_aggregate_raw(OUTPUT_DIR, model_name, aggregate)

                completed_tasks = get_completed_display_tasks(aggregate)
                completed_tasks_by_model[model_name] = sorted(list(completed_tasks))
                metrics_by_model[model_name] = extract_available_metrics(aggregate)

                if len(completed_tasks) == len(PAPER_METRIC_NAMES):
                    status_by_model[model_name] = "done"
                    if model_name in failed_by_model:
                        del failed_by_model[model_name]
                else:
                    status_by_model[model_name] = f"partial ({len(completed_tasks)}/{len(PAPER_METRIC_NAMES)})"

                save_progress(
                    output_dir=OUTPUT_DIR,
                    all_models=all_models,
                    metrics_by_model=metrics_by_model,
                    status_by_model=status_by_model,
                    failed_by_model=failed_by_model,
                    reference_models=REFERENCE_MODELS,
                    eval_models=EVAL_MODELS,
                    completed_tasks_by_model=completed_tasks_by_model,
                )

            except KeyboardInterrupt:
                completed_tasks_by_model[model_name] = sorted(list(completed_tasks))
                status_by_model[model_name] = f"interrupted ({len(completed_tasks)}/{len(PAPER_METRIC_NAMES)})"
                failed_by_model[model_name] = "KeyboardInterrupt"
                save_aggregate_raw(OUTPUT_DIR, model_name, aggregate)
                save_progress(
                    output_dir=OUTPUT_DIR,
                    all_models=all_models,
                    metrics_by_model=metrics_by_model,
                    status_by_model=status_by_model,
                    failed_by_model=failed_by_model,
                    reference_models=REFERENCE_MODELS,
                    eval_models=EVAL_MODELS,
                    completed_tasks_by_model=completed_tasks_by_model,
                )
                print(f"\n[Interrupted] Progress saved. You can rerun the script to continue from {model_name} / {display_name}.")
                return

            except Exception as e:
                completed_tasks_by_model[model_name] = sorted(list(completed_tasks))
                status_by_model[model_name] = f"failed ({len(completed_tasks)}/{len(PAPER_METRIC_NAMES)})"
                failed_by_model[model_name] = repr(e)
                save_aggregate_raw(OUTPUT_DIR, model_name, aggregate)
                save_progress(
                    output_dir=OUTPUT_DIR,
                    all_models=all_models,
                    metrics_by_model=metrics_by_model,
                    status_by_model=status_by_model,
                    failed_by_model=failed_by_model,
                    reference_models=REFERENCE_MODELS,
                    eval_models=EVAL_MODELS,
                    completed_tasks_by_model=completed_tasks_by_model,
                )
                print(f"[Error] {model_name} / {display_name} failed: {e}")
                if not CONTINUE_ON_ERROR:
                    raise
                break

    print("\n========== Final Summary ==========")
    final_rows = build_summary_rows(
        all_models=all_models,
        reference_models=REFERENCE_MODELS,
        eval_models=EVAL_MODELS,
        metrics_by_model=metrics_by_model,
        status_by_model=status_by_model,
        failed_by_model=failed_by_model,
        completed_tasks_by_model=completed_tasks_by_model,
    )
    for row in final_rows:
        print(row)
    print("===================================")
    print(f"Saved progress JSON: {os.path.join(OUTPUT_DIR, PROGRESS_JSON)}")
    print(f"Saved summary CSV:  {os.path.join(OUTPUT_DIR, SUMMARY_CSV)}")
    print(f"Saved summary JSON: {os.path.join(OUTPUT_DIR, SUMMARY_JSON)}")


if __name__ == "__main__":
    main()
