import csv
import json
import math
import os
import time
from datetime import datetime
from typing import Dict, List, Optional

from lm_eval.evaluator import simple_evaluate


# =========================================================
# User config: edit this section only
# =========================================================

# Models used as the reference population for HV Gain.
REFERENCE_MODELS = {
    "base": r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B",
    "math": r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Math-1.5B",
    "instruct": r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B-Instruct",
    "coder": r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Coder-1.5B",
}

# Models you want to compare.
EVAL_MODELS = {
    "ta": r"D:\毕业设计\AIM\models\TA_0.1\Qwen2.5-1.5B-TA-math-instruct-coder",
    "ties": r"D:\毕业设计\AIM\models\TIES_0.1\Qwen2.5-1.5B-TIES-MathInstructCoder",
    "dare_ta": r"D:\毕业设计\AIM\models\DARE_TA_0.1\Qwen2.5-1.5B-DARE-TA-math-instruct-coder",
    "dare_ties": r"D:\毕业设计\AIM\models\DARE_TIES_0.1\Qwen2.5-1.5B-DARE-TIES-mathcodeinstruct",
    "aim_dare_ties": r"D:\毕业设计\AIM\models\DARE_TIES_AIM_0.1\Qwen2.5-1.5B-DARE-TIES-AIM-mathcodeinstruct",
    "dualaim_layeromega": r"D:\毕业设计\AIM\models\DualAIM_LayerOmega\Qwen2.5-1.5B-DualAIM-LayerOmega",
}

OUTPUT_DIR = r"D:\毕业设计\AIM\eval_results\aim_style_eval"
OVERWRITE_OUTPUT_DIR = False
RESUME_IF_POSSIBLE = True
SKIP_COMPLETED_MODELS = True
CONTINUE_ON_ERROR = True

# HuggingFace backend settings
DEVICE = "cuda:0"
DTYPE = "bfloat16"  # "float32", "float16", or "bfloat16"
BATCH_SIZE = "auto"
TRUST_REMOTE_CODE = True
APPLY_CHAT_TEMPLATE = False

# Optional generation settings for generative tasks.
GEN_KWARGS = {
    "do_sample": False,
    "temperature": 0.0,
    "top_p": 1.0,
    "max_new_tokens": 1024,
}

SEED = "42,42,42,42"
LIMIT = None
MODEL_ARGS_EXTRA = ""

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
        "task_name": "mmlu",
        "metric_candidates": ["acc,none", "acc_norm,none", "acc"],
    },
    "MATH": {
        "task_name": "hendrycks_math",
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


# =========================================================
# Helper functions
# =========================================================


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def atomic_json_dump(obj, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def prepare_output_dir(path: str, overwrite: bool, resume: bool):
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


def extract_paper_metrics(results: Dict) -> Dict[str, float]:
    out = {}
    task_results = results["results"]
    for display_name, spec in TASK_SPECS.items():
        task_name = spec["task_name"]
        metric_value = find_metric_value(task_results[task_name], spec["metric_candidates"])
        out[display_name] = denormalize_for_table(metric_value)
    return out


def to_hv_point(metric_row: Dict[str, float]) -> List[float]:
    ordered = [
        metric_row["HumanEval"],
        metric_row["MBPP"],
        metric_row["MMLU"],
        metric_row["MATH"],
        metric_row["GSM8K"],
        metric_row["IFEval"],
    ]
    return [normalize_score(x) for x in ordered]


def write_summary_csv(rows: List[Dict], path: str):
    fieldnames = [
        "model_name",
        "model_path",
        "is_reference",
        "status",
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


def run_one_model(model_name: str, model_path: str, output_dir: str) -> Dict:
    task_names = [spec["task_name"] for spec in TASK_SPECS.values()]

    kwargs = {
        "model": "hf",
        "model_args": build_model_args(model_path),
        "tasks": task_names,
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "confirm_run_unsafe_code": True,
        "apply_chat_template": APPLY_CHAT_TEMPLATE,
        "seed": SEED,
        "gen_kwargs": ",".join([f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in GEN_KWARGS.items()]),
        "log_samples": False,
    }
    if LIMIT is not None:
        kwargs["limit"] = LIMIT

    print(f"\n{'=' * 80}")
    print(f"Evaluating model: {model_name}")
    print(f"Path: {model_path}")
    print(f"Tasks: {task_names}")
    print(f"{'=' * 80}")

    start = time.time()
    results = simple_evaluate(**kwargs)
    elapsed = time.time() - start

    raw_path = raw_result_path(output_dir, model_name)
    atomic_json_dump(results, raw_path)

    print(f"Saved raw result: {raw_path}")
    print(f"Elapsed: {elapsed / 60:.2f} min")
    return results


def build_summary_rows(
    all_models: Dict[str, str],
    reference_models: Dict[str, str],
    eval_models: Dict[str, str],
    metrics_by_model: Dict[str, Dict[str, float]],
    status_by_model: Dict[str, str],
    failed_by_model: Dict[str, str],
) -> List[Dict]:
    rows = []

    reference_ready = all(name in metrics_by_model for name in reference_models)
    reference_points = []
    if reference_ready:
        reference_points = [to_hv_point(metrics_by_model[name]) for name in reference_models.keys()]

    ordered_names = list(reference_models.keys()) + list(eval_models.keys())
    for model_name in ordered_names:
        is_reference = model_name in reference_models
        status = status_by_model.get(model_name, "pending")
        metric_row = metrics_by_model.get(model_name)

        row = {
            "model_name": model_name,
            "model_path": all_models[model_name],
            "is_reference": is_reference,
            "status": status,
            "HumanEval": "",
            "MBPP": "",
            "MMLU": "",
            "MATH": "",
            "GSM8K": "",
            "IFEval": "",
            "HV_Gain": "",
            "last_update": now_str(),
        }

        if metric_row is not None:
            row.update({
                "HumanEval": round(metric_row["HumanEval"], 4),
                "MBPP": round(metric_row["MBPP"], 4),
                "MMLU": round(metric_row["MMLU"], 4),
                "MATH": round(metric_row["MATH"], 4),
                "GSM8K": round(metric_row["GSM8K"], 4),
                "IFEval": round(metric_row["IFEval"], 4),
            })
            if (not is_reference) and reference_ready:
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
):
    progress = {
        "saved_at": now_str(),
        "metrics_by_model": metrics_by_model,
        "status_by_model": status_by_model,
        "failed_by_model": failed_by_model,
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
    )
    write_summary_csv(rows, os.path.join(output_dir, SUMMARY_CSV))
    atomic_json_dump(rows, os.path.join(output_dir, SUMMARY_JSON))


def try_load_existing_result(output_dir: str, model_name: str) -> Optional[Dict]:
    path = raw_result_path(output_dir, model_name)
    if not file_exists_and_valid_json(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    prepare_output_dir(OUTPUT_DIR, OVERWRITE_OUTPUT_DIR, RESUME_IF_POSSIBLE)

    all_models = {}
    all_models.update(REFERENCE_MODELS)
    all_models.update(EVAL_MODELS)

    progress_path = os.path.join(OUTPUT_DIR, PROGRESS_JSON)
    old_progress = load_json(progress_path, {}) if RESUME_IF_POSSIBLE else {}
    metrics_by_model = old_progress.get("metrics_by_model", {}) if isinstance(old_progress, dict) else {}
    status_by_model = old_progress.get("status_by_model", {}) if isinstance(old_progress, dict) else {}
    failed_by_model = old_progress.get("failed_by_model", {}) if isinstance(old_progress, dict) else {}

    print("========== AIM-style multi-model evaluation (resumable) ==========")
    print("Reference models for HV Gain:")
    for name, path in REFERENCE_MODELS.items():
        print(f"  - {name}: {path}")
    print("Models to compare:")
    for name, path in EVAL_MODELS.items():
        print(f"  - {name}: {path}")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Resume mode: {RESUME_IF_POSSIBLE}")
    print(f"Skip completed: {SKIP_COMPLETED_MODELS}")
    print("=================================================================")

    ordered_names = list(REFERENCE_MODELS.keys()) + list(EVAL_MODELS.keys())

    # Sync any raw files that already exist on disk.
    for model_name in ordered_names:
        if model_name in metrics_by_model:
            continue
        existing = try_load_existing_result(OUTPUT_DIR, model_name)
        if existing is not None:
            try:
                metrics_by_model[model_name] = extract_paper_metrics(existing)
                status_by_model[model_name] = "done"
                print(f"[Resume] Loaded existing raw result for {model_name}")
            except Exception as e:
                print(f"[Resume] Existing raw result for {model_name} is unusable: {e}")

    save_progress(
        output_dir=OUTPUT_DIR,
        all_models=all_models,
        metrics_by_model=metrics_by_model,
        status_by_model=status_by_model,
        failed_by_model=failed_by_model,
        reference_models=REFERENCE_MODELS,
        eval_models=EVAL_MODELS,
    )

    for model_name in ordered_names:
        model_path = all_models[model_name]

        if SKIP_COMPLETED_MODELS and status_by_model.get(model_name) == "done" and model_name in metrics_by_model:
            print(f"[Skip] {model_name} is already completed.")
            continue

        status_by_model[model_name] = "running"
        save_progress(
            output_dir=OUTPUT_DIR,
            all_models=all_models,
            metrics_by_model=metrics_by_model,
            status_by_model=status_by_model,
            failed_by_model=failed_by_model,
            reference_models=REFERENCE_MODELS,
            eval_models=EVAL_MODELS,
        )

        try:
            results = run_one_model(model_name, model_path, OUTPUT_DIR)
            metric_row = extract_paper_metrics(results)
            metrics_by_model[model_name] = metric_row
            status_by_model[model_name] = "done"
            if model_name in failed_by_model:
                del failed_by_model[model_name]

            save_progress(
                output_dir=OUTPUT_DIR,
                all_models=all_models,
                metrics_by_model=metrics_by_model,
                status_by_model=status_by_model,
                failed_by_model=failed_by_model,
                reference_models=REFERENCE_MODELS,
                eval_models=EVAL_MODELS,
            )

        except KeyboardInterrupt:
            status_by_model[model_name] = "interrupted"
            failed_by_model[model_name] = "KeyboardInterrupt"
            save_progress(
                output_dir=OUTPUT_DIR,
                all_models=all_models,
                metrics_by_model=metrics_by_model,
                status_by_model=status_by_model,
                failed_by_model=failed_by_model,
                reference_models=REFERENCE_MODELS,
                eval_models=EVAL_MODELS,
            )
            print(f"\n[Interrupted] Progress saved. You can rerun the script to continue from {model_name}.")
            return

        except Exception as e:
            status_by_model[model_name] = "failed"
            failed_by_model[model_name] = repr(e)
            save_progress(
                output_dir=OUTPUT_DIR,
                all_models=all_models,
                metrics_by_model=metrics_by_model,
                status_by_model=status_by_model,
                failed_by_model=failed_by_model,
                reference_models=REFERENCE_MODELS,
                eval_models=EVAL_MODELS,
            )
            print(f"[Error] {model_name} failed: {e}")
            if not CONTINUE_ON_ERROR:
                raise

    print("\n========== Final Summary ==========")
    final_rows = build_summary_rows(
        all_models=all_models,
        reference_models=REFERENCE_MODELS,
        eval_models=EVAL_MODELS,
        metrics_by_model=metrics_by_model,
        status_by_model=status_by_model,
        failed_by_model=failed_by_model,
    )
    for row in final_rows:
        print(row)
    print("===================================")
    print(f"Saved progress JSON: {os.path.join(OUTPUT_DIR, PROGRESS_JSON)}")
    print(f"Saved summary CSV:  {os.path.join(OUTPUT_DIR, SUMMARY_CSV)}")
    print(f"Saved summary JSON: {os.path.join(OUTPUT_DIR, SUMMARY_JSON)}")


if __name__ == "__main__":
    main()
