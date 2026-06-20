import os
import gc
import json
import math
import shutil
from typing import Dict, Iterable, List, Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# =========================================================
# User config
# =========================================================

# Input models
BASE_MODEL_DIR = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B"
MERGED_MODEL_DIR = r"D:\毕业设计\AIM\models\DARE_TIES_AIM_0.1\Qwen2.5-1.5B-DARE-TIES-AIM-mathcodeinstruct"
EXPERT_MODEL_DIRS = [
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Math-1.5B",
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B-Instruct",
    r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Coder-1.5B",
]
OUTPUT_DIR = r"D:\毕业设计\AIM\models\DualAIM_LayerOmega\Qwen2.5-1.5B-DualAIM-LayerOmega"
OVERWRITE_OUTPUT_DIR = True

# Calibration dataset
CALIB_SOURCE = "hf"  # "hf", "local_jsonl", "local_txt"
CALIB_PATH_OR_NAME = "mit-han-lab/pile-val-backup"
CALIB_SPLIT = "validation"
CALIB_TEXT_FIELD = "text"
CALIB_N_SAMPLES = 256
CALIB_BLOCK_SIZE = 512
CALIB_SEED = 42

# Runtime
CALIB_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
CALC_DTYPE = torch.float32
MAX_CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))
MAX_INTEROP_THREADS = 1
PRINT_EVERY_N_LAYERS = 20

# ---------------------------------------------------------
# Dual-AIM: channel-level effective importance
# larger importance => stronger protection => smaller update
# ---------------------------------------------------------
ENABLE_DUAL_AIM = True
ENABLE_LAYERWISE_OMEGA = True

LAMBDA_BASE = 1.00
LAMBDA_EXPERT = 0.70
LAMBDA_CONFLICT = 0.60

# Expert-support function
EXPERT_SUPPORT_MODE = "max_positive_gap"  # "max_positive_gap", "mean_positive_gap", "max_raw"

# Extra nonlinearities
BASE_POWER = 1.0
SUPPORT_POWER = 1.0
CONFLICT_POWER = 1.0
IMPORTANCE_POWER = 1.0

# ---------------------------------------------------------
# Layer-wise omega
# omega smaller => more protection, omega larger => easier updates
# ---------------------------------------------------------
OMEGA_BASE = 0.40
OMEGA_MIN = 0.15
OMEGA_MAX = 0.75

ALPHA_SUPPORT = 0.20
BETA_CONFLICT = 0.20
GAMMA_BASE_CONC = 0.15
ETA_DELTA_SHIFT = 0.10

# Base concentration metric
BASE_CONC_TOPK_RATIO = 0.10

# Behavior switches
APPLY_TO_EMBED = False
APPLY_TO_NORM = False
COPY_EXTRA_FILES = True
SAFE_SERIALIZATION = True
MAX_SHARD_SIZE = "2GB"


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
                "Set OVERWRITE_OUTPUT_DIR=True to remove it automatically."
            )
    ensure_dir(path)



def copy_extra_files(src_dir: str, dst_dir: str):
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



def normalize_1d(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().float().abs().cpu()
    if x.numel() == 0:
        return x
    max_val = torch.max(x)
    if max_val.item() > 0:
        x = x / max_val
    return x



def safe_pow(x: torch.Tensor, power: float) -> torch.Tensor:
    if power == 1.0:
        return x
    return x.clamp(min=0.0).pow(power)



def topk_concentration(x: torch.Tensor, top_ratio: float) -> float:
    if x.numel() == 0:
        return 0.0
    k = max(1, int(x.numel() * top_ratio))
    vals, _ = torch.topk(x, k=min(k, x.numel()), largest=True, sorted=False)
    denom = x.mean().item() + 1e-8
    return float(vals.mean().item() / denom)



def get_module_name_from_weight_name(tensor_name: str) -> Optional[str]:
    if tensor_name.endswith(".weight"):
        return tensor_name[:-7]
    return None



def should_apply_module(module_name: str) -> bool:
    lower = module_name.lower()
    if not APPLY_TO_EMBED and "embed" in lower:
        return False
    if not APPLY_TO_NORM and ("norm" in lower or "ln" in lower):
        return False
    return True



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
        yield from iter_local_texts_jsonl(CALIB_PATH_OR_NAME, CALIB_TEXT_FIELD)
    elif CALIB_SOURCE == "local_txt":
        yield from iter_local_texts_txt(CALIB_PATH_OR_NAME)
    else:
        raise ValueError(f"Unsupported CALIB_SOURCE: {CALIB_SOURCE}")



def build_calib_blocks(tokenizer) -> List[torch.Tensor]:
    token_seqs: List[torch.Tensor] = []
    count = 0
    for text in get_calibration_text_iterator():
        text = text.strip()
        if not text:
            continue
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) == 0 or len(token_ids) > CALIB_BLOCK_SIZE:
            continue
        token_seqs.append(torch.tensor([token_ids], dtype=torch.long))
        count += 1
        if count >= CALIB_N_SAMPLES:
            break

    if not token_seqs:
        raise RuntimeError("No valid calibration texts collected.")

    cat_samples = torch.cat(token_seqs, dim=1)
    n_blocks = cat_samples.shape[1] // CALIB_BLOCK_SIZE
    if n_blocks == 0:
        raise RuntimeError(
            f"Collected tokens are insufficient for block size {CALIB_BLOCK_SIZE}."
        )

    print(f"Calibration texts collected: {len(token_seqs)}")
    print(f"Calibration token blocks: {n_blocks}")

    return [
        cat_samples[:, i * CALIB_BLOCK_SIZE:(i + 1) * CALIB_BLOCK_SIZE]
        for i in range(n_blocks)
    ]


# =========================================================
# Activation collection
# =========================================================


def collect_activation_stats(model_dir: str, model_tag: str) -> Dict[str, torch.Tensor]:
    print(f"\n========== Collecting activations: {model_tag} ==========")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=MODEL_DTYPE,
        low_cpu_mem_usage=True,
        device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()
    model.to(CALIB_DEVICE)

    blocks = build_calib_blocks(tokenizer)
    stats: Dict[str, torch.Tensor] = {}

    def hook_fn(module, module_inputs, module_outputs, name: str):
        x = module_inputs[0] if isinstance(module_inputs, tuple) else module_inputs
        if not torch.is_tensor(x) or x.numel() == 0:
            return
        if x.ndim == 1:
            x_stat = x.detach().abs().float().cpu()
        else:
            x_stat = x.detach().view(-1, x.shape[-1]).abs().mean(dim=0).float().cpu()
        if name not in stats:
            stats[name] = x_stat
        else:
            stats[name] += x_stat

    hooks = []
    for name, module in model.named_modules():
        if hasattr(module, "weight") and should_apply_module(name):
            hooks.append(module.register_forward_hook(lambda m, x, y, n=name: hook_fn(m, x, y, n)))

    with torch.inference_mode():
        for idx, input_ids in enumerate(blocks, 1):
            model(input_ids=input_ids.to(CALIB_DEVICE), use_cache=False)
            if idx % 10 == 0 or idx == len(blocks):
                print(f"  [{idx}/{len(blocks)}] forward blocks")

    for h in hooks:
        h.remove()

    for name in list(stats.keys()):
        stats[name] = stats[name] / max(1, len(blocks))

    model.to("cpu")
    del model
    clear_memory()
    print(f"Collected {len(stats)} module activation vectors for {model_tag}")
    return stats


# =========================================================
# Dual-AIM statistics
# =========================================================


def compute_support(base_vec: torch.Tensor, expert_vecs: List[torch.Tensor]) -> torch.Tensor:
    if len(expert_vecs) == 0:
        return torch.zeros_like(base_vec)

    experts = torch.stack(expert_vecs, dim=0)
    if EXPERT_SUPPORT_MODE == "max_positive_gap":
        support = torch.relu(experts - base_vec.unsqueeze(0)).max(dim=0).values
    elif EXPERT_SUPPORT_MODE == "mean_positive_gap":
        support = torch.relu(experts - base_vec.unsqueeze(0)).mean(dim=0)
    elif EXPERT_SUPPORT_MODE == "max_raw":
        support = experts.max(dim=0).values
    else:
        raise ValueError(f"Unsupported EXPERT_SUPPORT_MODE: {EXPERT_SUPPORT_MODE}")
    return support



def compute_conflict(expert_vecs: List[torch.Tensor]) -> torch.Tensor:
    if len(expert_vecs) <= 1:
        return torch.zeros_like(expert_vecs[0]) if len(expert_vecs) == 1 else torch.tensor([])
    experts = torch.stack(expert_vecs, dim=0)
    return experts.std(dim=0)



def build_dual_importance_maps(
    base_stats: Dict[str, torch.Tensor],
    expert_stats_list: List[Dict[str, torch.Tensor]],
):
    importance_maps: Dict[str, torch.Tensor] = {}
    layer_omega_base: Dict[str, float] = {}
    layer_debug: Dict[str, Dict[str, float]] = {}

    layer_names = sorted(base_stats.keys())
    for idx, layer_name in enumerate(layer_names, 1):
        if idx % PRINT_EVERY_N_LAYERS == 0 or idx == len(layer_names):
            print(f"  [layer stats {idx}/{len(layer_names)}] {layer_name}")

        if not should_apply_module(layer_name):
            continue

        base_vec = normalize_1d(base_stats[layer_name])
        expert_vecs = []
        for expert_stats in expert_stats_list:
            if layer_name in expert_stats:
                expert_vecs.append(normalize_1d(expert_stats[layer_name]))

        if len(expert_vecs) == 0:
            support = torch.zeros_like(base_vec)
            conflict = torch.zeros_like(base_vec)
        else:
            support = compute_support(base_vec, expert_vecs)
            conflict = compute_conflict(expert_vecs)
            if conflict.numel() == 0:
                conflict = torch.zeros_like(base_vec)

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
        importance_maps[layer_name] = eff_importance

        base_conc = topk_concentration(base_vec, BASE_CONC_TOPK_RATIO)
        support_mean = float(support.mean().item()) if support.numel() else 0.0
        conflict_mean = float(conflict.mean().item()) if conflict.numel() else 0.0

        omega_l = OMEGA_BASE
        if ENABLE_LAYERWISE_OMEGA:
            omega_l = (
                OMEGA_BASE
                + ALPHA_SUPPORT * support_mean
                - BETA_CONFLICT * conflict_mean
                - GAMMA_BASE_CONC * base_conc
            )
        omega_l = max(OMEGA_MIN, min(OMEGA_MAX, omega_l))
        layer_omega_base[layer_name] = float(omega_l)

        layer_debug[layer_name] = {
            "base_concentration": float(base_conc),
            "support_mean": float(support_mean),
            "conflict_mean": float(conflict_mean),
            "omega_layer_base": float(omega_l),
            "importance_mean": float(eff_importance.mean().item()) if eff_importance.numel() else 0.0,
        }

    return importance_maps, layer_omega_base, layer_debug


# =========================================================
# Weight mapping and relaxation
# =========================================================


def build_broadcast_importance(importance_1d: torch.Tensor, target_shape: torch.Size) -> Optional[torch.Tensor]:
    importance_1d = importance_1d.to(dtype=CALC_DTYPE)
    if len(target_shape) == 1 and importance_1d.numel() == target_shape[0]:
        return importance_1d
    if len(target_shape) >= 2 and importance_1d.numel() == target_shape[-1]:
        view_shape = [1] * len(target_shape)
        view_shape[-1] = importance_1d.numel()
        return importance_1d.view(*view_shape)
    if len(target_shape) >= 2 and importance_1d.numel() == target_shape[0]:
        view_shape = [1] * len(target_shape)
        view_shape[0] = importance_1d.numel()
        return importance_1d.view(*view_shape)
    return None


@torch.no_grad()
def apply_dual_aim_relaxation(
    base_model_dir: str,
    merged_model_dir: str,
    out_dir: str,
    importance_maps: Dict[str, torch.Tensor],
    layer_omega_base: Dict[str, float],
):
    print("\n========== Applying Dual-AIM + Layer-wise Omega ==========")

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        torch_dtype=MODEL_DTYPE,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    merged_model = AutoModelForCausalLM.from_pretrained(
        merged_model_dir,
        torch_dtype=MODEL_DTYPE,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    base_model.eval()
    merged_model.eval()

    base_sd = base_model.state_dict()
    merged_sd = merged_model.state_dict()

    keys = list(merged_sd.keys())
    total = len(keys)

    for idx, key in enumerate(keys, 1):
        if idx % 100 == 0 or idx == total:
            print(f"  [relax {idx}/{total}] {key}")

        if not key.endswith(".weight"):
            continue
        module_name = get_module_name_from_weight_name(key)
        if module_name is None or not should_apply_module(module_name):
            continue
        if module_name not in importance_maps:
            continue

        merged_tensor = merged_sd[key]
        base_tensor = base_sd[key]
        if not torch.is_floating_point(merged_tensor):
            continue
        if merged_tensor.shape != base_tensor.shape:
            continue

        base_fp = base_tensor.detach().cpu().to(CALC_DTYPE)
        merged_fp = merged_tensor.detach().cpu().to(CALC_DTYPE)
        delta = merged_fp - base_fp

        importance = build_broadcast_importance(importance_maps[module_name], delta.shape)
        if importance is None:
            continue

        omega_l = layer_omega_base.get(module_name, OMEGA_BASE)
        delta_shift = float(delta.norm().item() / (base_fp.norm().item() + 1e-8))
        if ENABLE_LAYERWISE_OMEGA:
            omega_eff = omega_l - ETA_DELTA_SHIFT * delta_shift
        else:
            omega_eff = omega_l
        omega_eff = max(OMEGA_MIN, min(OMEGA_MAX, omega_eff))

        relaxation = omega_eff + (1.0 - omega_eff) * (1.0 - importance)
        relaxed = base_fp + delta * relaxation
        merged_sd[key].copy_(relaxed.to(dtype=merged_sd[key].dtype))

        del base_fp, merged_fp, delta, importance, relaxation, relaxed

    merged_model.save_pretrained(
        out_dir,
        safe_serialization=SAFE_SERIALIZATION,
        max_shard_size=MAX_SHARD_SIZE,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
    tokenizer.save_pretrained(out_dir)
    if COPY_EXTRA_FILES:
        copy_extra_files(base_model_dir, out_dir)

    del base_sd, merged_sd, base_model, merged_model
    clear_memory()


# =========================================================
# Main
# =========================================================


def main():
    configure_runtime()

    print("========== Dual-AIM / Layer-wise-Omega ==========")
    print(f"BASE_MODEL_DIR   = {BASE_MODEL_DIR}")
    print(f"MERGED_MODEL_DIR = {MERGED_MODEL_DIR}")
    print(f"OUTPUT_DIR       = {OUTPUT_DIR}")
    print("Experts:")
    for p in EXPERT_MODEL_DIRS:
        print(f"  - {p}")
    print("\n[Dual-AIM]")
    print(f"  ENABLE_DUAL_AIM  = {ENABLE_DUAL_AIM}")
    print(f"  LAMBDA_BASE      = {LAMBDA_BASE}")
    print(f"  LAMBDA_EXPERT    = {LAMBDA_EXPERT}")
    print(f"  LAMBDA_CONFLICT  = {LAMBDA_CONFLICT}")
    print(f"  SUPPORT_MODE     = {EXPERT_SUPPORT_MODE}")
    print("\n[Layer-wise Omega]")
    print(f"  ENABLE_LAYERWISE_OMEGA = {ENABLE_LAYERWISE_OMEGA}")
    print(f"  OMEGA_BASE             = {OMEGA_BASE}")
    print(f"  OMEGA_MIN/MAX          = {OMEGA_MIN} / {OMEGA_MAX}")
    print("=================================================")

    prepare_output_dir(OUTPUT_DIR, OVERWRITE_OUTPUT_DIR)

    base_stats = collect_activation_stats(BASE_MODEL_DIR, "base")
    expert_stats_list = []
    for i, expert_dir in enumerate(EXPERT_MODEL_DIRS):
        expert_stats_list.append(collect_activation_stats(expert_dir, f"expert_{i}"))

    importance_maps, layer_omega_base, layer_debug = build_dual_importance_maps(
        base_stats=base_stats,
        expert_stats_list=expert_stats_list,
    )

    apply_dual_aim_relaxation(
        base_model_dir=BASE_MODEL_DIR,
        merged_model_dir=MERGED_MODEL_DIR,
        out_dir=OUTPUT_DIR,
        importance_maps=importance_maps,
        layer_omega_base=layer_omega_base,
    )

    cfg = {
        "method": "DualAIM_LayerWiseOmega",
        "base_model": BASE_MODEL_DIR,
        "merged_model": MERGED_MODEL_DIR,
        "expert_models": EXPERT_MODEL_DIRS,
        "calib_source": CALIB_SOURCE,
        "calib_path_or_name": CALIB_PATH_OR_NAME,
        "calib_split": CALIB_SPLIT,
        "calib_text_field": CALIB_TEXT_FIELD,
        "calib_n_samples": CALIB_N_SAMPLES,
        "calib_block_size": CALIB_BLOCK_SIZE,
        "model_dtype": str(MODEL_DTYPE),
        "calc_dtype": str(CALC_DTYPE),
        "enable_dual_aim": ENABLE_DUAL_AIM,
        "enable_layerwise_omega": ENABLE_LAYERWISE_OMEGA,
        "lambda_base": LAMBDA_BASE,
        "lambda_expert": LAMBDA_EXPERT,
        "lambda_conflict": LAMBDA_CONFLICT,
        "expert_support_mode": EXPERT_SUPPORT_MODE,
        "omega_base": OMEGA_BASE,
        "omega_min": OMEGA_MIN,
        "omega_max": OMEGA_MAX,
        "alpha_support": ALPHA_SUPPORT,
        "beta_conflict": BETA_CONFLICT,
        "gamma_base_conc": GAMMA_BASE_CONC,
        "eta_delta_shift": ETA_DELTA_SHIFT,
    }
    with open(os.path.join(OUTPUT_DIR, "dual_aim_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "dual_aim_layer_stats.json"), "w", encoding="utf-8") as f:
        json.dump(layer_debug, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
