import os
import gc
import json
import shutil
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# =========================================================
# User config
# =========================================================

# Input models
BASE_MODEL_DIR = r"/root/autodl-tmp/models/tinyllama/TinyLlama-1.1B-base"

# Important: use the original merged checkpoint here, not the checkpoint already processed by AIM.
# This makes the experiment interpretable as: DARE-TIES -> DualAIM + Layer-wise Omega.
MERGED_MODEL_DIR = r"/root/autodl-tmp/models/tinyllama/TinyLlama-dot-v2.0-TA"

EXPERT_MODEL_DIRS = [
    #r"/root/autodl-tmp/models/pure_init/Qwen2.5-Math-1.5B",
    r"/root/autodl-tmp/models/tinyllama/TinyLlama-1.1B-Chat-v1.0",
    r"/root/autodl-tmp/models/tinyllama/TinyLlama-1.1B-MathCode",
]

OUTPUT_DIR = r"/root/autodl-tmp/models/DualAIM/TinyLlama-TA-NoDual"
OVERWRITE_OUTPUT_DIR = True

# ---------------------------------------------------------
# Calibration dataset
# ---------------------------------------------------------
CALIB_SOURCE = "hf"  # "hf", "local_jsonl", "local_txt"
CALIB_PATH_OR_NAME = "mit-han-lab/pile-val-backup"
CALIB_SPLIT = "validation"
CALIB_TEXT_FIELD = "text"
CALIB_SEED = 42
CALIB_USE_STREAMING = False
CALIB_MAX_TEXTS_TO_SCAN = 20000

# For final experiments, you can set CALIB_N_BLOCKS = 256.
# For quick ablation/sanity check, 32 or 64 blocks are usually much faster.
CALIB_N_BLOCKS = 64
CALIB_BLOCK_SIZE = 2048

# ---------------------------------------------------------
# Runtime
# ---------------------------------------------------------
CALIB_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32
CALC_DTYPE = torch.float32
MAX_CPU_THREADS = min(4, max(1, (os.cpu_count() or 4) // 2))
MAX_INTEROP_THREADS = 1
PRINT_EVERY_N_LAYERS = 20

# ---------------------------------------------------------
# Dual-AIM: channel-level effective importance
# Larger importance => stronger protection => smaller update.
# ---------------------------------------------------------
ENABLE_DUAL_AIM = False
ENABLE_LAYERWISE_OMEGA = True

# Module scope. The AIM derivation is most natural for Linear weights.
APPLY_LINEAR_ONLY = True
APPLY_TO_LM_HEAD = True
APPLY_TO_EMBED = False
APPLY_TO_NORM = False

# Effective importance:
#   importance = lambda_base * base_importance
#              - lambda_expert * expert_support
#              + lambda_conflict * expert_conflict
LAMBDA_BASE = 1.00
LAMBDA_EXPERT = 0.70
LAMBDA_CONFLICT = 0.60

# Expert-support function.
# max_positive_gap: support exists only when expert activation is stronger than base.
# mean_positive_gap: more conservative average support across experts.
# max_raw: directly uses strongest expert activation, independent of base.
EXPERT_SUPPORT_MODE = "max_positive_gap"  # "max_positive_gap", "mean_positive_gap", "max_raw"

# Extra nonlinearities. Keep 1.0 for the first round of experiments.
BASE_POWER = 1.0
SUPPORT_POWER = 1.0
CONFLICT_POWER = 1.0
IMPORTANCE_POWER = 1.0

# ---------------------------------------------------------
# Layer-wise omega
# omega smaller => stronger protection; omega larger => easier updates.
# ---------------------------------------------------------
OMEGA_BASE = 0.40
OMEGA_MIN = 0.15
OMEGA_MAX = 0.75

# Layer omega rule:
# support high  -> omega increases  -> more expert update allowed
# conflict high -> omega decreases  -> more protection
# base concentration high -> omega decreases -> more protection
# delta shift high -> omega decreases -> more protection
ALPHA_SUPPORT = 0.20
BETA_CONFLICT = 0.20
GAMMA_BASE_CONC = 0.15
ETA_DELTA_SHIFT = 0.10

# Base concentration score uses top-k concentration, then normalizes to [0, 1].
BASE_CONC_TOPK_RATIO = 0.10
BASE_CONC_RAW_CLIP = 5.0

# Delta shift score is norm(delta) / norm(base), then clipped to avoid excessive effects.
DELTA_SHIFT_CLIP = 1.0

# Saving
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
    """
    Copy tokenizer/config and metadata files, skipping model weight files.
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


def safe_pow(x: torch.Tensor, power: float) -> torch.Tensor:
    if power == 1.0:
        return x
    return x.clamp(min=0.0).pow(power)


def topk_concentration_raw(x: torch.Tensor, top_ratio: float) -> float:
    """
    Return top-k mean / global mean. This raw value is usually >= 1.
    """
    if x.numel() == 0:
        return 1.0
    x = x.detach().float().abs()
    k = max(1, int(x.numel() * top_ratio))
    vals, _ = torch.topk(x, k=min(k, x.numel()), largest=True, sorted=False)
    denom = x.mean().item() + 1e-8
    return float(vals.mean().item() / denom)


def concentration_score(x: torch.Tensor, top_ratio: float) -> Tuple[float, float]:
    """
    Convert raw concentration to a stable [0, 1] score.
    raw = 1 means no concentration; larger raw means more concentrated.
    """
    raw = topk_concentration_raw(x, top_ratio)
    clipped = max(1.0, min(BASE_CONC_RAW_CLIP, raw))
    score = (clipped - 1.0) / (BASE_CONC_RAW_CLIP - 1.0 + 1e-8)
    return float(score), float(raw)


def get_module_name_from_weight_name(tensor_name: str) -> Optional[str]:
    if tensor_name.endswith(".weight"):
        return tensor_name[:-7]
    return None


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

    if not APPLY_TO_LM_HEAD and lower == "lm_head":
        return False

    if APPLY_LINEAR_ONLY:
        if module is None:
            # During weight relaxation we only have names. This branch is safe because
            # importance maps were created only for allowed modules.
            return True
        return isinstance(module, nn.Linear)

    return True


def normalize_together(base_raw: torch.Tensor, expert_raws: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """
    Normalize base and expert activations with one shared per-layer maximum.
    This preserves cross-model scale differences better than normalizing each model separately.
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
        if CALIB_USE_STREAMING:
            dataset = dataset.shuffle(seed=CALIB_SEED, buffer_size=10_000)
        else:
            dataset = dataset.shuffle(seed=CALIB_SEED)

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
    Build fixed-length calibration blocks with a continuous token buffer.
    Long texts are not discarded; they are split into fixed-length blocks.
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


# =========================================================
# Activation collection
# =========================================================

@torch.no_grad()
def collect_activation_stats(model_dir: str, model_tag: str, blocks: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
    print(f"\n========== Collecting activations: {model_tag} ==========")

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=MODEL_DTYPE,
        low_cpu_mem_usage=True,
        device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()
    model.to(CALIB_DEVICE)

    input_abs_sum: Dict[str, torch.Tensor] = {}
    input_token_count: Dict[str, int] = defaultdict(int)

    def hook_fn(module, module_inputs, module_outputs, name: str):
        x = module_inputs[0] if isinstance(module_inputs, tuple) else module_inputs
        if not torch.is_tensor(x) or x.numel() == 0:
            return

        # For transformer Linear layers, x is usually [batch, seq, hidden].
        # reshape is safer than view for non-contiguous tensors.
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
        if hasattr(module, "weight") and should_apply_module(name, module):
            collected_names.append(name)
            hooks.append(module.register_forward_hook(lambda m, x, y, n=name: hook_fn(m, x, y, n)))

    print(f"Registered hooks for {len(collected_names)} modules.")

    with torch.inference_mode():
        for idx, input_ids in enumerate(blocks, 1):
            model(input_ids=input_ids.to(CALIB_DEVICE), use_cache=False)
            if idx % 10 == 0 or idx == len(blocks):
                print(f"  [{idx}/{len(blocks)}] forward blocks")

    for h in hooks:
        h.remove()

    stats: Dict[str, torch.Tensor] = {}
    for name, summed in input_abs_sum.items():
        count = max(1, input_token_count[name])
        stats[name] = summed / count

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
    for idx, layer_name in enumerate(layer_names, 1):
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

        # Shared normalization across base and expert activations.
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
# Weight mapping and relaxation
# =========================================================

def build_broadcast_importance(importance_1d: torch.Tensor, target_shape: torch.Size) -> Optional[torch.Tensor]:
    """
    Broadcast input-channel importance to Linear weight shape [out_features, in_features].
    We intentionally do not support target_shape[0] fallback to avoid applying input-channel
    saliency to output channels by mistake.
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
    item["delta_shift_score"] = float(min(DELTA_SHIFT_CLIP, max(0.0, delta_shift)) / (DELTA_SHIFT_CLIP + 1e-8))
    item["omega_effective_after_delta_shift"] = float(omega_eff)


@torch.no_grad()
def apply_dual_aim_relaxation(
    base_model_dir: str,
    merged_model_dir: str,
    out_dir: str,
    importance_maps: Dict[str, torch.Tensor],
    layer_omega_base: Dict[str, float],
    layer_debug: Dict[str, Dict[str, float]],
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
    n_applied = 0
    n_skipped = 0

    for idx, key in enumerate(keys, 1):
        if idx % 100 == 0 or idx == total:
            print(f"  [relax {idx}/{total}] {key}")

        if not key.endswith(".weight"):
            continue

        module_name = get_module_name_from_weight_name(key)
        if module_name is None or not should_apply_module(module_name, module=None):
            continue

        if module_name not in importance_maps:
            n_skipped += 1
            continue

        merged_tensor = merged_sd[key]
        base_tensor = base_sd[key]
        if not torch.is_floating_point(merged_tensor):
            n_skipped += 1
            continue
        if merged_tensor.shape != base_tensor.shape:
            n_skipped += 1
            continue

        base_fp = base_tensor.detach().cpu().to(CALC_DTYPE)
        merged_fp = merged_tensor.detach().cpu().to(CALC_DTYPE)
        delta = merged_fp - base_fp

        importance = build_broadcast_importance(importance_maps[module_name], delta.shape)
        if importance is None:
            n_skipped += 1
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
        merged_sd[key].copy_(relaxed.to(dtype=merged_sd[key].dtype))

        update_layer_debug_with_delta(layer_debug, module_name, delta_shift, omega_eff)
        n_applied += 1

        del base_fp, merged_fp, delta, importance, relaxation, relaxed

    print(f"Relaxation applied to {n_applied} tensors; skipped {n_skipped} candidate tensors.")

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
    print("\n[Calibration]")
    print(f"  CALIB_N_BLOCKS   = {CALIB_N_BLOCKS}")
    print(f"  CALIB_BLOCK_SIZE = {CALIB_BLOCK_SIZE}")
    print("\n[Dual-AIM]")
    print(f"  ENABLE_DUAL_AIM  = {ENABLE_DUAL_AIM}")
    print(f"  APPLY_LINEAR_ONLY = {APPLY_LINEAR_ONLY}")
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

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR, trust_remote_code=True)
    blocks = build_calib_blocks(tokenizer)

    base_stats = collect_activation_stats(BASE_MODEL_DIR, "base", blocks)

    expert_stats_list: List[Dict[str, torch.Tensor]] = []
    if ENABLE_DUAL_AIM:
        for i, expert_dir in enumerate(EXPERT_MODEL_DIRS):
            expert_stats_list.append(collect_activation_stats(expert_dir, f"expert_{i}", blocks))
    else:
        print("ENABLE_DUAL_AIM=False, skipping expert activation collection.")

    importance_maps, layer_omega_base, layer_debug = build_importance_maps(
        base_stats=base_stats,
        expert_stats_list=expert_stats_list,
    )

    apply_dual_aim_relaxation(
        base_model_dir=BASE_MODEL_DIR,
        merged_model_dir=MERGED_MODEL_DIR,
        out_dir=OUTPUT_DIR,
        importance_maps=importance_maps,
        layer_omega_base=layer_omega_base,
        layer_debug=layer_debug,
    )

    cfg = {
        "method": "DualAIM_LayerWiseOmega_improved",
        "base_model": BASE_MODEL_DIR,
        "merged_model": MERGED_MODEL_DIR,
        "expert_models": EXPERT_MODEL_DIRS,
        "calib_source": CALIB_SOURCE,
        "calib_path_or_name": CALIB_PATH_OR_NAME,
        "calib_split": CALIB_SPLIT,
        "calib_text_field": CALIB_TEXT_FIELD,
        "calib_n_blocks": CALIB_N_BLOCKS,
        "calib_block_size": CALIB_BLOCK_SIZE,
        "calib_seed": CALIB_SEED,
        "calib_use_streaming": CALIB_USE_STREAMING,
        "calib_max_texts_to_scan": CALIB_MAX_TEXTS_TO_SCAN,
        "model_dtype": str(MODEL_DTYPE),
        "calc_dtype": str(CALC_DTYPE),
        "enable_dual_aim": ENABLE_DUAL_AIM,
        "enable_layerwise_omega": ENABLE_LAYERWISE_OMEGA,
        "apply_linear_only": APPLY_LINEAR_ONLY,
        "apply_to_lm_head": APPLY_TO_LM_HEAD,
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
    }

    with open(os.path.join(OUTPUT_DIR, "dual_aim_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "dual_aim_layer_stats.json"), "w", encoding="utf-8") as f:
        json.dump(layer_debug, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
