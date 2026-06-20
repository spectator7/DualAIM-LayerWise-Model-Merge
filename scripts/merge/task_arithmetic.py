import os
import gc
import argparse
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


# =========================
# Edit these default paths directly in the script if needed.
# Command-line arguments can still override them.
# =========================
DEFAULT_BASE_PATH = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B"
DEFAULT_MATH_PATH = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Math-1.5B"
DEFAULT_INSTRU_PATH = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B-Instruct"
DEFAULT_OUT_PATH = r"D:\毕业设计\AIM\models\task_arithmetic_0.1\Qwen2.5-MathInstru-TA-a01-b01"

DEFAULT_ALPHA = 0.1
DEFAULT_BETA = 0.1
DEFAULT_LOAD_DTYPE = "bf16"
DEFAULT_SAVE_DTYPE = "bf16"


def check_configs(base_path, math_path, instru_path):
    base_cfg = AutoConfig.from_pretrained(base_path, trust_remote_code=True)
    math_cfg = AutoConfig.from_pretrained(math_path, trust_remote_code=True)
    instru_cfg = AutoConfig.from_pretrained(instru_path, trust_remote_code=True)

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
        bv = getattr(base_cfg, attr, None)
        cv = getattr(math_cfg, attr, None)
        mv = getattr(instru_cfg, attr, None)
        if not (bv == cv == mv):
            raise ValueError(
                f"Config mismatch on '{attr}': "
                f"base={bv}, math={cv}, instru={mv}"
            )

    print("Config check passed.")


def load_model_cpu(model_path, load_dtype):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=load_dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    return model


def check_state_dict_keys(base_sd, other_sd, other_name):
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


@torch.no_grad()
def add_task_vector_inplace(merged_sd, base_sd, other_sd, weight, other_name, save_dtype):
    print(f"Applying task vector from {other_name} with weight={weight} ...")
    for k in merged_sd.keys():
        merged_tensor = merged_sd[k]
        base_tensor = base_sd[k]
        other_tensor = other_sd[k]

        if torch.is_floating_point(merged_tensor):
            updated = (
                merged_tensor.to(torch.float32)
                + weight * (
                    other_tensor.to(torch.float32) - base_tensor.to(torch.float32)
                )
            ).to(save_dtype)
            merged_tensor.copy_(updated)
        else:
            # Keep non-floating tensors unchanged
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=str, default=None, help="Path to Qwen2.5-1.5B")
    parser.add_argument("--math", type=str, default=None, help="Path to Qwen2.5-Math-1.5B")
    parser.add_argument("--instru", type=str, default=None, help="Path to Qwen2.5-Instruct-1.5B")
    parser.add_argument("--out", type=str, default=None, help="Output path for merged model")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Weight for math task vector")
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA, help="Weight for instru task vector")
    parser.add_argument("--load_dtype", type=str, default=DEFAULT_LOAD_DTYPE, choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--save_dtype", type=str, default=DEFAULT_SAVE_DTYPE, choices=["fp32", "fp16", "bf16"])
    args = parser.parse_args()

    base_path = args.base or DEFAULT_BASE_PATH
    math_path = args.math or DEFAULT_MATH_PATH
    instru_path = args.instru or DEFAULT_INSTRU_PATH
    out_path = args.out or DEFAULT_OUT_PATH

    if not all([base_path, math_path, instru_path, out_path]):
        raise ValueError(
            "Model paths are missing. Please either edit the DEFAULT_*_PATH values in the script "
            "or pass --base --math --instru --out from the command line."
        )

    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    load_dtype = dtype_map[args.load_dtype]
    save_dtype = dtype_map[args.save_dtype]

    print("Resolved paths:")
    print(f"  base: {base_path}")
    print(f"  math: {math_path}")
    print(f"  instru: {instru_path}")
    print(f"  out : {out_path}")
    print(f"  alpha={args.alpha}, beta={args.beta}")
    print(f"  load_dtype={args.load_dtype}, save_dtype={args.save_dtype}")

    os.makedirs(out_path, exist_ok=True)

    print("Step 1/6: checking configs ...")
    check_configs(base_path, math_path, instru_path)

    print("Step 2/6: loading base model ...")
    merged_model = load_model_cpu(base_path, load_dtype)
    merged_sd = merged_model.state_dict()

    print("Step 3/6: cloning base state for delta computation ...")
    base_sd = {k: v.detach().cpu().clone() for k, v in merged_sd.items()}

    print("Step 4/6: loading math model ...")
    math_model = load_model_cpu(math_path, load_dtype)
    math_sd = math_model.state_dict()
    check_state_dict_keys(base_sd, math_sd, "math")
    add_task_vector_inplace(
        merged_sd=merged_sd,
        base_sd=base_sd,
        other_sd=math_sd,
        weight=args.alpha,
        other_name="math",
        save_dtype=save_dtype,
    )
    del math_model, math_sd
    gc.collect()

    print("Step 5/6: loading instru model ...")
    instru_model = load_model_cpu(instru_path, load_dtype)
    instru_sd = instru_model.state_dict()
    check_state_dict_keys(base_sd, instru_sd, "instru")
    add_task_vector_inplace(
        merged_sd=merged_sd,
        base_sd=base_sd,
        other_sd=instru_sd,
        weight=args.beta,
        other_name="instru",
        save_dtype=save_dtype,
    )
    del instru_model, instru_sd, base_sd
    gc.collect()

    print("Step 6/6: saving merged model ...")
    merged_model.save_pretrained(
        out_path,
        safe_serialization=True,
        max_shard_size="2GB",
    )

    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    tokenizer.save_pretrained(out_path)

    print(f"\nDone. Merged model saved to:\n{out_path}")
    print(f"Used alpha={args.alpha}, beta={args.beta}")


if __name__ == "__main__":
    main()
