import os
import gc
import argparse
import shutil
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


# =========================
# Default paths (edit here)
# =========================
DEFAULT_BASE_PATH = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B"
DEFAULT_INSTRUCT_PATH = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B-Instruct"
DEFAULT_CODE_PATH = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Coder-1.5B"
DEFAULT_MATH_PATH = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-Math-1.5B"
DEFAULT_OUT_PATH = r"D:\毕业设计\AIM\models\pure_init\Qwen2.5-1.5B-InstCodeMath-TA"

# Default weights for task arithmetic
DEFAULT_ALPHA = 0.1  # instruct weight
DEFAULT_BETA = 0.1   # coder weight
DEFAULT_GAMMA = 0.1  # math weight

# Save tokenizer/chat template from instruct model by default
DEFAULT_TOKENIZER_SOURCE = "instruct"  # choices: base, instruct, code, math


def check_configs(base_path, instruct_path, code_path, math_path):
    """Check whether all model configs are architecture-compatible."""
    configs = {
        "base": AutoConfig.from_pretrained(base_path, trust_remote_code=True),
        "instruct": AutoConfig.from_pretrained(instruct_path, trust_remote_code=True),
        "code": AutoConfig.from_pretrained(code_path, trust_remote_code=True),
        "math": AutoConfig.from_pretrained(math_path, trust_remote_code=True),
    }

    attrs_to_check = [
        "model_type",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    ]

    ref_name = "base"
    ref_cfg = configs[ref_name]

    for attr in attrs_to_check:
        ref_value = getattr(ref_cfg, attr, None)
        mismatches = []
        for name, cfg in configs.items():
            value = getattr(cfg, attr, None)
            if value != ref_value:
                mismatches.append(f"{name}={value}")
        if mismatches:
            raise ValueError(
                f"Config mismatch on '{attr}': base={ref_value}, " + ", ".join(mismatches)
            )

    print("Config check passed.")


def load_model_cpu(model_path, load_dtype):
    """Load one model on CPU to reduce GPU memory usage."""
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
    """Ensure state dict keys are exactly aligned before merging."""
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
    """Apply one weighted task vector: merged += weight * (other - base)."""
    print(f"Applying task vector from {other_name} with weight={weight} ...")
    for key in merged_sd.keys():
        merged_tensor = merged_sd[key]
        base_tensor = base_sd[key]
        other_tensor = other_sd[key]

        if torch.is_floating_point(merged_tensor):
            updated = (
                merged_tensor.to(torch.float32)
                + weight * (other_tensor.to(torch.float32) - base_tensor.to(torch.float32))
            ).to(save_dtype)
            merged_tensor.copy_(updated)
        else:
            # Keep non-floating tensors unchanged.
            pass


def resolve_tokenizer_path(args):
    """Pick which tokenizer/chat template source should be saved."""
    mapping = {
        "base": args.base,
        "instruct": args.instruct,
        "code": args.code,
        "math": args.math,
    }
    return mapping[args.tokenizer_source]


def maybe_copy_file(src_path, dst_path):
    """Copy one file if it exists."""
    if os.path.isfile(src_path):
        shutil.copy2(src_path, dst_path)


def copy_chat_assets(src_dir, dst_dir):
    """Copy tokenizer- and chat-related side files when they exist."""
    filenames = [
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "merges.txt",
        "vocab.json",
        "added_tokens.json",
        "chat_template.jinja",
        "generation_config.json",
    ]
    for filename in filenames:
        maybe_copy_file(os.path.join(src_dir, filename), os.path.join(dst_dir, filename))


def main():
    parser = argparse.ArgumentParser(
        description="Task arithmetic merge for Qwen base + instruct + coder + math experts"
    )
    parser.add_argument("--base", type=str, default=DEFAULT_BASE_PATH, help="Path to base model")
    parser.add_argument("--instruct", type=str, default=DEFAULT_INSTRUCT_PATH, help="Path to instruct expert")
    parser.add_argument("--code", type=str, default=DEFAULT_CODE_PATH, help="Path to coder expert")
    parser.add_argument("--math", type=str, default=DEFAULT_MATH_PATH, help="Path to math expert")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH, help="Output path for merged model")

    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Weight for instruct task vector")
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA, help="Weight for coder task vector")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA, help="Weight for math task vector")

    parser.add_argument("--load_dtype", type=str, default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--save_dtype", type=str, default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument(
        "--tokenizer_source",
        type=str,
        default=DEFAULT_TOKENIZER_SOURCE,
        choices=["base", "instruct", "code", "math"],
        help="Which model's tokenizer/chat template files to save",
    )
    args = parser.parse_args()

    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    load_dtype = dtype_map[args.load_dtype]
    save_dtype = dtype_map[args.save_dtype]

    os.makedirs(args.out, exist_ok=True)

    print("Step 1/8: checking configs ...")
    check_configs(args.base, args.instruct, args.code, args.math)

    print("Step 2/8: loading base model ...")
    merged_model = load_model_cpu(args.base, load_dtype)
    merged_sd = merged_model.state_dict()

    print("Step 3/8: cloning base state for delta computation ...")
    base_sd = {key: value.detach().cpu().clone() for key, value in merged_sd.items()}

    print("Step 4/8: loading instruct model ...")
    instruct_model = load_model_cpu(args.instruct, load_dtype)
    instruct_sd = instruct_model.state_dict()
    check_state_dict_keys(base_sd, instruct_sd, "instruct")
    add_task_vector_inplace(
        merged_sd=merged_sd,
        base_sd=base_sd,
        other_sd=instruct_sd,
        weight=args.alpha,
        other_name="instruct",
        save_dtype=save_dtype,
    )
    del instruct_model, instruct_sd
    gc.collect()

    print("Step 5/8: loading coder model ...")
    code_model = load_model_cpu(args.code, load_dtype)
    code_sd = code_model.state_dict()
    check_state_dict_keys(base_sd, code_sd, "coder")
    add_task_vector_inplace(
        merged_sd=merged_sd,
        base_sd=base_sd,
        other_sd=code_sd,
        weight=args.beta,
        other_name="coder",
        save_dtype=save_dtype,
    )
    del code_model, code_sd
    gc.collect()

    print("Step 6/8: loading math model ...")
    math_model = load_model_cpu(args.math, load_dtype)
    math_sd = math_model.state_dict()
    check_state_dict_keys(base_sd, math_sd, "math")
    add_task_vector_inplace(
        merged_sd=merged_sd,
        base_sd=base_sd,
        other_sd=math_sd,
        weight=args.gamma,
        other_name="math",
        save_dtype=save_dtype,
    )
    del math_model, math_sd, base_sd
    gc.collect()

    print("Step 7/8: saving merged model ...")
    merged_model.save_pretrained(
        args.out,
        safe_serialization=True,
        max_shard_size="2GB",
    )

    print("Step 8/8: saving tokenizer/chat assets ...")
    tokenizer_src = resolve_tokenizer_path(args)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=True)
    tokenizer.save_pretrained(args.out)
    copy_chat_assets(tokenizer_src, args.out)

    print("\nDone. Merged model saved to:")
    print(args.out)
    print(
        f"Used weights: alpha(instruct)={args.alpha}, beta(coder)={args.beta}, gamma(math)={args.gamma}"
    )
    print(f"Tokenizer source: {args.tokenizer_source} -> {tokenizer_src}")


if __name__ == "__main__":
    main()
