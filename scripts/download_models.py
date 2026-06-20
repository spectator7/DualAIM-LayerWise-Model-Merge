#!/usr/bin/env python3
"""
下载本项目所需的所有原始模型。

支持三个模型系列：
    tinyllama  — TinyLlama-1.1B 及社区合并变体
    qwen       — Qwen2.5-1.5B 系列（Base / Math / Instruct / Coder）
    clip       — CLIP-ViT-Base-Patch32

使用方法：
    # 下载全部模型
    python scripts/download_models.py

    # 只下载某个系列
    python scripts/download_models.py --family tinyllama
    python scripts/download_models.py --family qwen
    python scripts/download_models.py --family clip

    # 使用代理（默认）
    python scripts/download_models.py --proxy http://127.0.0.1:7897

    # 直连
    python scripts/download_models.py --no-proxy

    # 只下载特定模型（指定简称）
    python scripts/download_models.py --family qwen --model base instruct
    python scripts/download_models.py --family tinyllama --model chat mathcode
"""

import os
import sys
import argparse
from pathlib import Path

# ============================================================
# 项目路径
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HF_HOME = PROJECT_ROOT / ".cache" / "huggingface"

# ============================================================
# 模型定义
# ============================================================

# --- TinyLlama 系列 ---
TINYLLAMA_MODELS = {
    "base": {
        "repo": "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        "local_name": "TinyLlama-1.1B-base",
        "save_dir": PROJECT_ROOT / "tinyllama_models" / "TinyLlama-1.1B-base",
        "desc": "基础预训练模型 (intermediate checkpoint 1431k steps)",
        "size": "~8.8G",
    },
    "chat": {
        "repo": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "local_name": "TinyLlama-1.1B-Chat-v1.0",
        "save_dir": PROJECT_ROOT / "tinyllama_models" / "TinyLlama-1.1B-Chat-v1.0",
        "desc": "对话/指令微调模型",
        "size": "~4.4G",
    },
    "mathcode": {
        "repo": "TinyLlama/TinyLlama_v1.1_math_code",
        "local_name": "TinyLlama-1.1B-MathCode",
        "save_dir": PROJECT_ROOT / "tinyllama_models" / "TinyLlama-1.1B-MathCode",
        "desc": "数学+代码专家模型",
        "size": "~4.4G",
    },
    "slerp": {
        "repo": "arirajuns/TinyLlama-1.1B-Slerp-v1",
        "local_name": "TinyLlama-1.1B-Slerp-v1",
        "save_dir": PROJECT_ROOT / "tinyllama_models" / "TinyLlama-1.1B-Slerp-v1",
        "desc": "SLERP 合并社区模型 (base+chat)",
        "size": "~4.4G",
    },
    "ta": {
        "repo": "appvoid/dot-v2.0",
        "local_name": "TinyLlama-dot-v2.0-TA",
        "save_dir": PROJECT_ROOT / "tinyllama_models" / "TinyLlama-dot-v2.0-TA",
        "desc": "Task Arithmetic 合并社区模型 (DOT v2.0)",
        "size": "~4.4G",
    },
}

# --- Qwen2.5 系列 ---
QWEN_MODELS = {
    "base": {
        "repo": "Qwen/Qwen2.5-1.5B",
        "local_name": "Qwen2.5-1.5B",
        "save_dir": PROJECT_ROOT / "models" / "pure_init" / "Qwen2.5-1.5B",
        "desc": "Qwen2.5-1.5B 基础预训练模型",
        "size": "~3.1G",
    },
    "math": {
        "repo": "Qwen/Qwen2.5-Math-1.5B",
        "local_name": "Qwen2.5-Math-1.5B",
        "save_dir": PROJECT_ROOT / "models" / "pure_init" / "Qwen2.5-Math-1.5B",
        "desc": "Qwen2.5-1.5B 数学专家模型",
        "size": "~3.1G",
    },
    "instruct": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "local_name": "Qwen2.5-1.5B-Instruct",
        "save_dir": PROJECT_ROOT / "models" / "pure_init" / "Qwen2.5-1.5B-Instruct",
        "desc": "Qwen2.5-1.5B 指令微调模型",
        "size": "~3.1G",
    },
    "coder": {
        "repo": "Qwen/Qwen2.5-Coder-1.5B",
        "local_name": "Qwen2.5-Coder-1.5B",
        "save_dir": PROJECT_ROOT / "models" / "pure_init" / "Qwen2.5-Coder-1.5B",
        "desc": "Qwen2.5-1.5B 代码专家模型",
        "size": "~3.1G",
    },
}

# --- CLIP 系列 ---
CLIP_MODELS = {
    "base": {
        "repo": "openai/clip-vit-base-patch32",
        "local_name": "clip-vit-base-patch32",
        "save_dir": PROJECT_ROOT / "models" / "clip_merge" / "clip-vit-base-patch32",
        "desc": "CLIP ViT-B/32 基础模型 (OpenAI)",
        "size": "~600M",
    },
    "eurosat": {
        "repo": "tanganke/clip-vit-base-patch32_eurosat",
        "local_name": "clip-vit-base-patch32_eurosat",
        "save_dir": PROJECT_ROOT / "models" / "clip_merge" / "clip-vit-base-patch32_eurosat",
        "desc": "CLIP ViT-B/32 在 EuroSAT (卫星图像) 上微调的专家模型",
        "size": "~600M",
    },
    "gtsrb": {
        "repo": "tanganke/clip-vit-base-patch32_gtsrb",
        "local_name": "clip-vit-base-patch32_gtsrb",
        "save_dir": PROJECT_ROOT / "models" / "clip_merge" / "clip-vit-base-patch32_gtsrb",
        "desc": "CLIP ViT-B/32 在 GTSRB (交通标志) 上微调的专家模型",
        "size": "~600M",
    },
    "dtd": {
        "repo": "tanganke/clip-vit-base-patch32_dtd",
        "local_name": "clip-vit-base-patch32_dtd",
        "save_dir": PROJECT_ROOT / "models" / "clip_merge" / "clip-vit-base-patch32_dtd",
        "desc": "CLIP ViT-B/32 在 DTD (纹理) 上微调的专家模型",
        "size": "~600M",
    },
}

# ============================================================
# 参数解析
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="下载本项目所需的所有原始模型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    python scripts/download_models.py                          # 下载全部
    python scripts/download_models.py --family tinyllama       # 只下载 TinyLlama
    python scripts/download_models.py --family qwen --model base math  # 指定模型
    python scripts/download_models.py --no-proxy               # 直连
        """,
    )
    parser.add_argument(
        "--family",
        type=str,
        nargs="+",
        default=["tinyllama", "qwen", "clip"],
        help="模型系列: tinyllama, qwen, clip (默认: 全部)",
    )
    parser.add_argument(
        "--model",
        type=str,
        nargs="+",
        help="只下载指定简称的模型 (如 base, chat, math, instruct, coder)",
    )
    parser.add_argument(
        "--proxy",
        type=str,
        default="http://127.0.0.1:7897",
        help="HTTP(S) 代理地址 (默认: http://127.0.0.1:7897)",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="不使用代理",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="并行下载线程数 (默认: 8)",
    )
    return parser.parse_args()


# ============================================================
# 下载逻辑
# ============================================================

def check_hf_library():
    """检查 huggingface_hub 库是否可用."""
    print("=" * 60)
    print("[检查] huggingface_hub 库")
    try:
        import huggingface_hub
        print(f"  ✓ huggingface_hub {huggingface_hub.__version__}")
        return True
    except ImportError:
        print("  ✗ huggingface_hub 未安装")
        print("  请运行: pip install huggingface_hub")
        return False


def download_family(family_name, models_dict, args):
    """下载一个模型系列."""
    from huggingface_hub import snapshot_download

    # 筛选模型
    if args.model:
        models_to_dl = {k: v for k, v in models_dict.items() if k in args.model}
        if not models_to_dl:
            print(f"  [跳过] {family_name}: 没有匹配的模型 ({list(args.model)})")
            return 0, 0, []
    else:
        models_to_dl = models_dict

    print(f"\n{'#' * 60}")
    print(f"# 系列: {family_name} ({len(models_to_dl)} 个模型)")
    print(f"{'#' * 60}")

    success = 0
    skipped = 0
    failed = []

    for key, model in models_to_dl.items():
        local_dir = model["save_dir"]
        print(f"\n  [{key}] {model['local_name']}")
        print(f"    仓库: {model['repo']}")
        print(f"    描述: {model['desc']}")
        print(f"    大小: {model['size']}")
        print(f"    保存: {local_dir}")

        if (local_dir / "config.json").exists():
            print(f"    → 已存在，跳过")
            skipped += 1
            continue

        local_dir.parent.mkdir(parents=True, exist_ok=True)

        try:
            snapshot_download(
                repo_id=model["repo"],
                local_dir=str(local_dir),
                max_workers=args.max_workers,
                local_dir_use_symlinks=False,
            )
            print(f"    ✓ 下载完成")
            success += 1
        except Exception as e:
            print(f"    ✗ 下载失败: {e}")
            failed.append(model["local_name"])

    return success, skipped, failed


def main():
    args = parse_args()

    # 环境设置
    HF_HOME.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_HOME)

    # 清除镜像设置（镜像 CDN 对大文件下载可能不可用）
    os.environ.pop("HF_ENDPOINT", None)

    # 代理
    if not args.no_proxy and args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
        print(f"[代理] {args.proxy}")
    else:
        os.environ.pop("HTTP_PROXY", None)
        os.environ.pop("HTTPS_PROXY", None)
        print("[代理] 直连")

    print(f"[缓存] HF_HOME = {HF_HOME}")

    if not check_hf_library():
        sys.exit(1)

    # 各系列模型
    ALL_FAMILIES = {
        "tinyllama": TINYLLAMA_MODELS,
        "qwen": QWEN_MODELS,
        "clip": CLIP_MODELS,
    }

    total_success = 0
    total_skipped = 0
    total_failed = []

    for fam in args.family:
        if fam not in ALL_FAMILIES:
            print(f"[警告] 未知系列: {fam}，可用: {list(ALL_FAMILIES.keys())}")
            continue
        s, k, f = download_family(fam, ALL_FAMILIES[fam], args)
        total_success += s
        total_skipped += k
        total_failed.extend(f)

    # 总结
    print(f"\n{'=' * 60}")
    print(f"全部完成: {total_success} 成功, {total_skipped} 跳过, {len(total_failed)} 失败")
    if total_failed:
        print(f"失败列表: {', '.join(total_failed)}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
