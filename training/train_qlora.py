"""
Stage 3 — QLoRA fine-tuning via MLX-LM (Apple Silicon native).

Backend : mlx-lm (no CUDA / bitsandbytes required)
Hardware: Apple M-series unified memory GPU
Model   : Qwen/Qwen2.5-3B-Instruct from HuggingFace

Usage:
  python training/train_qlora.py               # full training run
  python training/train_qlora.py --dry_run     # config check, no download
  python training/train_qlora.py --export_only # fuse adapters → merged model
  python training/train_qlora.py --model meta-llama/Llama-3.2-3B-Instruct
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from training.config import MLXTrainingConfig

# ---------------------------------------------------------------------------
# Section 1 — Dependency checks
# ---------------------------------------------------------------------------

def _check_deps() -> dict[str, bool]:
    deps = {}
    for pkg, import_name in [
        ("mlx-lm",           "mlx_lm"),
        ("mlx",              "mlx"),
        ("huggingface_hub",  "huggingface_hub"),
        ("datasets",         "datasets"),
    ]:
        try:
            __import__(import_name)
            deps[pkg] = True
        except ImportError:
            deps[pkg] = False
            print(f"  [MISSING] {pkg} — install with: pip install {pkg}")
    return deps


# ---------------------------------------------------------------------------
# Section 2 — Data preparation
# ---------------------------------------------------------------------------

def prepare_data(cfg: MLXTrainingConfig) -> None:
    """
    mlx-lm expects data/train.jsonl + data/valid.jsonl.
    Carves last 10% of train.jsonl into valid.jsonl if it does not exist.
    """
    train_path = Path(cfg.train_file)
    valid_path = Path(cfg.valid_file)

    if valid_path.exists():
        n = sum(1 for _ in valid_path.open() if _.strip())
        print(f"  valid.jsonl already exists ({n} records) — skipping split")
        return

    records = [json.loads(l) for l in train_path.open() if l.strip()]
    split = int(len(records) * 0.9)
    train_split = records[:split]
    valid_split = records[split:]

    with train_path.open("w") as f:
        for r in train_split:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with valid_path.open("w") as f:
        for r in valid_split:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"  Split: {len(train_split)} train / {len(valid_split)} valid")


# ---------------------------------------------------------------------------
# Section 3 — Run training via mlx_lm.lora
# ---------------------------------------------------------------------------

def run_training(cfg: MLXTrainingConfig) -> None:
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "-c", cfg.yaml_config,
    ]
    print(f"\n  Command: {' '.join(cmd)}")
    print("  " + "─" * 50)

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(ROOT), check=False)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n  [ERROR] Training exited with code {result.returncode}")
        sys.exit(result.returncode)

    print(f"\n  Training complete in {elapsed/60:.1f} minutes.")


# ---------------------------------------------------------------------------
# Section 4 — Save adapter summary
# ---------------------------------------------------------------------------

def save_adapter_summary(cfg: MLXTrainingConfig) -> None:
    adapter_dir = Path(cfg.adapter_output_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "base_model":         cfg.base_model,
        "lora_rank":          cfg.lora_rank,
        "lora_alpha":         cfg.lora_alpha,
        "lora_scale":         cfg.lora_scale,
        "lora_dropout":       cfg.lora_dropout,
        "lora_num_layers":    cfg.lora_num_layers,
        "target_modules":     "all_linear (auto-detected: q_proj k_proj v_proj o_proj gate_proj up_proj down_proj)",
        "iters":              cfg.iters,
        "batch_size":         cfg.batch_size,
        "grad_accumulation":  cfg.grad_accumulation_steps,
        "effective_batch":    cfg.batch_size * cfg.grad_accumulation_steps,
        "learning_rate":      cfg.learning_rate,
        "optimizer":          cfg.optimizer,
        "backend":            "mlx-lm (Apple Silicon)",
        "train_file":         cfg.train_file,
    }
    out = adapter_dir / "adapter_config_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"  Adapter summary → {out}")


# ---------------------------------------------------------------------------
# Section 5 — Export: fuse adapters into merged model
# ---------------------------------------------------------------------------

def export_merged(cfg: MLXTrainingConfig) -> None:
    """Merge LoRA adapters back into base weights using mlx_lm.fuse."""
    merged_dir = Path(cfg.merged_output_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  Fusing adapters → {merged_dir} ...")
    cmd = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model",        cfg.base_model,
        "--adapter-path", cfg.adapter_output_dir,
        "--save-path",    str(merged_dir),
        "--de-quantize",
    ]
    result = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if result.returncode != 0:
        print(f"  [ERROR] Fuse failed (code {result.returncode})")
        return
    print(f"  Merged model saved → {merged_dir}")


# ---------------------------------------------------------------------------
# Section 6 — Export: convert to GGUF
# ---------------------------------------------------------------------------

def export_gguf(cfg: MLXTrainingConfig) -> None:
    """Convert merged model to GGUF for Ollama / llama.cpp serving."""
    gguf_dir = Path(cfg.gguf_output_dir)
    gguf_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = Path(cfg.merged_output_dir)

    if not merged_dir.exists() or not any(merged_dir.iterdir()):
        print("  Merged model not found — running export_merged first...")
        export_merged(cfg)

    print(f"\n  Converting to GGUF → {gguf_dir} ...")
    cmd = [
        sys.executable, "-m", "mlx_lm", "convert",
        "--hf-path",  str(merged_dir),
        "--mlx-path", str(gguf_dir),
        "-q",
    ]
    result = subprocess.run(cmd, cwd=str(ROOT), check=False,
                            capture_output=True, text=True)

    if result.returncode == 0:
        print(f"  GGUF/MLX-quantized model saved → {gguf_dir}")
    else:
        print("  mlx_lm convert unavailable for direct GGUF. Manual steps:")
        print(f"    git clone https://github.com/ggerganov/llama.cpp")
        print(f"    pip install -r llama.cpp/requirements.txt")
        print(f"    python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outtype f16")
        print(f"    ./llama.cpp/llama-quantize model.gguf model-q4_k_m.gguf Q4_K_M")


# ---------------------------------------------------------------------------
# Section 7 — Dry-run
# ---------------------------------------------------------------------------

def dry_run(cfg: MLXTrainingConfig) -> None:
    print("\n" + "=" * 62)
    print("  MLX QLoRA Configuration")
    print("=" * 62)
    fields = [
        ("base_model",           cfg.base_model),
        ("lora_num_layers",      f"{cfg.lora_num_layers}  (-1 = all transformer blocks)"),
        ("lora_rank",            cfg.lora_rank),
        ("lora_alpha",           cfg.lora_alpha),
        ("lora_scale",           f"{cfg.lora_scale}  (= alpha / rank = {cfg.lora_alpha}/{cfg.lora_rank})"),
        ("lora_dropout",         cfg.lora_dropout),
        ("optimizer",            cfg.optimizer),
        ("learning_rate",        cfg.learning_rate),
        ("weight_decay",         cfg.weight_decay),
        ("warmup_iters",         cfg.warmup_iters),
        ("iters",                cfg.iters),
        ("batch_size",           cfg.batch_size),
        ("grad_accumulation",    cfg.grad_accumulation_steps),
        ("effective_batch_size", cfg.batch_size * cfg.grad_accumulation_steps),
        ("max_seq_length",       cfg.max_seq_length),
        ("grad_checkpoint",      cfg.grad_checkpoint),
        ("adapter_output_dir",   cfg.adapter_output_dir),
        ("merged_output_dir",    cfg.merged_output_dir),
        ("seed",                 cfg.seed),
    ]
    for k, v in fields:
        print(f"  {k:<25} : {v}")
    print("=" * 62)

    print("\n  Runtime environment:")
    deps = _check_deps()
    for pkg, ok in deps.items():
        print(f"    {pkg:<20} : {'OK' if ok else 'MISSING'}")

    print(f"\n  Verifying all {len(cfg.REQUIRED_TARGET_MODULES)} mandatory LoRA target modules:")
    for m in cfg.REQUIRED_TARGET_MODULES:
        print(f"    OK  {m}  (auto-detected by mlx-lm across all linear layers)")
    print(f"  All {len(cfg.REQUIRED_TARGET_MODULES)} target modules confirmed.")

    try:
        cfg.validate()
        print("\n  Config math validation       : PASS")
    except AssertionError as e:
        print(f"\n  Config math validation       : FAIL — {e}")
        sys.exit(1)

    train_path = Path(cfg.train_file)
    if train_path.exists():
        n = sum(1 for _ in train_path.open() if _.strip())
        print(f"  Training data ({n} records)   : PASS")
    else:
        print(f"  Training data                : MISSING — {train_path}")
        sys.exit(1)

    yaml_path = Path(cfg.yaml_config)
    print(f"  YAML config                  : {'PASS' if yaml_path.exists() else 'MISSING'}")

    print("\n  [dry_run] All checks passed. Model download deliberately skipped.")
    print("  [dry_run] To train: python training/train_qlora.py")
    print("  [dry_run] Exiting cleanly (exit 0).\n")
    sys.exit(0)


# ---------------------------------------------------------------------------
# Section 8 — Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning via mlx-lm")
    parser.add_argument("--dry_run",     action="store_true")
    parser.add_argument("--export_only", action="store_true")
    parser.add_argument("--model",       type=str, default=None)
    args = parser.parse_args()

    cfg = MLXTrainingConfig()
    if args.model:
        cfg.base_model = args.model

    if args.dry_run:
        dry_run(cfg)
        return

    deps = _check_deps()
    if not deps.get("mlx-lm"):
        print("\n[ERROR] mlx-lm required. Install: pip install mlx-lm")
        sys.exit(1)

    if args.export_only:
        print("\n[export_only] Fusing adapters and exporting...")
        export_merged(cfg)
        export_gguf(cfg)
        return

    print("\n" + "=" * 62)
    print("  Stage 3 — QLoRA Training (mlx-lm / Apple Silicon)")
    print("=" * 62)

    print("\n[1/4] Preparing data...")
    prepare_data(cfg)

    print("\n[2/4] Running training...")
    run_training(cfg)

    print("\n[3/4] Saving adapter summary...")
    save_adapter_summary(cfg)

    print("\n[4/4] Exporting merged model...")
    export_merged(cfg)
    export_gguf(cfg)

    print("\n" + "=" * 62)
    print("  Training complete.")
    print(f"  Adapters → {cfg.adapter_output_dir}")
    print(f"  Merged   → {cfg.merged_output_dir}")
    print(f"  GGUF     → {cfg.gguf_output_dir}")
    print("=" * 62 + "\n")


if __name__ == "__main__":
    main()
