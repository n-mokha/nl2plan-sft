from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

ROOT = Path(__file__).parent.parent


@dataclass
class MLXTrainingConfig:
    """MLX-LM QLoRA configuration — Apple Silicon native, no CUDA required."""

    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    max_seq_length: int = 2048

    # LoRA — same hyperparameters as the original QLoRA spec
    # num_layers=-1 → all transformer blocks
    # keys not specified → auto-detects all 7 linear layer types
    lora_num_layers: int = -1
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_scale: float = 2.0        # alpha / rank = 32 / 16
    lora_dropout: float = 0.05

    REQUIRED_TARGET_MODULES: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    # Optimizer
    optimizer: str = "adamw"
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_iters: int = 50         # 5% of 1000 iters

    # Training loop
    iters: int = 1000
    batch_size: int = 4
    grad_accumulation_steps: int = 4
    grad_checkpoint: bool = True
    steps_per_report: int = 10
    steps_per_eval: int = 100
    save_every: int = 100
    val_batches: int = 10

    # Paths
    data_dir: str = str(ROOT / "data")
    train_file: str = str(ROOT / "data" / "train.jsonl")
    valid_file: str = str(ROOT / "data" / "valid.jsonl")
    yaml_config: str = str(ROOT / "training" / "mlx_config.yaml")
    adapter_output_dir: str = str(ROOT / "training" / "adapters")
    merged_output_dir: str = str(ROOT / "training" / "merged_bf16")
    gguf_output_dir: str = str(ROOT / "training" / "gguf")
    seed: int = 42

    def validate(self) -> None:
        assert self.lora_rank > 0
        assert abs(self.lora_scale - self.lora_alpha / self.lora_rank) < 1e-6, \
            f"lora_scale must equal alpha/rank = {self.lora_alpha}/{self.lora_rank}"
        assert 0.0 <= self.lora_dropout < 1.0


@dataclass
class QLoRAConfig:
    # Model selection — Qwen2.5-3B-Instruct is the primary target;
    # swap to the Llama alternate by passing base_model at instantiation.
    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    alternate_model: str = "meta-llama/Llama-3.2-3B-Instruct"

    # 4-bit NF4 quantization
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    # All 7 attention + MLP projection layers — covering full transformer block.
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ])

    # Optimizer
    optim: str = "paged_adamw_8bit"
    lr: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01

    # Training loop
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_strategy: str = "epoch"

    # SFTTrainer dataset field — matches the `text` key in train.jsonl
    dataset_text_field: str = "text"

    # Output paths
    adapter_output_dir: str = "training/adapters"
    checkpoint_dir: str = "training/checkpoints"
    merged_bf16_dir: str = "training/merged_bf16"
    gguf_output_dir: str = "training/gguf"
    gguf_quantization: str = "q4_k_m"

    # Sequence length and reproducibility
    max_seq_length: int = 2048
    seed: int = 42

    REQUIRED_TARGET_MODULES = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    def validate(self) -> None:
        """Raise if any mandatory LoRA target is missing from the config."""
        missing = [m for m in self.REQUIRED_TARGET_MODULES if m not in self.target_modules]
        if missing:
            raise ValueError(f"target_modules is missing required entries: {missing}")
