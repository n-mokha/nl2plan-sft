"""
Qwen2.5 native ChatML formatting utilities.

Qwen2.5-Instruct uses the ChatML chat template:
  <|im_start|>{role}\n{content}<|im_end|>\n

The `text` field produced here is what Unsloth/PEFT SFT trainers consume
directly when `dataset_text_field="text"` is set, bypassing any tokenizer
chat-template application. Storing the pre-formatted text avoids silent
template mismatches between Llama and Qwen model families.
"""

from __future__ import annotations

CHATML_IM_START = "<|im_start|>"
CHATML_IM_END = "<|im_end|>"

# Qwen2.5 special tokens used by the tokenizer
CHATML_EOS = "<|im_end|>"


def format_chatml_text(
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """
    Serialize a messages list to the Qwen2.5 ChatML string.

    Training records should have add_generation_prompt=False so the
    EOS token after the assistant turn is included in the loss window.
    Inference prompts should pass add_generation_prompt=True.
    """
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"{CHATML_IM_START}{role}\n{content}{CHATML_IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{CHATML_IM_START}assistant\n")
    return "".join(parts)


def format_inference_prompt(system: str, user: str) -> str:
    """Produce a prompt string ready for greedy/constrained decoding at inference."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return format_chatml_text(messages, add_generation_prompt=True)
