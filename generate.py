from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from models import MiniLLM, ModelConfig
from utils import get_device


def load_model(checkpoint_path: Path, device: torch.device) -> MiniLLM:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ModelConfig(**checkpoint["model_config"])
    model = MiniLLM(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a trained MiniLLM checkpoint")
    parser.add_argument("--checkpoint", type=str, default="out/checkpoints/best.pt")
    parser.add_argument("--tokenizer", type=str, default="out/tokenizer")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--do_sample", action="store_true")
    args = parser.parse_args()

    device = get_device()

    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = Path(args.tokenizer)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = load_model(checkpoint_path, device)

    if len(tokenizer) != model.config.vocab_size:
        raise RuntimeError(
            f"Tokenizer/model mismatch: len(tokenizer)={len(tokenizer)} "
            f"vs vocab_size={model.config.vocab_size}"
        )

    prompt = f"<|user|>\n{args.prompt.strip()}\n<|assistant|>"
    input_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)

    with torch.no_grad():
        output_ids = model.generate(
            idx=input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=args.do_sample,
        )

    generated_only = output_ids[0, input_ids.shape[1]:]
    text = tokenizer.decode(generated_only.tolist(), skip_special_tokens=False)
    print(text.strip())


if __name__ == "__main__":
    main()
