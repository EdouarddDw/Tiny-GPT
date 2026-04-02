from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.hooks import RemovableHandle
from transformers import AutoTokenizer

from models import MiniLLM, ModelConfig
from utils import get_device


RUN_DIR = Path("runs/chatbot/first_real_ddp_run")
PRIMARY_CHECKPOINT_PATH = RUN_DIR / "snapshots" / "best.pt"
FALLBACK_CHECKPOINT_PATH = RUN_DIR / "checkpoints" / "best.pt"
TOKENIZER_DIR = RUN_DIR / "tokenizer"
FIGURES_DIR = RUN_DIR / "figures"


def ensure_exists(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at: {path}")
    return path


def resolve_checkpoint_path() -> Path:
    if PRIMARY_CHECKPOINT_PATH.exists():
        return PRIMARY_CHECKPOINT_PATH
    return ensure_exists(FALLBACK_CHECKPOINT_PATH, "Checkpoint")


def load_model_and_tokenizer(device: torch.device) -> tuple[MiniLLM, AutoTokenizer]:
    checkpoint_path = resolve_checkpoint_path()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = ModelConfig(**checkpoint["model_config"])
    model = MiniLLM(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ensure_exists(TOKENIZER_DIR, "Tokenizer directory")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

    if len(tokenizer) != model.config.vocab_size:
        raise RuntimeError(
            f"Tokenizer/model mismatch: len(tokenizer)={len(tokenizer)} "
            f"vs vocab_size={model.config.vocab_size}"
        )

    return model, tokenizer


def format_prompt(prompt: str) -> str:
    return f"<|user|>\n{prompt.strip()}\n<|assistant|>\n"


def tokenize_prompt(tokenizer, prompt: str) -> torch.Tensor:
    prompt_text = format_prompt(prompt)
    return tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"]


def decode_token(tokenizer, token_id: int) -> str:
    token_text = tokenizer.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return token_text.replace("\n", "\\n")


def sanitize_filename(text: str, limit: int = 48) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")
    if not cleaned:
        cleaned = "prompt"
    return cleaned[:limit]


def save_or_show_figure(fig: plt.Figure, mode: str, prompt: str, save: bool, suffix: str = "") -> None:
    if save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        prompt_slug = sanitize_filename(prompt)
        suffix_part = f"_{suffix}" if suffix else ""
        figure_path = FIGURES_DIR / f"{mode}_{prompt_slug}{suffix_part}.png"
        fig.savefig(figure_path, dpi=200, bbox_inches="tight")
        print(f"Saved figure to {figure_path}")
        plt.close(fig)
        return

    plt.show()
    plt.close(fig)


def register_output_hooks(model: MiniLLM) -> tuple[list[torch.Tensor], list[RemovableHandle]]:
    captured_states: list[torch.Tensor] = []
    handles: list[RemovableHandle] = []

    def capture_output(_module, _inputs, output):
        captured_states.append(output.detach().clone())

    for block in model.blocks:
        handles.append(block.register_forward_hook(capture_output))

    handles.append(model.ln_f.register_forward_hook(capture_output))
    return captured_states, handles


@torch.no_grad()
def collect_hidden_states(model: MiniLLM, input_ids: torch.Tensor) -> list[torch.Tensor]:
    captured_states, handles = register_output_hooks(model)
    try:
        token_embeddings = model.token_embedding_table(input_ids)
        position_ids = torch.arange(input_ids.size(1), device=input_ids.device)
        position_embeddings = model.position_embedding_table(position_ids)
        residual_stream = token_embeddings + position_embeddings

        model(input_ids)

        hidden_states = [residual_stream.detach().clone()]
        hidden_states.extend(captured_states)
        return hidden_states
    finally:
        for handle in handles:
            handle.remove()


def layer_labels(model: MiniLLM) -> list[str]:
    labels = ["embedding"]
    labels.extend(f"block {index + 1}" for index in range(model.config.n_layer))
    labels.append("ln_f")
    return labels


def prepare_model_input(model: MiniLLM, tokenizer, prompt: str) -> torch.Tensor:
    input_ids = tokenize_prompt(tokenizer, prompt)
    if input_ids.size(1) > model.config.block_size:
        input_ids = input_ids[:, -model.config.block_size :]
    return input_ids


def run_generation(model: MiniLLM, tokenizer, prompt: str, temperature: float, max_new_tokens: int) -> None:
    device = next(model.parameters()).device
    input_ids = tokenize_prompt(tokenizer, prompt).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            idx=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
        )

    generated_ids = output_ids[0, input_ids.shape[1] :].tolist()
    stop_ids = {token_id for token_id in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|user|>")) if token_id is not None}

    trimmed_ids: list[int] = []
    for token_id in generated_ids:
        if token_id in stop_ids:
            break
        trimmed_ids.append(token_id)

    print(tokenizer.decode(trimmed_ids, skip_special_tokens=False).strip())


def plot_hidden_norms(model: MiniLLM, tokenizer, prompt: str, save: bool) -> None:
    device = next(model.parameters()).device
    input_ids = prepare_model_input(model, tokenizer, prompt).to(device)

    hidden_states = collect_hidden_states(model, input_ids)
    labels = layer_labels(model)
    norms = [state.squeeze(0).norm(dim=-1).mean().item() for state in hidden_states]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(len(norms)), norms, marker="o", linewidth=2)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean L2 norm over sequence")
    ax.set_title("Residual stream norm across layers")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    save_or_show_figure(fig, mode="hidden_norms", prompt=prompt, save=save)


def token_labels(tokenizer, input_ids: torch.Tensor) -> list[str]:
    return [decode_token(tokenizer, token_id) for token_id in input_ids[0].tolist()]


def register_attention_hooks(model: MiniLLM) -> tuple[list[list[torch.Tensor | None]], list[RemovableHandle]]:
    captured_inputs: list[list[torch.Tensor | None]] = [
        [None for _ in block.attn.heads] for block in model.blocks
    ]
    handles: list[RemovableHandle] = []

    def make_hook(block_index: int, head_index: int):
        def capture_input(_module, inputs, _output):
            if not inputs:
                return
            x = inputs[0]
            if not torch.is_tensor(x):
                return
            captured_inputs[block_index][head_index] = x.detach().clone()

        return capture_input

    for block_index, block in enumerate(model.blocks):
        for head_index, head in enumerate(block.attn.heads):
            handles.append(head.register_forward_hook(make_hook(block_index, head_index)))

    return captured_inputs, handles


@torch.no_grad()
def collect_attention_maps(model: MiniLLM, input_ids: torch.Tensor) -> list[torch.Tensor]:
    captured_inputs, handles = register_attention_hooks(model)
    try:
        model(input_ids)

        attention_maps: list[torch.Tensor] = []
        for block_index, block in enumerate(model.blocks):
            head_maps: list[torch.Tensor] = []
            for head_index, head in enumerate(block.attn.heads):
                x = captured_inputs[block_index][head_index]
                if x is None:
                    raise RuntimeError(
                        f"Could not capture the input to block {block_index + 1}, head {head_index}."
                    )

                _, T, _ = x.shape
                k = head.key(x)
                q = head.query(x)
                att = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
                att = att.masked_fill(head.tril[:T, :T] == 0, float("-inf"))
                att = F.softmax(att, dim=-1)
                head_maps.append(att.detach().clone())

            attention_maps.append(torch.stack(head_maps, dim=1))

        return attention_maps
    finally:
        for handle in handles:
            handle.remove()


def plot_token_evolution(model: MiniLLM, tokenizer, prompt: str, token_index: int, save: bool) -> None:
    device = next(model.parameters()).device
    input_ids = prepare_model_input(model, tokenizer, prompt).to(device)

    hidden_states = collect_hidden_states(model, input_ids)
    labels = layer_labels(model)

    sequence_length = input_ids.size(1)
    if token_index < 0:
        token_index += sequence_length
    if token_index < 0 or token_index >= sequence_length:
        raise IndexError(f"token_index={token_index} is out of range for the model input length {sequence_length}")

    token_vectors = [state[0, token_index, :].detach().cpu() for state in hidden_states]
    final_vector = token_vectors[-1]
    norms = [vector.norm().item() for vector in token_vectors]
    cosine_to_final = [F.cosine_similarity(vector, final_vector, dim=0).item() for vector in token_vectors]

    token_text = decode_token(tokenizer, input_ids[0, token_index].item())
    print(f"Tracking token {token_index}: {token_text}")
    print("Layer        Norm      Cosine-to-final")
    for label, norm_value, cosine_value in zip(labels, norms, cosine_to_final):
        print(f"{label:<12} {norm_value:>8.4f} {cosine_value:>15.4f}")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    layer_positions = range(len(labels))

    axes[0].plot(layer_positions, norms, marker="o", linewidth=2, color="#1f77b4")
    axes[0].set_ylabel("L2 norm")
    axes[0].set_title(f"Token representation evolution for token {token_index}: {token_text}")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(layer_positions, cosine_to_final, marker="o", linewidth=2, color="#d62728")
    axes[1].set_xticks(list(layer_positions))
    axes[1].set_xticklabels(labels, rotation=30, ha="right")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Cosine to final layer")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    save_or_show_figure(fig, mode="token_evolution", prompt=prompt, save=save, suffix=f"token_{token_index}")


def plot_top5_next(model: MiniLLM, tokenizer, prompt: str, save: bool) -> None:
    device = next(model.parameters()).device
    input_ids = prepare_model_input(model, tokenizer, prompt).to(device)

    with torch.no_grad():
        logits, _ = model(input_ids)

    next_token_logits = logits[0, -1, :]
    probabilities = F.softmax(next_token_logits, dim=-1)
    top_probs, top_indices = torch.topk(probabilities, k=5)

    candidate_tokens = [decode_token(tokenizer, token_id.item()) for token_id in top_indices]
    candidate_probs = top_probs.detach().cpu().tolist()

    print("Top-5 next-token candidates:")
    for rank, (token_text, probability) in enumerate(zip(candidate_tokens, candidate_probs), start=1):
        print(f"{rank}. {token_text}  ({probability:.4f})")

    fig, ax = plt.subplots(figsize=(10, 5))
    y_positions = list(range(len(candidate_tokens)))
    ax.barh(y_positions, candidate_probs, color="#2ca02c")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(candidate_tokens)
    ax.invert_yaxis()
    ax.set_xlabel("Probability")
    ax.set_title("Top-5 next-token probabilities")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()

    save_or_show_figure(fig, mode="top5_next", prompt=prompt, save=save)


# Logit lens plotting function
def plot_logit_lens(model: MiniLLM, tokenizer, prompt: str, save: bool, top_k: int = 5) -> None:
    device = next(model.parameters()).device
    input_ids = prepare_model_input(model, tokenizer, prompt).to(device)

    hidden_states = collect_hidden_states(model, input_ids)
    labels = layer_labels(model)

    if not hasattr(model, "lm_head"):
        raise RuntimeError("Model does not expose an lm_head, so logit lens analysis cannot be computed.")

    final_logits = model.lm_head(hidden_states[-1])
    final_probs = F.softmax(final_logits[0, -1, :], dim=-1)
    final_top_probs, final_top_indices = torch.topk(final_probs, k=top_k)
    tracked_token_ids = final_top_indices.tolist()
    tracked_token_labels = [decode_token(tokenizer, token_id) for token_id in tracked_token_ids]

    print("Logit lens: top next-token predictions by layer")
    print("Layer        Top token                      Prob")

    tracked_probabilities: list[list[float]] = []

    for index, state in enumerate(hidden_states):
        if index == len(hidden_states) - 1:
            state_for_logits = state
        else:
            state_for_logits = model.ln_f(state)

        logits = model.lm_head(state_for_logits)
        next_token_logits = logits[0, -1, :]
        probabilities = F.softmax(next_token_logits, dim=-1)

        top_prob, top_index = torch.topk(probabilities, k=1)
        top_token = decode_token(tokenizer, top_index.item())
        print(f"{labels[index]:<12} {top_token:<30} {top_prob.item():>7.4f}")

        layer_probs = [probabilities[token_id].item() for token_id in tracked_token_ids]
        tracked_probabilities.append(layer_probs)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    layer_positions = range(len(labels))

    final_top_prob_values = []
    final_top_token_texts = []
    for index, state in enumerate(hidden_states):
        if index == len(hidden_states) - 1:
            state_for_logits = state
        else:
            state_for_logits = model.ln_f(state)

        logits = model.lm_head(state_for_logits)
        probabilities = F.softmax(logits[0, -1, :], dim=-1)
        top_prob, top_index = torch.topk(probabilities, k=1)
        final_top_prob_values.append(top_prob.item())
        final_top_token_texts.append(decode_token(tokenizer, top_index.item()))

    axes[0].plot(layer_positions, final_top_prob_values, marker="o", linewidth=2)
    axes[0].set_ylabel("Top-1 probability")
    axes[0].set_title("Logit lens across layers")
    axes[0].grid(True, alpha=0.3)

    for xpos, ypos, text in zip(layer_positions, final_top_prob_values, final_top_token_texts):
        axes[0].annotate(text, (xpos, ypos), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    for token_position, token_label in enumerate(tracked_token_labels):
        axes[1].plot(
            layer_positions,
            [layer_probs[token_position] for layer_probs in tracked_probabilities],
            marker="o",
            linewidth=2,
            label=token_label,
        )

    axes[1].set_xticks(list(layer_positions))
    axes[1].set_xticklabels(labels, rotation=30, ha="right")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Probability")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(title="Final top tokens")

    fig.tight_layout()
    save_or_show_figure(fig, mode="logit_lens", prompt=prompt, save=save)


def plot_attention_map(model: MiniLLM, tokenizer, prompt: str, layer_index: int, head_index: int | None, save: bool) -> None:
    device = next(model.parameters()).device
    input_ids = prepare_model_input(model, tokenizer, prompt).to(device)

    attention_maps = collect_attention_maps(model, input_ids)
    num_layers = len(attention_maps)
    print(f"Captured attention from {num_layers} layers")

    if layer_index < 0:
        layer_index += num_layers
    if layer_index < 0 or layer_index >= num_layers:
        raise IndexError(f"layer_index={layer_index} is out of range for {num_layers} captured attention layers")

    layer_attention = attention_maps[layer_index][0].detach().cpu()
    if layer_attention.dim() != 3:
        raise RuntimeError(f"Expected attention tensor of shape [heads, seq, seq], got {tuple(layer_attention.shape)}")

    num_heads = layer_attention.size(0)
    if head_index is None:
        attention_matrix = layer_attention.mean(dim=0)
        title_suffix = "head average"
    else:
        if head_index < 0:
            head_index += num_heads
        if head_index < 0 or head_index >= num_heads:
            raise IndexError(f"head_index={head_index} is out of range for {num_heads} heads")
        attention_matrix = layer_attention[head_index]
        title_suffix = f"head {head_index}"

    labels = token_labels(tokenizer, input_ids)

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(attention_matrix.numpy(), aspect="auto", origin="upper")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Source token")
    ax.set_ylabel("Target token")
    ax.set_title(f"Attention map, layer {layer_index}, {title_suffix}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Attention weight")
    fig.tight_layout()

    suffix = f"layer_{layer_index}" if head_index is None else f"layer_{layer_index}_head_{head_index}"
    save_or_show_figure(fig, mode="attention_map", prompt=prompt, save=save, suffix=suffix)



def plot_layer_deltas(model: MiniLLM, tokenizer, prompt: str, save: bool) -> None:
    device = next(model.parameters()).device
    input_ids = prepare_model_input(model, tokenizer, prompt).to(device)

    hidden_states = collect_hidden_states(model, input_ids)
    labels = layer_labels(model)

    delta_labels = [f"{labels[index]} → {labels[index + 1]}" for index in range(len(labels) - 1)]
    delta_norms = [
        (hidden_states[index + 1] - hidden_states[index]).squeeze(0).norm(dim=-1).mean().item()
        for index in range(len(hidden_states) - 1)
    ]
    cosine_consecutive = [
        F.cosine_similarity(hidden_states[index].squeeze(0), hidden_states[index + 1].squeeze(0), dim=-1).mean().item()
        for index in range(len(hidden_states) - 1)
    ]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    x_positions = range(len(delta_labels))

    axes[0].plot(x_positions, delta_norms, marker="o", linewidth=2)
    axes[0].set_ylabel("Mean L2 delta")
    axes[0].set_title("Layer to layer representation change")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_positions, cosine_consecutive, marker="o", linewidth=2)
    axes[1].set_xticks(list(x_positions))
    axes[1].set_xticklabels(delta_labels, rotation=35, ha="right")
    axes[1].set_xlabel("Transition")
    axes[1].set_ylabel("Mean cosine similarity")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    save_or_show_figure(fig, mode="layer_deltas", prompt=prompt, save=save)



def plot_token_change_heatmap(model: MiniLLM, tokenizer, prompt: str, save: bool) -> None:
    device = next(model.parameters()).device
    input_ids = prepare_model_input(model, tokenizer, prompt).to(device)

    hidden_states = collect_hidden_states(model, input_ids)
    labels = layer_labels(model)
    transition_labels = [f"{labels[index]} → {labels[index + 1]}" for index in range(len(labels) - 1)]
    token_names = token_labels(tokenizer, input_ids)

    changes = torch.stack(
        [
            (hidden_states[index + 1] - hidden_states[index]).squeeze(0).norm(dim=-1).cpu()
            for index in range(len(hidden_states) - 1)
        ],
        dim=0,
    )

    fig, ax = plt.subplots(figsize=(max(10, 0.5 * len(token_names)), 7))
    image = ax.imshow(changes.numpy(), aspect="auto", origin="upper")
    ax.set_xticks(range(len(token_names)))
    ax.set_xticklabels(token_names, rotation=90)
    ax.set_yticks(range(len(transition_labels)))
    ax.set_yticklabels(transition_labels)
    ax.set_xlabel("Token position")
    ax.set_ylabel("Layer transition")
    ax.set_title("Per token change magnitude across layers")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="L2 delta")
    fig.tight_layout()

    save_or_show_figure(fig, mode="token_change_heatmap", prompt=prompt, save=save)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze a trained MiniLLM checkpoint")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "generate",
            "hidden_norms",
            "token_evolution",
            "top5_next",
            "logit_lens",
            "attention_map",
            "layer_deltas",
            "token_change_heatmap",
        ],
        help="Analysis mode to run",
    )
    parser.add_argument("--prompt", type=str, required=True, help="Prompt to analyze")
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature used for generation",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Maximum new tokens to generate in generate mode",
    )
    parser.add_argument(
        "--token_index",
        type=int,
        default=None,
        help="Token index to inspect in token_evolution mode",
    )
    parser.add_argument(
        "--layer_index",
        type=int,
        default=-1,
        help="Layer index to inspect in attention_map mode. Negative indices are supported.",
    )
    parser.add_argument(
        "--head_index",
        type=int,
        default=None,
        help="Head index to inspect in attention_map mode. Leave unset to average over heads.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save plots to the run's figures/ directory instead of displaying them",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    device = get_device()
    model, tokenizer = load_model_and_tokenizer(device)

    if args.mode == "generate":
        if args.temperature <= 0:
            raise ValueError("--temperature must be > 0")
        run_generation(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )
        return

    if args.mode == "hidden_norms":
        plot_hidden_norms(model=model, tokenizer=tokenizer, prompt=args.prompt, save=args.save)
        return

    if args.mode == "attention_map":
        plot_attention_map(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            layer_index=args.layer_index,
            head_index=args.head_index,
            save=args.save,
        )
        return

    if args.mode == "layer_deltas":
        plot_layer_deltas(model=model, tokenizer=tokenizer, prompt=args.prompt, save=args.save)
        return

    if args.mode == "token_change_heatmap":
        plot_token_change_heatmap(model=model, tokenizer=tokenizer, prompt=args.prompt, save=args.save)
        return

    if args.mode == "token_evolution":
        if args.token_index is None:
            parser.error("--token_index is required for token_evolution mode")
        plot_token_evolution(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            token_index=args.token_index,
            save=args.save,
        )
        return

    if args.mode == "top5_next":
        plot_top5_next(model=model, tokenizer=tokenizer, prompt=args.prompt, save=args.save)
        return

    if args.mode == "logit_lens":
        plot_logit_lens(model=model, tokenizer=tokenizer, prompt=args.prompt, save=args.save)
        return

    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
