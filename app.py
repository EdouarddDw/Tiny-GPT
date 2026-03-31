from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import torch
from flask import Flask, jsonify, render_template, request, session
from transformers import AutoTokenizer

from data import format_chat
from models import MiniLLM, ModelConfig
from utils import get_device

# ============================================================
# Configuration
# ============================================================

CHECKPOINT_PATH = Path("runs/chatbot/first_real_ddp_run/checkpoints/best.pt")
TOKENIZER_DIR = Path("runs/chatbot/first_real_ddp_run/tokenizer")
TOKENIZER_JSON_PATH = Path("runs/chatbot/first_real_ddp_run/tokenizer/tokenizer.json")
MAX_INPUT_CHARS = 2000  # hard character-level cap on user input

# ============================================================
# App setup
# ============================================================

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", os.urandom(32))


DEBUG_INFERENCE = os.environ.get("DEBUG_INFERENCE", "0") == "1"


def ensure_exists(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at '{path}'.")
    return path


def debug_log(msg: str) -> None:
    if DEBUG_INFERENCE:
        print(f"[DEBUG_INFERENCE] {msg}")

# ============================================================
# Model loading (runs once at startup)
# ============================================================

device = get_device()
print(f"Loading model on {device} ...")

resolved_checkpoint_path = ensure_exists(CHECKPOINT_PATH, "Checkpoint")
checkpoint = torch.load(resolved_checkpoint_path, map_location=device, weights_only=False)
model_cfg = ModelConfig(**checkpoint["model_config"])
model = MiniLLM(model_cfg).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

ensure_exists(TOKENIZER_DIR, "Tokenizer directory")
ensure_exists(TOKENIZER_JSON_PATH, "Tokenizer JSON")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

# Cache stop-token IDs for early stopping
EOS_TOKEN_ID = tokenizer.eos_token_id
USER_TOKEN_ID = tokenizer.convert_tokens_to_ids("<|user|>")

if USER_TOKEN_ID is None:
    raise RuntimeError("Tokenizer does not contain the <|user|> special token.")

ASSISTANT_TOKEN_ID = tokenizer.convert_tokens_to_ids("<|assistant|>")
if ASSISTANT_TOKEN_ID is None:
    raise RuntimeError("Tokenizer does not contain the <|assistant|> special token.")

if len(tokenizer) != model_cfg.vocab_size:
    raise RuntimeError(
        "Tokenizer/checkpoint mismatch: "
        f"len(tokenizer)={len(tokenizer)} but model vocab_size={model_cfg.vocab_size}."
    )

BLOCK_SIZE = model_cfg.block_size

print(f"Model loaded  —  block_size={BLOCK_SIZE}, vocab_size={model_cfg.vocab_size}")
debug_log(
    "special_token_ids "
    f"eos={EOS_TOKEN_ID}, pad={tokenizer.pad_token_id}, "
    f"user={USER_TOKEN_ID}, assistant={ASSISTANT_TOKEN_ID}"
)


# ============================================================
# Inference helpers
# ============================================================

def tokenize_text(text: str) -> List[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def build_prompt_ids(messages: List[Dict[str, str]], trailing_newline: bool = True) -> List[int]:
    """
    Build token IDs for the full conversation so far, ending with
    the assistant prefix so the model can continue generating.

    Training tokenization uses role prefixes with a trailing newline:
    "<|role|>\\n". Therefore, inference must end with
    "<|assistant|>\\n" before generation starts.
    """
    suffix = "<|assistant|>\n" if trailing_newline else "<|assistant|>"
    prompt = format_chat(messages) + suffix
    prompt_ids = tokenize_text(prompt)

    debug_log(f"raw_prompt={prompt!r}")
    debug_log(f"prompt_token_ids={prompt_ids}")
    debug_log(
        "decoded_prompt_from_ids="
        f"{tokenizer.decode(prompt_ids, skip_special_tokens=False)!r}"
    )

    return prompt_ids


@torch.no_grad()
def _generate_ids_from_prompt(
    prompt_ids: List[int],
    max_new_tokens: int,
    temperature: float,
    deterministic: bool,
) -> List[int]:
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    model.eval()
    generated = model.generate(
        idx=idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=not deterministic,
    )

    generated_ids = generated[0, len(prompt_ids):].tolist()

    for i, token_id in enumerate(generated_ids):
        if token_id == EOS_TOKEN_ID or token_id == USER_TOKEN_ID:
            return generated_ids[:i]

    return generated_ids


def truncate_prompt(token_ids: List[int], max_new_tokens: int) -> List[int]:
    """
    If the prompt is too long to leave room for generation,
    keep only the most recent tokens (sliding window).
    """
    budget = BLOCK_SIZE - max_new_tokens
    if budget < 1:
        budget = 1
    if len(token_ids) > budget:
        token_ids = token_ids[-budget:]
    return token_ids


@torch.no_grad()
def generate_response(
    messages: List[Dict[str, str]],
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    deterministic: bool = False,
) -> str:
    """
    Generate an assistant reply given conversation history.
    Uses early stopping on EOS / <|user|> tokens, top-k sampling,
    and a repetition penalty.
    """
    prompt_ids = build_prompt_ids(messages, trailing_newline=True)
    prompt_ids = truncate_prompt(prompt_ids, max_new_tokens)
    generated_ids = _generate_ids_from_prompt(
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        deterministic=deterministic,
    )

    decoded = tokenizer.decode(generated_ids, skip_special_tokens=False)
    debug_log(f"decoded_generated_raw={decoded!r}")

    if decoded.strip() == "":
        debug_log("whitespace-only output detected; retrying without trailing assistant newline")
        fallback_prompt_ids = build_prompt_ids(messages, trailing_newline=False)
        fallback_prompt_ids = truncate_prompt(fallback_prompt_ids, max_new_tokens)
        fallback_generated_ids = _generate_ids_from_prompt(
            prompt_ids=fallback_prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            deterministic=deterministic,
        )
        fallback_decoded = tokenizer.decode(fallback_generated_ids, skip_special_tokens=False)
        debug_log(f"decoded_generated_fallback_raw={fallback_decoded!r}")

        if fallback_decoded.strip() != "":
            return fallback_decoded.strip()

    return decoded.strip()


def count_message_tokens(message: str) -> int:
    """Token count for a single user message including role prefix."""
    text = f"<|user|>\n{message.strip()}\n<|assistant|>\n"
    return len(tokenize_text(text))


def count_conversation_tokens(messages: List[Dict[str, str]]) -> int:
    """Token count for the full conversation including the next assistant prefix."""
    if not messages:
        return len(tokenize_text("<|assistant|>\n"))
    return len(build_prompt_ids(messages))


# ============================================================
# Routes
# ============================================================

@app.route("/")
def index():
    return render_template("index.html", block_size=BLOCK_SIZE)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400

    user_message = (data.get("message") or "").strip()
    temperature = data.get("temperature", 0.7)
    max_tokens = data.get("max_tokens", 128)
    deterministic = bool(data.get("deterministic", False))

    # --- validation ---
    if not user_message:
        return jsonify({"error": "Message cannot be empty."}), 400

    if len(user_message) > MAX_INPUT_CHARS:
        return jsonify({
            "error": f"Message too long ({len(user_message)} chars). "
                     f"Maximum is {MAX_INPUT_CHARS} characters."
        }), 400

    try:
        temperature = float(temperature)
        max_tokens = int(max_tokens)
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid temperature or max_tokens value."}), 400

    temperature = max(0.1, min(temperature, 2.0))
    max_tokens = max(1, min(max_tokens, 200))

    # Check that the user message alone doesn't exceed the context window
    msg_token_count = count_message_tokens(user_message)
    if msg_token_count >= BLOCK_SIZE:
        return jsonify({
            "error": f"Your message is {msg_token_count} tokens, which exceeds "
                     f"the model's context window of {BLOCK_SIZE} tokens. "
                     f"Please shorten your message."
        }), 400

    # --- build conversation ---
    history = session.get("history", [])
    history.append({"role": "user", "content": user_message})

    response_text = generate_response(
        messages=history,
        max_new_tokens=max_tokens,
        temperature=temperature,
        deterministic=deterministic,
    )

    history.append({"role": "assistant", "content": response_text})
    session["history"] = history

    conv_tokens = count_conversation_tokens(history)

    return jsonify({
        "response": response_text,
        "conversation_tokens": conv_tokens,
        "block_size": BLOCK_SIZE,
    })


@app.route("/clear", methods=["POST"])
def clear():
    session.pop("history", None)
    return jsonify({"status": "ok"})


@app.route("/validate", methods=["POST"])
def validate():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid JSON"}), 400

    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"valid": True, "token_count": 0, "block_size": BLOCK_SIZE})

    if len(message) > MAX_INPUT_CHARS:
        return jsonify({
            "valid": False,
            "token_count": None,
            "error": f"Message exceeds {MAX_INPUT_CHARS} character limit.",
            "block_size": BLOCK_SIZE,
        })

    token_count = count_message_tokens(message)
    valid = token_count < BLOCK_SIZE

    history = session.get("history", [])
    history_plus = history + [{"role": "user", "content": message}]
    total_tokens = count_conversation_tokens(history_plus)

    return jsonify({
        "valid": valid,
        "token_count": token_count,
        "total_tokens": total_tokens,
        "block_size": BLOCK_SIZE,
        "error": None if valid else (
            f"Message alone is {token_count} tokens, exceeding the "
            f"{BLOCK_SIZE}-token context window."
        ),
    })


@app.route("/history", methods=["GET"])
def history():
    """Return current conversation history (useful after page reload)."""
    hist = session.get("history", [])
    conv_tokens = count_conversation_tokens(hist) if hist else 0
    return jsonify({
        "history": hist,
        "conversation_tokens": conv_tokens,
        "block_size": BLOCK_SIZE,
    })


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
