from __future__ import annotations

import argparse
import csv
import math
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from data import get_batch, prepare_oasst1_for_sft
from models import MiniLLM, ModelConfig
from utils import (
    count_trainable_params,
    ddp_barrier,
    ddp_cleanup,
    ddp_reduce_sum,
    decode_sample,
    distributed_env,
    get_device,
    global_grad_diagnostics,
    is_main_process,
    save_json,
    set_seed,
)

IGNORE_INDEX = -100


# ============================================================
# Safety helpers
# ============================================================

def validate_batch(batch: Dict[str, torch.Tensor], vocab_size: int) -> None:
    input_ids = batch["input_ids"]
    labels = batch["labels"]

    if torch.isnan(input_ids.float()).any() or torch.isinf(input_ids.float()).any():
        raise RuntimeError("input_ids contain NaN or Inf")

    if torch.isnan(labels.float()).any() or torch.isinf(labels.float()).any():
        raise RuntimeError("labels contain NaN or Inf")

    if input_ids.numel() > 0:
        input_min = int(input_ids.min().item())
        input_max = int(input_ids.max().item())
        if input_min < 0 or input_max >= vocab_size:
            raise RuntimeError(
                f"input_ids out of range for vocab_size={vocab_size}: min={input_min}, max={input_max}"
            )

    valid_mask = labels != IGNORE_INDEX
    if valid_mask.any():
        valid_labels = labels[valid_mask]
        label_min = int(valid_labels.min().item())
        label_max = int(valid_labels.max().item())
        if label_min < 0 or label_max >= vocab_size:
            raise RuntimeError(
                f"labels out of range for vocab_size={vocab_size}: min={label_min}, max={label_max}"
            )


def ensure_finite_logits_and_loss(
    logits: torch.Tensor,
    loss: torch.Tensor | None,
    batch: Dict[str, torch.Tensor],
    global_step: int,
    epoch: int,
    iteration: int,
) -> None:
    if torch.isnan(logits).any() or torch.isinf(logits).any():
        raise RuntimeError(
            f"Invalid logits at epoch={epoch}, iter={iteration}, global_step={global_step}. "
            f"logits_min={logits.min().item():.4e}, logits_max={logits.max().item():.4e}"
        )

    if loss is None:
        raise RuntimeError(
            f"Loss is None at epoch={epoch}, iter={iteration}, global_step={global_step}"
        )

    if torch.isnan(loss) or torch.isinf(loss):
        valid_mask = batch["labels"] != IGNORE_INDEX
        valid_count = int(valid_mask.sum().item())
        raise RuntimeError(
            f"Invalid loss at epoch={epoch}, iter={iteration}, global_step={global_step}. "
            f"valid_target_count={valid_count}"
        )


def check_parameters_finite(model: MiniLLM, epoch: int, iteration: int, global_step: int) -> None:
    for name, param in model.named_parameters():
        if torch.isnan(param).any() or torch.isinf(param).any():
            raise RuntimeError(
                f"Invalid parameter after optimizer step: {name} at "
                f"epoch={epoch}, iter={iteration}, global_step={global_step}"
            )


def get_batch_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, int]:
    if logits.size(1) < 2 or labels.size(1) < 2:
        return {"batch_correct": 0, "batch_tokens": 0}

    logits_shifted = logits[:, :-1, :]
    labels_shifted = labels[:, 1:]

    valid_mask = labels_shifted != IGNORE_INDEX
    valid_targets = labels_shifted[valid_mask]

    if valid_targets.numel() == 0:
        return {"batch_correct": 0, "batch_tokens": 0}

    valid_logits = logits_shifted[valid_mask]
    preds = valid_logits.argmax(dim=-1)
    batch_correct = int((preds == valid_targets).sum().item())
    batch_tokens = int(valid_targets.numel())
    return {"batch_correct": batch_correct, "batch_tokens": batch_tokens}


#=============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    train_targets: torch.Tensor,
    val_targets: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    max_batches: int,
    rank: int,
    world_size: int,
    distributed: bool,
    batch_generator: torch.Generator,
) -> Dict[str, float]:
    model.eval()
    raw_model = unwrap_model(model)

    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    for batch_idx in range(max_batches):
        batch = get_batch(
            split="val",
            train_data=train_data,
            val_data=val_data,
            train_targets=train_targets,
            val_targets=val_targets,
            block_size=block_size,
            batch_size=batch_size,
            device=device,
            rank=rank,
            world_size=world_size,
            generator=batch_generator,
        )
        validate_batch(batch, raw_model.config.vocab_size)
        logits, loss = model(batch["input_ids"], batch["labels"])
        ensure_finite_logits_and_loss(logits, loss, batch, global_step=-1, epoch=-1, iteration=batch_idx)

        metrics = get_batch_metrics(logits, batch["labels"])
        if metrics["batch_tokens"] > 0:
            total_correct += metrics["batch_correct"]
            total_tokens += metrics["batch_tokens"]
            total_loss += float(loss.item()) * metrics["batch_tokens"]

    total_loss = ddp_reduce_sum(total_loss, device, distributed)
    total_tokens = int(ddp_reduce_sum(float(total_tokens), device, distributed))
    total_correct = int(ddp_reduce_sum(float(total_correct), device, distributed))

    avg_loss = total_loss / max(total_tokens, 1)
    token_acc = total_correct / max(total_tokens, 1)

    return {
        "loss": avg_loss,
        "token_acc": token_acc,
        "num_eval_tokens": total_tokens,
    }


# ============================================================
# Test run
# ============================================================

def test_run(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    train_targets: torch.Tensor,
    val_targets: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    rank: int,
    world_size: int,
    batch_generator: torch.Generator,
) -> None:
    """
    One forward and backward pass to catch shape or gradient issues.
    """
    model.train()
    raw_model = unwrap_model(model)

    batch = get_batch(
        split="train",
        train_data=train_data,
        val_data=val_data,
        train_targets=train_targets,
        val_targets=val_targets,
        block_size=block_size,
        batch_size=batch_size,
        device=device,
        rank=rank,
        world_size=world_size,
        generator=batch_generator,
    )
    validate_batch(batch, raw_model.config.vocab_size)

    logits, loss = model(batch["input_ids"], batch["labels"])
    ensure_finite_logits_and_loss(logits, loss, batch, global_step=0, epoch=0, iteration=0)

    assert logits.shape[:2] == batch["input_ids"].shape, (
        f"Logits shape {tuple(logits.shape)} is incompatible with input shape "
        f"{tuple(batch['input_ids'].shape)}"
    )

    loss.backward()

    missing = []
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is None:
            missing.append(name)

    if missing:
        raise RuntimeError(f"Missing gradients for: {missing}")

    model.zero_grad(set_to_none=True)


# ============================================================
# Checkpointing
# ============================================================

def checkpoint_payload(
    model: MiniLLM,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    train_metrics: Dict[str, float],
    val_metrics: Dict[str, float],
    run_config: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": asdict(model.config),
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "run_config": run_config,
    }


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    torch.save(payload, path)


def infer_steps_per_epoch(data_len: int, block_size: int, batch_size: int) -> int:
    # Approximate one pass over the flattened stream each epoch.
    return max(1, data_len // (block_size * batch_size))


def unwrap_model(model: nn.Module) -> MiniLLM:
    return model.module if isinstance(model, DDP) else model


# ============================================================
# Training
# ============================================================

def train(args) -> None:
    ddp_info = distributed_env()
    distributed = bool(ddp_info["is_distributed"])
    rank = int(ddp_info["rank"])
    world_size = int(ddp_info["world_size"])
    local_rank = int(ddp_info["local_rank"])
    main_process = is_main_process(rank)

    if distributed and not torch.cuda.is_available():
        raise RuntimeError("DDP requires CUDA GPUs. Launch single-process on CPU/MPS instead.")

    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = get_device()

    writer: SummaryWriter | None = None

    try:
        set_seed(args.seed + rank)

        if main_process:
            print("\n=== CHATBOT TRANSFORMER TRAINING ===")
            print("Device:", device)
            print(f"Distributed: {distributed} | world_size={world_size} | rank={rank}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = args.run_name or f"chatbot_{timestamp}"
        run_dir = Path(args.output_dir) / run_name
        ckpt_dir = run_dir / "checkpoints"
        sample_dir = run_dir / "samples"

        if main_process:
            run_dir.mkdir(parents=True, exist_ok=True)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            sample_dir.mkdir(parents=True, exist_ok=True)
        ddp_barrier(distributed)

        if main_process:
            writer = SummaryWriter(log_dir=str(run_dir / "tb"))

        if main_process:
            print("\nLoading and preparing dataset...")

        bundle = prepare_oasst1_for_sft(
            model_name=args.tokenizer_name,
            max_length=args.block_size,
            train_on_all_assistant_tokens=args.train_on_all_assistant_tokens,
        )

        tokenizer = bundle["tokenizer"]

        train_data = bundle["train_data"]
        train_targets = bundle["train_targets"]
        val_data = bundle["val_data"]
        val_targets = bundle["val_targets"]

        if main_process:
            print("Train examples:", len(bundle["train_examples"]))
            print("Validation examples:", len(bundle["val_examples"]))
            print("Tokenizer size:", len(tokenizer))
            print("Train stream tokens:", int(train_data.numel()))
            print("Validation stream tokens:", int(val_data.numel()))

        max_train_len = max(len(x["input_ids"]) for x in bundle["train_tokenized"][: min(1000, len(bundle["train_tokenized"]))])
        if main_process:
            print("Max tokenized length in inspected train examples:", max_train_len)

        config = ModelConfig(
            vocab_size=len(tokenizer),
            block_size=args.block_size,
            n_embd=args.n_embd,
            n_head=args.n_head,
            n_layer=args.n_layer,
            dropout=args.dropout,
        )

        base_model = MiniLLM(config).to(device)
        model: nn.Module
        if distributed:
            model = DDP(base_model, device_ids=[local_rank], output_device=local_rank)
        else:
            model = base_model

        train_steps_per_epoch = args.steps_per_epoch or infer_steps_per_epoch(
            data_len=int(train_data.numel()),
            block_size=args.block_size,
            batch_size=args.batch_size,
        )
        eval_batches = args.eval_max_batches or infer_steps_per_epoch(
            data_len=int(val_data.numel()),
            block_size=args.block_size,
            batch_size=args.batch_size,
        )

        if main_process:
            print("\nModel:")
            print(base_model)
            print("Trainable parameters:", f"{count_trainable_params(base_model):,}")
            print("Train steps/epoch:", train_steps_per_epoch)
            print("Eval batches:", eval_batches)

        batch_generator = torch.Generator(device="cpu")
        batch_generator.manual_seed(args.seed + rank)

        if args.test_run:
            test_run(
                model=model,
                train_data=train_data,
                val_data=val_data,
                train_targets=train_targets,
                val_targets=val_targets,
                block_size=args.block_size,
                batch_size=args.batch_size,
                device=device,
                rank=rank,
                world_size=world_size,
                batch_generator=batch_generator,
            )
            if main_process:
                print("Test run OK")
            return

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(args.beta1, args.beta2),
        )

        run_config = {
            "run_name": run_name,
            "seed": args.seed,
            "device": str(device),
            "distributed": distributed,
            "world_size": world_size,
            "tokenizer_name": args.tokenizer_name,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "grad_clip": args.grad_clip,
            "block_size": args.block_size,
            "n_embd": args.n_embd,
            "n_head": args.n_head,
            "n_layer": args.n_layer,
            "dropout": args.dropout,
            "train_on_all_assistant_tokens": args.train_on_all_assistant_tokens,
            "snapshot_every": args.snapshot_every,
            "log_every": args.log_every,
            "eval_max_batches": args.eval_max_batches,
            "steps_per_epoch": args.steps_per_epoch,
        }

        if main_process:
            save_json(run_dir / "run_config.json", run_config)
            save_json(run_dir / "model_config.json", asdict(config))
            tokenizer.save_pretrained(run_dir / "tokenizer")

        history_csv = run_dir / "history.csv"
        if main_process:
            with open(history_csv, "w", newline="", encoding="utf 8") as f:
                writer_csv = csv.writer(f)
                writer_csv.writerow([
                    "epoch",
                    "global_step",
                    "train_loss",
                    "train_token_acc",
                    "val_loss",
                    "val_token_acc",
                    "grad_norm",
                    "grad_maxabs",
                    "lr",
                    "epoch_seconds",
                ])

            with open(sample_dir / "train_example_0.txt", "w", encoding="utf 8") as f:
                f.write("RAW EXAMPLE\n\n")
                for msg in bundle["train_examples"][0]["messages"]:
                    f.write(f"[{msg['role'].upper()}]\n")
                    f.write(msg["content"])
                    f.write("\n\n")

        ddp_barrier(distributed)

        global_step = 0
        best_val_loss = float("inf")
        training_start = time.time()

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            model.train()

            running_loss_sum = 0.0
            running_tokens = 0
            running_correct = 0

            last_grad_norm = 0.0
            last_grad_maxabs = 0.0

            for it in range(1, train_steps_per_epoch + 1):
                batch = get_batch(
                    split="train",
                    train_data=train_data,
                    val_data=val_data,
                    train_targets=train_targets,
                    val_targets=val_targets,
                    block_size=args.block_size,
                    batch_size=args.batch_size,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    generator=batch_generator,
                )
                raw_model = unwrap_model(model)
                validate_batch(batch, raw_model.config.vocab_size)

                optimizer.zero_grad(set_to_none=True)
                logits, loss = model(batch["input_ids"], batch["labels"])
                ensure_finite_logits_and_loss(logits, loss, batch, global_step=global_step, epoch=epoch, iteration=it)

                loss.backward()

                raw_grad_norm, raw_grad_maxabs = global_grad_diagnostics(model)

                if args.grad_clip is not None and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                last_grad_norm, last_grad_maxabs = global_grad_diagnostics(model)
                optimizer.step()
                check_parameters_finite(raw_model, epoch=epoch, iteration=it, global_step=global_step)

                with torch.no_grad():
                    metrics = get_batch_metrics(logits, batch["labels"])
                    batch_correct = metrics["batch_correct"]
                    batch_tokens = metrics["batch_tokens"]

                if batch_tokens > 0:
                    running_loss_sum += float(loss.item()) * batch_tokens
                    running_tokens += batch_tokens
                    running_correct += batch_correct

                if writer is not None:
                    writer.add_scalar("train/loss_iter", float(loss.item()), global_step)
                    writer.add_scalar("train/grad_norm_raw", raw_grad_norm, global_step)
                    writer.add_scalar("train/grad_maxabs_raw", raw_grad_maxabs, global_step)
                    writer.add_scalar("train/grad_norm", last_grad_norm, global_step)
                    writer.add_scalar("train/grad_maxabs", last_grad_maxabs, global_step)
                    writer.add_scalar("train/lr_iter", optimizer.param_groups[0]["lr"], global_step)

                if main_process and it % args.log_every == 0:
                    avg_loss = running_loss_sum / max(running_tokens, 1)
                    avg_acc = running_correct / max(running_tokens, 1)
                    print(
                        f"Epoch {epoch:02d} Iter {it:04d} | "
                        f"loss={avg_loss:.4f} | token_acc={avg_acc:.4f} | "
                        f"grad_norm_raw={raw_grad_norm:.2e} | grad_norm={last_grad_norm:.2e}"
                    )

                if main_process and args.snapshot_every > 0 and global_step > 0 and global_step % args.snapshot_every == 0:
                    train_metrics_snapshot = {
                        "loss": running_loss_sum / max(running_tokens, 1),
                        "token_acc": running_correct / max(running_tokens, 1),
                    }
                    val_metrics_snapshot = {"loss": float("nan"), "token_acc": float("nan")}
                    payload = checkpoint_payload(
                        model=raw_model,
                        optimizer=optimizer,
                        epoch=epoch,
                        global_step=global_step,
                        best_val_loss=best_val_loss,
                        train_metrics=train_metrics_snapshot,
                        val_metrics=val_metrics_snapshot,
                        run_config=run_config,
                    )
                    save_checkpoint(ckpt_dir / f"snapshot_step_{global_step}.pt", payload)

                global_step += 1

            running_loss_sum = ddp_reduce_sum(running_loss_sum, device, distributed)
            running_tokens = int(ddp_reduce_sum(float(running_tokens), device, distributed))
            running_correct = int(ddp_reduce_sum(float(running_correct), device, distributed))

            train_loss = running_loss_sum / max(running_tokens, 1)
            train_acc = running_correct / max(running_tokens, 1)

            val_metrics = evaluate(
                model=model,
                train_data=train_data,
                val_data=val_data,
                train_targets=train_targets,
                val_targets=val_targets,
                block_size=args.block_size,
                batch_size=args.batch_size,
                device=device,
                max_batches=eval_batches,
                rank=rank,
                world_size=world_size,
                distributed=distributed,
                batch_generator=batch_generator,
            )

            epoch_seconds = time.time() - epoch_start

            if writer is not None:
                writer.add_scalar("train/loss_epoch", train_loss, epoch)
                writer.add_scalar("train/token_acc_epoch", train_acc, epoch)
                writer.add_scalar("val/loss", val_metrics["loss"], epoch)
                writer.add_scalar("val/token_acc", val_metrics["token_acc"], epoch)
                writer.add_scalar("train/lr_epoch", optimizer.param_groups[0]["lr"], epoch)

            if main_process:
                print(
                    f"Epoch {epoch:02d}/{args.epochs} | "
                    f"train_loss={train_loss:.4f} | train_token_acc={train_acc:.4f} | "
                    f"val_loss={val_metrics['loss']:.4f} | val_token_acc={val_metrics['token_acc']:.4f} | "
                    f"time={epoch_seconds:.1f}s"
                )

                with open(history_csv, "a", newline="", encoding="utf 8") as f:
                    writer_csv = csv.writer(f)
                    writer_csv.writerow([
                        epoch,
                        global_step,
                        train_loss,
                        train_acc,
                        val_metrics["loss"],
                        val_metrics["token_acc"],
                        last_grad_norm,
                        last_grad_maxabs,
                        optimizer.param_groups[0]["lr"],
                        epoch_seconds,
                    ])

                train_metrics_epoch = {
                    "loss": train_loss,
                    "token_acc": train_acc,
                }

                latest_payload = checkpoint_payload(
                    model=unwrap_model(model),
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    train_metrics=train_metrics_epoch,
                    val_metrics=val_metrics,
                    run_config=run_config,
                )

                save_checkpoint(ckpt_dir / "latest.pt", latest_payload)
                save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", latest_payload)

                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    best_payload = checkpoint_payload(
                        model=unwrap_model(model),
                        optimizer=optimizer,
                        epoch=epoch,
                        global_step=global_step,
                        best_val_loss=best_val_loss,
                        train_metrics=train_metrics_epoch,
                        val_metrics=val_metrics,
                        run_config=run_config,
                    )
                    save_checkpoint(ckpt_dir / "best.pt", best_payload)

                with open(sample_dir / f"epoch_{epoch:03d}_sample.txt", "w", encoding="utf 8") as f:
                    sample_batch = get_batch(
                        split="train",
                        train_data=train_data,
                        val_data=val_data,
                        train_targets=train_targets,
                        val_targets=val_targets,
                        block_size=args.block_size,
                        batch_size=1,
                        device=device,
                        rank=rank,
                        world_size=world_size,
                        generator=batch_generator,
                    )
                    f.write("INPUT IDS DECODED\n\n")
                    f.write(decode_sample(tokenizer, sample_batch["input_ids"][0]))
                    f.write("\n\nLABEL IDS\n\n")
                    f.write(str(sample_batch["labels"][0].tolist()))

            ddp_barrier(distributed)

        if main_process:
            total_seconds = time.time() - training_start
            print(f"\nTraining complete in {total_seconds:.1f}s")
            print(f"Run folder: {run_dir}")
            print(f"Best checkpoint: {ckpt_dir / 'best.pt'}")
    finally:
        if writer is not None:
            writer.close()
        ddp_cleanup(distributed)


# ============================================================
# CLI
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a small chatbot transformer")

    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./runs/chatbot")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_run", action="store_true")

    parser.add_argument("--tokenizer_name", type=str, default="gpt2")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--train_on_all_assistant_tokens", action="store_true")

    parser.add_argument("--n_embd", type=int, default=384)
    parser.add_argument("--n_head", type=int, default=6)
    parser.add_argument("--n_layer", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--snapshot_every", type=int, default=10000)
    parser.add_argument("--eval_max_batches", type=int, default=None)
    parser.add_argument("--steps_per_epoch", type=int, default=None)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

