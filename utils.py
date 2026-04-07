from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from datasets import Dataset


#------------------------------
#data.py utils
#-------------------------

def dataset_to_row_dict(dataset: Dataset) -> Dict[str, Dict[str, Any]]:
    """
    Convert a Hugging Face dataset split into a dictionary indexed by message_id.
    """
    row_dict = {}
    for row in dataset:
        row_dict[row["message_id"]] = row
    return row_dict


def build_children_index(dataset: Dataset) -> Dict[Optional[str], List[str]]:
    """
    Build parent_id -> [child_message_id, ...] mapping.
    """
    children: Dict[Optional[str], List[str]] = {}

    for row in dataset:
        parent_id = row.get("parent_id")
        msg_id = row["message_id"]
        children.setdefault(parent_id, []).append(msg_id)
    return children


def trace_path_to_root(
    message_id: str,
    row_dict: Dict[str, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Return the path from root to the given node.
    """
    path = []
    current_id = message_id

    while current_id is not None:
        row = row_dict[current_id]
        path.append(row)
        current_id = row.get("parent_id")

    path.reverse()
    return path

#-----------------------
#train.py utils
#-------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_trainable_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



def global_grad_diagnostics(model: torch.nn.Module) -> tuple[float, float]:
    """
    Returns:
        grad_norm: global L2 norm of gradients
        grad_maxabs: largest absolute gradient entry
    """
    total_norm_sq = 0.0
    maxabs_overall = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad
        l2 = g.norm(2).item()
        total_norm_sq += l2 ** 2
        maxabs = g.abs().max().item()
        if maxabs > maxabs_overall:
            maxabs_overall = maxabs
    return math.sqrt(total_norm_sq), maxabs_overall


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def decode_sample(tokenizer, token_ids: torch.Tensor) -> str:
    ids = token_ids.detach().cpu().tolist()
    return tokenizer.decode(ids, skip_special_tokens=False)



def save_json(path: Path, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf 8") as f:
        json.dump(obj, f, indent=2)


def distributed_env() -> Dict[str, int | bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    return {
        "is_distributed": is_distributed,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
    }


def is_main_process(rank: int) -> bool:
    return rank == 0


def ddp_reduce_sum(value: float, device: torch.device, enabled: bool) -> float:
    tensor = torch.tensor(value, dtype=torch.float32, device=device)
    if enabled:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def ddp_barrier(enabled: bool) -> None:
    if enabled:
        dist.barrier()


def ddp_cleanup(enabled: bool) -> None:
    if enabled and dist.is_initialized():
        dist.destroy_process_group()


IGNORE_INDEX = -100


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


def check_parameters_finite(model: nn.Module, epoch: int, iteration: int, global_step: int) -> None:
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


def checkpoint_payload(
    model: nn.Module,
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
    return max(1, data_len // (block_size * batch_size))


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


