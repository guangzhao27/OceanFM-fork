"""Learning-rate schedules for OceanFM training.

The canonical schedule is linear warmup followed by cosine decay to
``lr * min_lr_ratio``, stepped once per *optimizer* step (not per micro-batch).
When DeepSpeed is enabled the returned scheduler is handed to
``deepspeed.initialize(lr_scheduler=...)`` so DeepSpeed steps it on gradient-
accumulation boundaries and serializes its state into checkpoints.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
from omegaconf import DictConfig, OmegaConf

__all__ = [
    "resolve_total_steps",
    "build_lr_scheduler",
    "current_lr",
]


def _as_dict(cfg: Any) -> Dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, (DictConfig,)):
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    if isinstance(cfg, dict):
        return dict(cfg)
    raise TypeError(f"Unsupported lr_scheduler config type: {type(cfg)!r}")


def resolve_total_steps(
    cfg: Any,
    epochs: int,
    max_steps: Optional[int],
    steps_per_epoch: Optional[int],
) -> int:
    """Number of optimizer steps the cosine cycle spans.

    Precedence: explicit ``total_steps`` in the config, then ``training.max_steps``,
    then ``epochs * steps_per_epoch``.
    """
    sched_cfg = _as_dict(cfg)

    explicit = sched_cfg.get("total_steps", None)
    if explicit is not None:
        total = int(explicit)
        if total <= 0:
            raise ValueError(
                f"Invalid training.lr_scheduler.total_steps={explicit}; must be positive."
            )
        return total

    if max_steps is not None:
        return int(max_steps)

    if steps_per_epoch is None or steps_per_epoch <= 0:
        raise ValueError(
            "Cannot infer the cosine schedule length: the train loader has no usable "
            "length. Set training.max_steps or training.lr_scheduler.total_steps."
        )

    return max(1, int(epochs) * int(steps_per_epoch))


def _resolve_warmup_steps(sched_cfg: Dict[str, Any], total_steps: int) -> int:
    warmup_steps = sched_cfg.get("warmup_steps", None)
    if warmup_steps is None:
        warmup_frac = float(sched_cfg.get("warmup_frac", 0.0) or 0.0)
        if not 0.0 <= warmup_frac < 1.0:
            raise ValueError(
                f"training.lr_scheduler.warmup_frac={warmup_frac} must be in [0, 1)."
            )
        warmup_steps = int(round(warmup_frac * total_steps))

    warmup_steps = int(warmup_steps)
    if warmup_steps < 0:
        raise ValueError(
            f"training.lr_scheduler.warmup_steps={warmup_steps} must be >= 0."
        )
    # Keep at least one decaying step so the cosine tail is not degenerate.
    return min(warmup_steps, max(0, total_steps - 1))


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Any,
    total_steps: int,
    last_epoch: int = -1,
) -> Optional[torch.optim.lr_scheduler.LambdaLR]:
    """Build the LR scheduler described by ``cfg``.

    Returns ``None`` when scheduling is disabled or the type is ``"none"``/``"constant"``,
    in which case the optimizer keeps a flat learning rate.
    """
    sched_cfg = _as_dict(cfg)

    if not sched_cfg.get("enabled", False):
        return None

    sched_type = str(sched_cfg.get("type", "cosine")).lower()
    if sched_type in ("none", "constant"):
        return None
    if sched_type != "cosine":
        raise ValueError(
            f"Unsupported training.lr_scheduler.type={sched_type!r}; expected "
            "'cosine', 'constant', or 'none'."
        )

    total_steps = max(1, int(total_steps))
    warmup_steps = _resolve_warmup_steps(sched_cfg, total_steps)

    min_lr_ratio = float(sched_cfg.get("min_lr_ratio", 0.0))
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(
            f"training.lr_scheduler.min_lr_ratio={min_lr_ratio} must be in [0, 1]."
        )

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            # Start at one warmup increment rather than exactly 0.
            return float(step + 1) / float(warmup_steps)

        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lr_lambda, last_epoch=last_epoch
    )
    scheduler.oceanfm_meta = {  # type: ignore[attr-defined]
        "type": "cosine",
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "min_lr_ratio": min_lr_ratio,
    }
    return scheduler


def current_lr(optimizer_or_engine) -> Optional[float]:
    """Best-effort read of the current learning rate for logging.

    Accepts a plain optimizer or a DeepSpeed engine (whose ZeRO optimizer wrapper
    does not always expose ``param_groups``).
    """
    get_lr = getattr(optimizer_or_engine, "get_lr", None)
    if callable(get_lr):
        try:
            lrs = get_lr()
            if lrs:
                return float(lrs[0])
        except Exception:
            pass

    for candidate in (
        optimizer_or_engine,
        getattr(optimizer_or_engine, "optimizer", None),
    ):
        try:
            return float(candidate.param_groups[0]["lr"])
        except Exception:
            continue

    return None
