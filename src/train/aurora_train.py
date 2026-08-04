import torch
from torch.utils.data import Dataset, DataLoader
from .loss import next_step_loss, next_step_metrics
from .lr_scheduler import build_lr_scheduler, current_lr, resolve_total_steps
import time
import os
from datetime import datetime
import wandb
import contextlib
from typing import Optional, List, Dict
import deepspeed
from omegaconf import OmegaConf
import torch.distributed as dist
from pathlib import Path
from deepspeed.profiling.flops_profiler import FlopsProfiler
import numpy as np
import re


def _sync_stop_flag(stop_local: bool, device: torch.device | str | int) -> bool:
    """Synchronize a boolean stop flag so all distributed ranks stop together."""
    if not dist.is_initialized():
        return stop_local

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    flag = torch.tensor(1 if stop_local else 0, dtype=torch.int32, device=dev)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())

# def train(
#     loader: DataLoader,
#     model, 
#     steps: int = 10_000,
#     lr: float = 3e-4,
#     clip_grad: float = 1.0,
#     device: str = "cuda",
#     wandb_run = None,
#     use_bf16: bool = True,  # new flag to enable bfloat16 autocast
# ):
#     model.train()
#     model.to(device)

#     opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)

#     # determine whether to use autocast with bfloat16
#     use_autocast = use_bf16 and device is not None and device.startswith("cuda") and torch.cuda.is_available()

#     for step in range(steps):
#         total_loss = 0
#         start_time = time.time()
#         for batch_in, batch_tgt in loader:
#             batch_in = batch_in.to(device)   
#             batch_tgt = batch_tgt.to(device)

#             # use autocast context only when supported (GPU + CUDA)
#             # autocast_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext()
#             with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext():
#                 pred = model.forward(batch_in)   # returns next-step Batch
#                 loss = next_step_loss(pred, batch_tgt)

#             opt.zero_grad(set_to_none=True)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
#             opt.step()
#             # print(loss.item())
#             total_loss += loss.item()

#         # Log average loss for the step
#         if wandb_run is not None:
#             try:
#                 wandb_run.log({"train/loss": total_loss / len(loader)}, step=step)
#                 wandb_run.log({"train/step_time": time.time() - start_time}, step=step)
#             except Exception:
#                 pass

#         if step % 5 == 0:
#             print(f"step {step} | loss {total_loss / len(loader):.4f}")

#     return model

def _is_rank_zero():
    """Check if current process is rank 0."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def _resolve_resume_target(resume_checkpoint_path: str) -> tuple[str, Optional[str]]:
    """Resolve DeepSpeed checkpoint load_dir/tag from a user-provided resume path.

    Supports either:
    - a checkpoint run directory (contains `latest`, `best_model`, `global_step*`), or
    - a specific checkpoint tag directory (e.g. `.../global_step2000`).
    """
    checkpoint_path = Path(resume_checkpoint_path)

    # If a specific tag directory is provided, it contains rank shard files.
    if checkpoint_path.is_dir():
        has_rank_shards = any(checkpoint_path.glob("mp_rank_*_model_states.pt"))
        has_zero_shards = any(checkpoint_path.glob("zero_*_optim_states.pt"))
        if has_rank_shards or has_zero_shards:
            return str(checkpoint_path.parent), checkpoint_path.name

        # Treat as checkpoint run directory.
        latest_file = checkpoint_path / "latest"
        if latest_file.is_file():
            latest_tag = latest_file.read_text(encoding="utf-8").strip()
            if latest_tag:
                return str(checkpoint_path), latest_tag

        if (checkpoint_path / "best_model").is_dir():
            return str(checkpoint_path), "best_model"

        global_step_tags = [
            p.name
            for p in checkpoint_path.iterdir()
            if p.is_dir() and re.match(r"^global_step\d+$", p.name)
        ]
        if global_step_tags:
            # Pick the numerically largest global-step checkpoint.
            global_step_tags.sort(key=lambda t: int(t.replace("global_step", "")))
            return str(checkpoint_path), global_step_tags[-1]

        final_step_tags = [
            p.name
            for p in checkpoint_path.iterdir()
            if p.is_dir() and re.match(r"^final_max_steps_\d+$", p.name)
        ]
        if final_step_tags:
            final_step_tags.sort(key=lambda t: int(t.replace("final_max_steps_", "")))
            return str(checkpoint_path), final_step_tags[-1]

        return str(checkpoint_path), None

    # Fallback: assume the path points to a specific tag entry.
    return str(checkpoint_path.parent), checkpoint_path.name


def validate(
    loader: DataLoader,
    model,
    device: str = "cuda",
    wandb_run = None,
    use_bf16: bool = True,
    step: Optional[int] = None,
    ds_engine = None,
    final_test: bool = False,
    save_predictions: bool = False,
    hold_out: bool = False,
    exclude_vars: Optional[list] = None,
) -> Dict[str, float]:
    """
    Validation function with proper distributed training support.
    Computes loss without gradients and averages metrics across all GPUs.
    
    Args:
        loader: Validation DataLoader
        model: Model to validate (or DeepSpeed engine if ds_engine is provided)
        device: Device to run on
        wandb_run: Optional wandb run for logging (only used on rank 0)
        use_bf16: Whether to use bfloat16 autocast
        step: Current training step for logging
        ds_engine: DeepSpeed engine (if None, use standard PyTorch)
        final_test: Whether this is final test (affects logging)
        save_predictions: Whether to save predictions
        hold_out: Whether this is held-out test set
    
    Returns:
        Dictionary with validation metrics (averaged across all GPUs)
    """
    
    if ds_engine is not None:
        # For DeepSpeed, don't call eval() - just ensure no gradients
        use_autocast = False  # DeepSpeed handles precision
        current_device = ds_engine.local_rank
    else:
        model.eval()
        model.to(device)
        use_autocast = False
        current_device = device
    
    total_loss = 0.0
    num_batches = 0
    start_time = time.time()
    
    results = {}  # Initialize results dictionary
    predictions = [] if save_predictions else None
    targets = [] if save_predictions else None
    
    with torch.no_grad():
        for i, (batch_in, batch_tgt) in enumerate(loader):
            if ds_engine is not None:
                batch_in = batch_in.to(current_device)
                batch_tgt = batch_tgt.to(current_device)
                pred = ds_engine(batch_in)
                loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars)
                metrics = next_step_metrics(pred, batch_tgt, exclude_vars=exclude_vars)
                
            else:
                batch_in = batch_in.to(device)
                batch_tgt = batch_tgt.to(device)
                
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext():
                    pred = model.forward(batch_in)
                    loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars)
                    metrics = next_step_metrics(pred, batch_tgt, exclude_vars=exclude_vars)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Accumulate metrics
            for k, v in metrics.items():
                if k not in results:
                    results[k] = 0.0
                results[k] += v
            
            if save_predictions:
                if i == 0 and _is_rank_zero():
                    import pickle
                    with open(f'/sdcc/u/gzhao/scratch/OFM/OceanFM/prediction_debug{i}_test{final_test}_hold_out{hold_out}.pkl', 'wb') as f:
                        pickle.dump({'pred': pred.to('cpu'), 'target': batch_tgt.to('cpu')}, f)
    
    # Synchronize metrics across all GPUs
    if dist.is_initialized():
        # Convert scalars to tensors for all_reduce
        loss_tensor = torch.tensor(total_loss, dtype=torch.float32, device=current_device)
        num_batches_tensor = torch.tensor(num_batches, dtype=torch.float32, device=current_device)
        
        # Average across all GPUs
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
        
        world_size = dist.get_world_size()
        total_loss = loss_tensor.item() / world_size
        total_batches = num_batches_tensor.item() / world_size
        
        # Average metrics tensors
        for k in results:
            metric_tensor = torch.tensor(results[k], dtype=torch.float32, device=current_device)
            dist.all_reduce(metric_tensor, op=dist.ReduceOp.SUM)
            results[k] = metric_tensor.item() / world_size
        
        num_batches = int(total_batches)
    
    # Average the metrics
    if num_batches > 0:
        results = {k: v / num_batches for k, v in results.items()}
        avg_loss = total_loss / num_batches
    else:
        avg_loss = 0.0
    
    val_time = time.time() - start_time
    results["loss"] = avg_loss
    results["time"] = val_time
    
    # Log metrics only on rank 0
    if _is_rank_zero() and wandb_run is not None:
        try:
            if final_test:
                if hold_out:
                    log_dict = {f"heldout_test/{k}": v for k, v in results.items()}
                else:
                    log_dict = {f"test/{k}": v for k, v in results.items()}
            else:
                log_dict = {f"val/{k}": v for k, v in results.items()}
            if step is not None:
                wandb_run.log(log_dict, step=step)
            else:
                wandb_run.log(log_dict)
        except Exception:
            pass
    
    # Print only on rank 0
    if _is_rank_zero():
        if final_test:
            if hold_out:
                print(f"Held-out Test | loss {avg_loss:.4f} | time {val_time:.2f}s")
            else:
                print(f"Final Test | loss {avg_loss:.4f} | time {val_time:.2f}s")
        else:
            print(f"Validation | loss {avg_loss:.4f} | time {val_time:.2f}s")
    
    if save_predictions:
        results["predictions"] = predictions
        results["targets"] = targets
    return results

def test(
    loader: DataLoader,
    model,
    device: str = "cuda",
    wandb_run = None,
    use_bf16: bool = True,
    ds_engine = None,
    save_predictions: bool = False,
    hold_out: bool = False,
) -> Dict[str, float]:
    """
    Test function with distributed training support.
    Computes final metrics and averages across all GPUs.
    
    Args:
        loader: Test DataLoader
        model: Model to test
        device: Device to run on
        wandb_run: Optional wandb run for logging (only used on rank 0)
        use_bf16: Whether to use bfloat16 autocast
        ds_engine: DeepSpeed engine (if None, use standard PyTorch)
        save_predictions: Whether to save predictions for analysis
        hold_out: Whether this is held-out test set
    
    Returns:
        Dictionary with test metrics (averaged across all GPUs)
    """
    if ds_engine is not None:
        # Don't call eval() on DeepSpeed engine
        use_autocast = False
        current_device = ds_engine.local_rank
    else:
        model.eval()
        model.to(device)
        use_autocast = use_bf16 and device is not None and device.startswith("cuda") and torch.cuda.is_available()
        current_device = device
    
    total_loss = 0.0
    num_batches = 0
    start_time = time.time()
    
    results = {}  # Initialize results dictionary
    
    predictions = [] if save_predictions else None
    targets = [] if save_predictions else None
    
    with torch.no_grad():
        for batch_in, batch_tgt in loader:
            if ds_engine is not None:
                batch_in = batch_in.to(current_device)
                batch_tgt = batch_tgt.to(current_device)
                
                #added for debugging
                print("STATIC VARS")
                for k, v in batch_in.static_vars.items():
                    print(k, v.shape)
                
                print("\nATMOS VARS")
                for k, v in batch_in.atmos_vars.items():
                    print(k, v.shape)
                #end debug line


                pred = ds_engine(batch_in)
                loss = next_step_loss(pred, batch_tgt)
                metrics = next_step_metrics(pred, batch_tgt)
            else:
                batch_in = batch_in.to(device)
                batch_tgt = batch_tgt.to(device)
                
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext():
                    pred = model.forward(batch_in)
                    loss = next_step_loss(pred, batch_tgt)
                    metrics = next_step_metrics(pred, batch_tgt)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Accumulate metrics
            for k, v in metrics.items():
                if k not in results:
                    results[k] = 0.0
                results[k] += v
            
            if save_predictions:
                predictions.append(pred.cpu())
                targets.append(batch_tgt.cpu())
    
    # Synchronize metrics across all GPUs
    if dist.is_initialized():
        # Convert scalars to tensors for all_reduce
        loss_tensor = torch.tensor(total_loss, dtype=torch.float32, device=current_device)
        num_batches_tensor = torch.tensor(num_batches, dtype=torch.float32, device=current_device)
        
        # Average across all GPUs
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
        
        world_size = dist.get_world_size()
        total_loss = loss_tensor.item() / world_size
        total_batches = num_batches_tensor.item() / world_size
        
        # Average metrics tensors
        for k in results:
            metric_tensor = torch.tensor(results[k], dtype=torch.float32, device=current_device)
            dist.all_reduce(metric_tensor, op=dist.ReduceOp.SUM)
            results[k] = metric_tensor.item() / world_size
        
        num_batches = int(total_batches)
    
    # Average the metrics
    if num_batches > 0:
        results = {k: v / num_batches for k, v in results.items()}
        avg_loss = total_loss / num_batches
    else:
        avg_loss = 0.0
    
    test_time = time.time() - start_time
    results["loss"] = avg_loss
    results["time"] = test_time
    
    # Attach CUDA memory stats if available (only on rank 0)
    if _is_rank_zero():
        try:
            if torch.cuda.is_available() and (device is not None and str(device).startswith("cuda")):
                results["mem_alloc_gb"] = float(torch.cuda.memory_allocated() / 1e9)
                results["mem_reserved_gb"] = float(torch.cuda.memory_reserved() / 1e9)
                results["mem_max_alloc_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
        except Exception:
            pass
    
    # Log metrics only on rank 0
    if _is_rank_zero() and wandb_run is not None:
        try:
            if hold_out:
                wandb_run.log({f"heldout_test/{k}": v for k, v in results.items()})
            else:
                wandb_run.log({f"test/{k}": v for k, v in results.items()})
        except Exception:
            pass
    
    # Print only on rank 0
    if _is_rank_zero():
        if hold_out:
            print(f"Held-out Test | loss {avg_loss:.4f} | time {test_time:.2f}s")
        else:
            print(f"Test | loss {avg_loss:.4f} | time {test_time:.2f}s")
    
    if save_predictions:
        results["predictions"] = predictions
        results["targets"] = targets
    
    return results


def train(
    loader: DataLoader,
    model,
    optimizer,
    clip_grad: float = 1.0,
    device: str = "cuda",
    wandb_run = None,
    use_bf16: bool = True,
    step: Optional[int] = None,
    ds_engine = None,
) -> Dict[str, float]:
    """
    Single training step (one epoch through the data).
    
    Args:
        loader: Training DataLoader
        model: Model to train
        optimizer: Optimizer instance
        clip_grad: Gradient clipping value
        device: Device to run on
        wandb_run: Optional wandb run for logging
        use_bf16: Whether to use bfloat16 autocast
        step: Current step for logging
    
    Returns:
        Dictionary with training metrics
    """
    if ds_engine is not None:
        ds_engine.train()
    else:
        model.train()
        model.to(device)
    # model.train()
    # model.to(device)
    # ds_engine.train()
    # use_autocast = use_bf16 and device is not None and device.startswith("cuda") and torch.cuda.is_available()
    # print("use_bf16:", use_bf16)
    total_loss = 0
    start_time = time.time()

    for i, (batch_in, batch_tgt) in enumerate(loader):
        
        
        # with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext():
        #     # pred = model.forward(batch_in)
        #     # loss = next_step_loss(pred, batch_tgt)
        
        train_result = train_step(
            model=model,
            opt=optimizer,
            batch_in=batch_in,
            batch_tgt=batch_tgt,
            clip_grad=clip_grad,
            device=device,
            use_bf16=use_bf16,
            ds_engine=ds_engine,
        )
        if train_result is None:
            raise RuntimeError(
                "train_step returned None; every execution branch must return "
                "(loss, did_optimizer_step)."
            )
        loss, _ = train_result
        
        total_loss += loss.item()
                
    
    
    
    avg_loss = total_loss / len(loader)
    train_time = time.time() - start_time
    print(f"Training | loss {avg_loss:.4f} | time {train_time:.2f}s")
    
    # Log training metrics
    if wandb_run is not None:
        try:
            log_dict = {
                "train/loss": avg_loss,
                "train/step_time": train_time
            }
            # Add CUDA mem stats if available
            if torch.cuda.is_available() and (device is not None and str(device).startswith("cuda")):
                log_dict["train/mem_alloc_gb"] = float(torch.cuda.memory_allocated() / 1e9)
                log_dict["train/mem_reserved_gb"] = float(torch.cuda.memory_reserved() / 1e9)
                log_dict["train/mem_max_alloc_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
            if step is not None:
                wandb_run.log(log_dict, step=step)
            else:
                wandb_run.log(log_dict)
        except Exception:
            pass
    
    return {
        "loss": avg_loss,
        "time": train_time
    }

def train_step(
    model,
    opt,
    batch_in,
    batch_tgt,
    clip_grad,
    device,
    use_bf16, 
    ds_engine = None,
    exclude_vars = None,
):
    did_optimizer_step = False
    if ds_engine is not None:
        batch_in = batch_in.to(ds_engine.local_rank)
        batch_tgt = batch_tgt.to(ds_engine.local_rank)

        print("\n=== Batch contents ===")
        print("Surface vars:", list(batch_in.surf_vars.keys()))
        print("Atmos vars :", list(batch_in.atmos_vars.keys()))

        before_step = int(getattr(ds_engine, "global_steps", 0))

        pred = ds_engine(batch_in) # TODO: aurora not support bf16, need a wrapper function
        loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars)
        ds_engine.backward(loss)
        ds_engine.step()

        did_optimizer_step = int(getattr(ds_engine, "global_steps", before_step)) > before_step

        return loss, did_optimizer_step

    batch_in = batch_in.to(device)
    batch_tgt = batch_tgt.to(device)
    with (
        torch.amp.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        )
        if use_bf16
        else contextlib.nullcontext()
    ):
        pred = model.forward(batch_in)
        loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        opt.step()

    return loss, True

def train_with_validation(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model,
    epochs: int = 100,
    max_steps: Optional[int] = None,
    val_every: int = 5000,
    log_every: int = 1000,
    lr: float = 3e-4,
    clip_grad: float = 1.0,
    device: str = "cuda",
    wandb_run = None,
    use_bf16: bool = True,
    ds_train_cfg: Optional[Dict] = None,
    run_name: Optional[str] = 'small-model',
    resume_checkpoint_path: Optional[str] = None,
    validate_only: bool = False,
    exclude_vars: Optional[list] = None,
    lr_scheduler_cfg: Optional[Dict] = None,
):
    """
    Training loop with periodic validation based on training steps.
    Supports resuming from a checkpoint with same random seed and global_step.
    
    Args:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        model: Model to train
        epochs: Number of training epochs
        max_steps: Optional optimizer-step cap. None means epoch-based behavior.
        val_every: Validate every N steps
        log_every: Log every N steps
        lr: Learning rate
        clip_grad: Gradient clipping value
        device: Device to run on
        wandb_run: Optional wandb run for logging
        use_bf16: Whether to use bfloat16 autocast
        ds_train_cfg: DeepSpeed configuration dictionary
        run_name: Run name for checkpoint directory
        resume_checkpoint_path: Path to checkpoint to resume from (optional)
        lr_scheduler_cfg: Optional LR-schedule config (see `src/train/lr_scheduler.py`).
            Defaults to a flat LR when omitted or disabled.

    Returns:
        Tuple[model, best_val_loss, best_checkpoint_path, ds_engine]
    """
    if max_steps is not None:
        max_steps = int(max_steps)
        if max_steps <= 0:
            raise ValueError(
                f"Invalid training.max_steps={max_steps}. Use null for epoch-based training, "
                "or a positive integer for optimizer-step-capped training."
            )
    
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)

    # ------------------------------------------------------------------
    # LR schedule (linear warmup -> cosine decay), stepped per optimizer step.
    # ------------------------------------------------------------------
    grad_accum = 1
    if ds_train_cfg is not None and ds_train_cfg.get('enabled', False):
        grad_accum = int(
            OmegaConf.to_container(ds_train_cfg.config, resolve=True).get(
                "gradient_accumulation_steps", 1
            )
            or 1
        )

    steps_per_epoch = None
    try:
        steps_per_epoch = max(1, len(train_loader) // max(1, grad_accum))
    except TypeError:
        # Iterable-style loaders have no length; total_steps/max_steps must be set.
        steps_per_epoch = None

    lr_sched = None
    if lr_scheduler_cfg is not None and lr_scheduler_cfg.get("enabled", False):
        total_sched_steps = resolve_total_steps(
            lr_scheduler_cfg,
            epochs=epochs,
            max_steps=max_steps,
            steps_per_epoch=steps_per_epoch,
        )
        lr_sched = build_lr_scheduler(opt, lr_scheduler_cfg, total_sched_steps)
        if lr_sched is not None and _is_rank_zero():
            meta = getattr(lr_sched, "oceanfm_meta", {})
            print(
                f"LR schedule: {meta.get('type')} | base_lr={lr} | "
                f"total_steps={meta.get('total_steps')} | "
                f"warmup_steps={meta.get('warmup_steps')} | "
                f"min_lr={lr * meta.get('min_lr_ratio', 0.0):.3g}",
                flush=True,
            )

    ds_engine = None
    if ds_train_cfg is not None and ds_train_cfg.get('enabled', False):
        # Convert OmegaConf DictConfig to plain dict for DeepSpeed
        ds_config = OmegaConf.to_container(ds_train_cfg.config, resolve=True)
        print(f"[Rank {dist.get_rank()}] Before deepspeed.initialize()", flush=True)
        ds_engine, opt, _, lr_sched = deepspeed.initialize(
            model=model,
            optimizer=opt,
            model_parameters=model.parameters(),
            lr_scheduler=lr_sched,
            config=ds_config,
        )
        print(f"[Rank {dist.get_rank()}] After deepspeed.initialize()", flush=True)
        print("Initialized DeepSpeed engine.")
        print("ZeRO enabled:", ds_engine.zero_optimization())
        print("ZeRO stage:", ds_engine.zero_optimization_stage())

    stop_sync_device = torch.device("cpu")
    if ds_engine is not None and torch.cuda.is_available():
        stop_sync_device = torch.device(f"cuda:{ds_engine.local_rank}")
    elif torch.cuda.is_available() and (device is not None and str(device).startswith("cuda")):
        stop_sync_device = torch.device(device)
    
    best_val_loss = float('inf')
    best_ckpt_path = None
    global_step = 0
    start_epoch = 0
    next_epoch_to_run = 0
    resume_batch_start_idx: Optional[int] = None

    # Prepare checkpoint directory
    ckpt_dir = Path(__file__).resolve().parents[2] / f'checkpoints/{run_name}'
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # Load checkpoint if resume path is provided
    if resume_checkpoint_path is not None and os.path.exists(resume_checkpoint_path):
        if ds_engine is None:
            raise ValueError(
                "resume_checkpoint_path requires DeepSpeed to be enabled "
                "(training.deepspeed.enabled=true)."
            )

        checkpoint_root, checkpoint_tag = _resolve_resume_target(resume_checkpoint_path)

        if _is_rank_zero():
            print(f"Loading checkpoint from: {checkpoint_root} (tag={checkpoint_tag})")

        load_path, client_state = ds_engine.load_checkpoint(
            load_dir=checkpoint_root,
            tag=checkpoint_tag,
            load_optimizer_states=True,
            load_lr_scheduler_states=True,
        )

        if load_path is None:
            raise ValueError(
                f"Failed to load checkpoint from {checkpoint_root} "
                f"with tag {checkpoint_tag}. "
                "If passing a run directory, ensure it contains `latest`, "
                "`best_model`, or `global_step*` checkpoint subdirectories."
            )

        checkpoint_state = None
        if client_state:
            checkpoint_epoch = int(client_state.get("epoch", 0))
            global_step = int(client_state.get("global_step", 0))
            best_val_loss = float(
                client_state.get(
                    "best_val_loss",
                    client_state.get("best_val", float("inf")),
                )
            )
        else:
            checkpoint_state = torch.load(
                Path(load_path) / "mp_rank_00_model_states.pt",
                map_location="cpu",
                weights_only=False,
            )

            checkpoint_epoch = int(checkpoint_state.get("epoch", 0))
            global_step = int(
                checkpoint_state.get(
                    "global_step",
                    checkpoint_state.get("global_steps", 0),
                )
            )
            best_val_loss = float(
                checkpoint_state.get("best_val_loss", float("inf"))
            )

        meta = dict(checkpoint_state or {})
        if client_state:
            meta.update(client_state)

        start_epoch = checkpoint_epoch
        checkpoint_batch_idx = meta.get("batch_idx", None)
        checkpoint_at_epoch_end = bool(meta.get("checkpoint_at_epoch_end", False))

        # Prefer explicit resume cursor when present.
        saved_next_epoch = meta.get("next_epoch_to_run", None)
        if saved_next_epoch is not None:
            next_epoch_to_run = int(saved_next_epoch)
        else:
            # If batch position is available, infer end-of-epoch robustly.
            if checkpoint_batch_idx is not None:
                try:
                    checkpoint_at_epoch_end = checkpoint_at_epoch_end or (
                        int(checkpoint_batch_idx) >= (len(train_loader) - 1)
                    )
                except Exception:
                    pass

            # Conservative default for older checkpoints with no cursor metadata:
            # resume from the same epoch to avoid skipping unfinished data.
            next_epoch_to_run = checkpoint_epoch + 1 if checkpoint_at_epoch_end else checkpoint_epoch

        next_epoch_to_run = max(0, min(int(next_epoch_to_run), int(epochs)))
        remaining_epochs = max(0, int(epochs) - int(next_epoch_to_run))

        # If the checkpoint was captured mid-epoch, continue from the next batch index
        # instead of replaying the epoch from the beginning.
        if (
            checkpoint_batch_idx is not None
            and not checkpoint_at_epoch_end
            and int(next_epoch_to_run) == int(checkpoint_epoch)
        ):
            resume_batch_start_idx = int(checkpoint_batch_idx) + 1
        else:
            resume_batch_start_idx = None

        if _is_rank_zero():
            print(
                f"Resumed from epoch={checkpoint_epoch}, "
                f"next_epoch_to_run={next_epoch_to_run}, "
                f"checkpoint_at_epoch_end={checkpoint_at_epoch_end}, "
                f"checkpoint_batch_idx={checkpoint_batch_idx}, "
                f"resume_batch_start_idx={resume_batch_start_idx}, "
                f"remaining_epochs={remaining_epochs}, "
                f"global_step={global_step}, best_val_loss={best_val_loss}"
            )
        # Restore random seed for reproducibility
        torch.manual_seed(global_step)
        np.random.seed(global_step)
    
    if validate_only:
        val_metrics = validate(
            loader=val_loader,
            model=model,
            device=device,
            wandb_run=wandb_run,
            use_bf16=use_bf16,
            step=global_step,
            ds_engine=ds_engine,
            final_test=False,
            save_predictions=True,
        )
        # how to save val_metrics['predictions']
        print("val_metrics loss:", val_metrics["loss"])
        return model, val_metrics["loss"], ckpt_dir, ds_engine
    
    for step in range(next_epoch_to_run, epochs):
        stop_training = False
        print(step)
        sampler = getattr(train_loader, 'sampler', None)
        if sampler is not None and hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(step)

        resume_batch_offset = (
            int(resume_batch_start_idx)
            if (resume_batch_start_idx is not None and step == next_epoch_to_run)
            else 0
        )
        if sampler is not None and hasattr(sampler, 'set_start_batch_idx'):
            sampler.set_start_batch_idx(resume_batch_offset)
        
        if ds_engine is not None:
            ds_engine.train()
        else:
            model.train()
            model.to(device)
        
        log_loss = 0.0
        log_steps = 0
        # log_flops = 0.0
        log_time = 0.0

        if _is_rank_zero() and resume_batch_offset > 0:
            print(
                f"Resuming epoch {step}: sampler starts directly at batch {resume_batch_offset}."
            )
        
        for batch_idx, (batch_in, batch_tgt) in enumerate(train_loader):
            effective_batch_idx = batch_idx + resume_batch_offset
            
            if torch.cuda.is_available() and global_step % log_every == 0:
                torch.cuda.reset_peak_memory_stats()
            
            start_time = time.time()
            
            # # Profile FLOPs for this step
            # prof.start_profile()
            train_result = train_step(
                model=model,
                opt=opt,
                batch_in=batch_in,
                batch_tgt=batch_tgt,
                clip_grad=clip_grad,
                device=device,
                use_bf16=use_bf16,
                ds_engine=ds_engine,
                exclude_vars=exclude_vars,
            )
            if train_result is None:
                raise RuntimeError(
                    "train_step returned None; every execution branch must return "
                    "(loss, did_optimizer_step)."
                )
            loss, did_optimizer_step = train_result
            
            # prof.stop_profile()
            # step_flops = prof.get_total_flops()
            step_time = time.time() - start_time

            if not did_optimizer_step:
                continue

            # DeepSpeed steps the scheduler inside ds_engine.step(); do it by hand
            # only on the plain-PyTorch path.
            if ds_engine is None and lr_sched is not None:
                lr_sched.step()

            step_loss = loss.item()
            log_loss += step_loss
            log_steps += 1
            if ds_engine is not None:
                global_step = int(ds_engine.global_steps)
            else:
                global_step += 1
            # total_flops_global += step_flops
            # log_flops += step_flops
            log_time += step_time
            
            if global_step % log_every == 0:
                avg_loss = log_loss / log_steps
                # avg_flops = log_flops / log_steps
                # flops_per_sec = log_flops / log_time
                avg_time = log_time / log_steps
                step_lr = current_lr(ds_engine if ds_engine is not None else opt)
                lr_str = f" | lr {step_lr:.3g}" if step_lr is not None else ""
                print(
                    f"step {global_step} | step loss {step_loss:.4f} | avg loss {avg_loss:.4f}"
                    f"{lr_str} | avg time {avg_time:.2f}s"
                )
                log_loss = 0.0
                log_steps = 0
                log_time = 0.0
                # log_flops = 0.0
                
                if wandb_run is not None:
                    log_dict = {
                        "train/step_loss": step_loss,
                        "train/avg_loss": avg_loss,
                        "train/avg_time": avg_time,
                    }
                    if step_lr is not None:
                        log_dict["train/lr"] = step_lr
                    # Add CUDA mem stats if available
                    if torch.cuda.is_available():
                        log_dict["train/mem_alloc_gb"] = float(torch.cuda.memory_allocated() / 1e9)
                        log_dict["train/mem_reserved_gb"] = float(torch.cuda.memory_reserved() / 1e9)
                        log_dict["train/mem_max_alloc_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
                    wandb_run.log(log_dict, step=global_step)
            
            if global_step % val_every == 0 or (batch_idx == len(train_loader) - 1 and step == epochs - 1):
                val_metrics = validate(
                    loader=val_loader,
                    model=model,
                    device=device,
                    wandb_run=wandb_run,
                    use_bf16=use_bf16,
                    step=global_step,
                    ds_engine=ds_engine,
                )
                
                # Save checkpoint with state info for resuming
                if ds_engine is not None:
                    checkpoint_at_epoch_end = (batch_idx == len(train_loader) - 1)
                    resume_cursor_epoch = step + 1 if checkpoint_at_epoch_end else step
                    ds_engine.save_checkpoint(
                        ckpt_dir,
                        tag=f"global_step{global_step}",
                        client_state={
                            'global_step': global_step,
                            'epoch': step,
                            'next_epoch_to_run': resume_cursor_epoch,
                            'batch_idx': effective_batch_idx,
                            'checkpoint_at_epoch_end': checkpoint_at_epoch_end,
                            'best_val_loss': best_val_loss,
                        }
                    )
                
                # Save best model
                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    print(f"New best validation loss: {best_val_loss:.4f}")
                    if ds_engine is not None:
                        ds_engine.save_checkpoint(
                            ckpt_dir,
                            tag="best_model",
                            client_state={
                                'global_step': global_step,
                                'epoch': step,
                                'next_epoch_to_run': resume_cursor_epoch,
                                'batch_idx': effective_batch_idx,
                                'checkpoint_at_epoch_end': checkpoint_at_epoch_end,
                                'best_val_loss': best_val_loss,
                            }
                        )
                        best_ckpt_path = ckpt_dir / "best_model"
                
                if ds_engine is not None:
                    ds_engine.train()
                else:
                    model.train()

            if max_steps is not None and global_step >= max_steps:
                if _is_rank_zero():
                    print(
                        f"Reached training.max_steps={max_steps} at optimizer step {global_step}. "
                        "Stopping training."
                    )
                if ds_engine is not None:
                    ds_engine.save_checkpoint(
                        ckpt_dir,
                        tag=f"final_max_steps_{global_step}",
                        client_state={
                            'global_step': global_step,
                            'epoch': step,
                            'next_epoch_to_run': step,
                            'batch_idx': effective_batch_idx,
                            'checkpoint_at_epoch_end': False,
                            'best_val_loss': best_val_loss,
                        }
                    )
                stop_training = True

            stop_training = _sync_stop_flag(stop_training, stop_sync_device)
            if stop_training:
                break

        if stop_training:
            break
        
        # avg_flops_per_sec = total_flops_global / (global_step * (step_time if step_time > 0 else 1.0)) if global_step > 0 else 0.0
        # print(f"Epoch {step} completed | avg train loss {avg_log_loss:.4f} | total FLOPs {total_flops_global:.2e} | avg FLOPs/sec {avg_flops_per_sec:.2e}")
    # prof.end_profile()
    print(f"\n=== Training Complete ===")
    # print(f"Total FLOPs: {total_flops_global:.2e}")
    print(f"Total global steps: {global_step}")
    
    return model, best_val_loss, ckpt_dir, ds_engine
