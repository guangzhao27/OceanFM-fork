import torch
from torch.utils.data import Dataset, DataLoader
from .loss import next_step_loss, next_step_metrics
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


class _IndexListSampler(torch.utils.data.Sampler):
    """Yield a fixed, precomputed list of dataset indices."""

    def __init__(self, indices):
        self.indices = list(indices)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def _loader_skipping(loader: DataLoader, n_batches: int) -> DataLoader:
    """The same loader for ONE epoch, minus its first `n_batches`, WITHOUT loading them.

    Resume used to restart an interrupted epoch from batch 0 (only
    `{global_step, epoch, best_val_loss}` were checkpointed), so every relay hop
    that died mid-epoch retrained the head of that epoch. On `oasis_arm3_res` this
    ran the job past its cosine horizon to step 25500 with the epoch counter at ~7,
    `DONE` never written, and the head of each interrupted epoch seen several times
    (log.md 2026-09-14).

    Skipping has to happen at the sampler, not by iterating: the loop is
    loader-bound, so consuming ~1000 batches just to discard them would cost hours.
    Exactness relies on the sampler's order being reproducible for the epoch —
    true for `DistributedSampler` after `set_epoch(epoch)` (seeded by seed+epoch),
    and for the `SequentialSampler` the non-distributed path gets from
    `shuffle=None`. Call this AFTER `set_epoch`.
    """
    rest = list(iter(loader.sampler))[n_batches * loader.batch_size:]
    kw = dict(
        batch_size=loader.batch_size,
        sampler=_IndexListSampler(rest),
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        collate_fn=loader.collate_fn,
        drop_last=loader.drop_last,
    )
    if loader.num_workers > 0:
        kw["prefetch_factor"] = loader.prefetch_factor
        kw["persistent_workers"] = loader.persistent_workers
    return DataLoader(loader.dataset, **kw)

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
    loss_kwargs: Optional[Dict] = None,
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
                loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars, **(loss_kwargs or {}))
                metrics = next_step_metrics(pred, batch_tgt, exclude_vars=exclude_vars)
                
            else:
                batch_in = batch_in.to(device)
                batch_tgt = batch_tgt.to(device)
                
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext():
                    pred = model.forward(batch_in)
                    loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars, **(loss_kwargs or {}))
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
        
        loss = train_step(
            model=model,
            opt=optimizer,
            batch_in=batch_in,
            batch_tgt=batch_tgt,
            clip_grad=clip_grad,
            device=device,
            use_bf16=use_bf16,
            ds_engine=ds_engine,
        )
        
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
    loss_kwargs = None,
):
    if ds_engine is not None:
        batch_in = batch_in.to(ds_engine.local_rank)
        batch_tgt = batch_tgt.to(ds_engine.local_rank)
        pred = ds_engine(batch_in) # TODO: aurora not support bf16, need a wrapper function
        loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars, **(loss_kwargs or {}))
        ds_engine.backward(loss)
        ds_engine.step()
    else:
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
            loss = next_step_loss(pred, batch_tgt, exclude_vars=exclude_vars, **(loss_kwargs or {}))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            opt.step()
    
    return loss

def train_with_validation(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model,
    epochs: int = 100,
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
    warm_start_checkpoint_path: Optional[str] = None,
    warm_start_tag: Optional[str] = None,
    validate_only: bool = False,
    exclude_vars: Optional[list] = None,
    loss_kwargs: Optional[Dict] = None,
):
    """
    Training loop with periodic validation based on training steps.
    Supports resuming from a checkpoint with same random seed and global_step.
    
    Args:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        model: Model to train
        epochs: Number of training epochs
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
        warm_start_checkpoint_path: Load only the MODEL WEIGHTS from this checkpoint and
            start a new run (step 0, fresh optimizer and LR schedule). Unlike
            `resume_checkpoint_path` the load is non-strict, so parameters the checkpoint
            does not contain keep their initialisation. That is what lets an architecture
            lever which is an identity at initialisation (e.g. the decoder's per-level
            gain, which starts at 1) continue an existing run instead of costing a
            retrain. Ignored when `resume_checkpoint_path` is set, so a relay hop always
            continues its own run.
        warm_start_tag: Checkpoint tag to warm-start from, e.g. `global_step24750`. Give
            it explicitly: DeepSpeed repoints the `latest` file to `best_model` after
            every best save, so the default is not the newest step.
    
    Returns:
        Tuple[model, best_val_loss, best_checkpoint_path, ds_engine]
    """
    
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    ds_engine = None
    if ds_train_cfg is not None and ds_train_cfg.get('enabled', False):
        # Convert OmegaConf DictConfig to plain dict for DeepSpeed
        ds_config = OmegaConf.to_container(ds_train_cfg.config, resolve=True)
        ds_engine, opt, _, _ = deepspeed.initialize(
            model=model,
            optimizer=opt,
            model_parameters=model.parameters(),
            config=ds_config,
        )
        print("Initialized DeepSpeed engine.")
        print("ZeRO enabled:", ds_engine.zero_optimization())
        print("ZeRO stage:", ds_engine.zero_optimization_stage())
    
    best_val_loss = float('inf')
    best_ckpt_path = None
    global_step = 0
    start_epoch = 0
    resume_batches = 0  # batches of `start_epoch` already trained before the resume

    # Prepare checkpoint directory
    ckpt_dir = Path(__file__).resolve().parents[2] / f'checkpoints/{run_name}'
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # ------------------------------------------------------------------
    # Warm start: model weights only, from a DIFFERENT run. Starts a new run at
    # step 0 with a fresh optimizer and LR curve; a relay resume (below) takes
    # precedence, because a hop must continue the run it belongs to.
    # ------------------------------------------------------------------
    if warm_start_checkpoint_path is not None:
        if resume_checkpoint_path is not None and os.path.exists(resume_checkpoint_path):
            if _is_rank_zero():
                print(f"[warm-start] IGNORED ({warm_start_checkpoint_path}) \u2014 this job "
                      f"is resuming {resume_checkpoint_path}.")
        elif not os.path.exists(warm_start_checkpoint_path):
            raise FileNotFoundError(
                f"warm_start_checkpoint_path does not exist: {warm_start_checkpoint_path}"
            )
        else:
            if _is_rank_zero():
                print(f"[warm-start] loading MODEL WEIGHTS ONLY from "
                      f"{warm_start_checkpoint_path} (tag={warm_start_tag or 'latest'}); "
                      f"optimizer, LR schedule and step counter start fresh.")
            ds_engine.load_checkpoint(
                warm_start_checkpoint_path,
                tag=warm_start_tag,
                load_module_strict=False,   # new parameters keep their initialisation
                load_optimizer_states=False,
                load_lr_scheduler_states=False,
                load_module_only=True,
            )
            # Report the parameters the checkpoint did NOT supply. A silent mismatch
            # here is the difference between continuing a run and quietly restarting it.
            if _is_rank_zero():
                _gain = getattr(getattr(model, "decoder", None), "atmos_gain", None)
                if _gain is not None:
                    _v = torch.cat([g.detach().float().flatten() for g in _gain.values()])
                    print(f"[warm-start] decoder per-level gain: {_v.numel()} params, "
                          f"min {_v.min():.4f} max {_v.max():.4f} (1.0000 everywhere "
                          f"means this is an exact continuation of the source run)")

    # Load checkpoint if resume path is provided
    if resume_checkpoint_path is not None and os.path.exists(resume_checkpoint_path):
        if _is_rank_zero():
            print(f"Loading checkpoint from: {resume_checkpoint_path}")
        
        # Restore the LR-scheduler state too: with a DeepSpeed cosine/warmup
        # scheduler configured, relay jobs must continue the SAME curve rather
        # than restart warmup on every resume. DeepSpeed no-ops this cleanly when
        # no scheduler is configured (e.g. the legacy Aurora path).
        _, client_state = ds_engine.load_checkpoint(
            resume_checkpoint_path,
            load_optimizer_states=True,
            load_lr_scheduler_states=True,
        )
        
        if client_state is not None:
            global_step = client_state.get('global_step', 0)
            start_epoch = client_state.get('epoch', 0)
            if 'batch_idx' in client_state:
                resume_batches = int(client_state['batch_idx'])
            elif _is_rank_zero():
                print("[resume] WARNING: checkpoint predates batch_idx tracking; the "
                      "interrupted epoch will be replayed from batch 0.")
            if resume_batches >= len(train_loader):   # saved on the epoch's last batch
                start_epoch += 1
                resume_batches = 0
            best_val_loss = client_state.get('best_val_loss', float('inf'))
            
            if _is_rank_zero():
                print(f"Resumed from checkpoint: global_step={global_step}, epoch={start_epoch}, "
                      f"batch={resume_batches}/{len(train_loader)}, best_val_loss={best_val_loss:.4f}")
        else:
            raise ValueError("No client_state found in the checkpoint to resume training state.")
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
            exclude_vars=exclude_vars,
            loss_kwargs=loss_kwargs,
        )
        # how to save val_metrics['predictions']
        print("val_metrics loss:", val_metrics["loss"])
        return model, val_metrics["loss"], ckpt_dir, ds_engine
    
    for step in range(start_epoch, epochs):
        print(step)
        if hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(step)
        # Continue an interrupted epoch where it stopped instead of replaying it.
        skip = resume_batches if step == start_epoch else 0
        epoch_loader = _loader_skipping(train_loader, skip) if skip else train_loader
        if skip and _is_rank_zero():
            print(f"[resume] epoch {step}: skipping {skip} already-trained batches, "
                  f"{len(epoch_loader)} remain")
        
        if ds_engine is not None:
            ds_engine.train()
        else:
            model.train()
            model.to(device)
        
        log_loss = 0.0
        log_steps = 0
        # log_flops = 0.0
        log_time = 0.0
        
        # start=skip keeps batch_idx an index into the FULL epoch, so the
        # "last batch of the last epoch" validation check below stays correct.
        for batch_idx, (batch_in, batch_tgt) in enumerate(epoch_loader, start=skip):
            
            if global_step % log_every == 0:
                torch.cuda.reset_peak_memory_stats()
            
            start_time = time.time()
            
            # # Profile FLOPs for this step
            # prof.start_profile()
            loss = train_step(
                model=model,
                opt=opt,
                batch_in=batch_in,
                batch_tgt=batch_tgt,
                clip_grad=clip_grad,
                device=device,
                use_bf16=use_bf16,
                ds_engine=ds_engine,
                exclude_vars=exclude_vars,
                loss_kwargs=loss_kwargs,
            )
            
            # prof.stop_profile()
            # step_flops = prof.get_total_flops()
            step_time = time.time() - start_time
            
            step_loss = loss.item()
            log_loss += step_loss
            log_steps += 1
            global_step += 1    
            # total_flops_global += step_flops
            # log_flops += step_flops
            log_time += step_time
            
            if global_step % log_every == 0:
                avg_loss = log_loss / log_steps
                # avg_flops = log_flops / log_steps
                # flops_per_sec = log_flops / log_time
                avg_time = log_time / log_steps
                print(
                    f"step {global_step} | step loss {step_loss:.4f} | avg loss {avg_loss:.4f} | avg time {avg_time:.2f}s"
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
                    exclude_vars=exclude_vars,
                    loss_kwargs=loss_kwargs,
                )
                
                # Save checkpoint with state info for resuming
                ds_engine.save_checkpoint(
                    ckpt_dir,
                    tag=f"global_step{global_step}",
                    client_state={
                        'global_step': global_step,
                        'epoch': step,
                        'batch_idx': batch_idx + 1,
                        'best_val_loss': best_val_loss,
                    }
                )
                
                # Save best model
                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    print(f"New best validation loss: {best_val_loss:.4f}")
                    ds_engine.save_checkpoint(
                        ckpt_dir,
                        tag="best_model",
                        client_state={
                            'global_step': global_step,
                            'epoch': step,
                            'batch_idx': batch_idx + 1,
                            'best_val_loss': best_val_loss,
                        }
                    )
                    best_ckpt_path = ckpt_dir / "best_model"
                
                if ds_engine is not None:
                    ds_engine.train()
                else:
                    model.train()
        
        # avg_flops_per_sec = total_flops_global / (global_step * (step_time if step_time > 0 else 1.0)) if global_step > 0 else 0.0
        # print(f"Epoch {step} completed | avg train loss {avg_log_loss:.4f} | total FLOPs {total_flops_global:.2e} | avg FLOPs/sec {avg_flops_per_sec:.2e}")
    # prof.end_profile()
    print(f"\n=== Training Complete ===")
    # print(f"Total FLOPs: {total_flops_global:.2e}")
    print(f"Total global steps: {global_step}")
    
    return model, best_val_loss, ckpt_dir, ds_engine
