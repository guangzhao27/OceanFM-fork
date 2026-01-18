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
) -> Dict[str, float]:
    """
    Validation function - computes loss without gradients.
    
    Args:
        loader: Validation DataLoader
        model: Model to validate (or DeepSpeed engine if ds_engine is provided)
        device: Device to run on
        wandb_run: Optional wandb run for logging
        use_bf16: Whether to use bfloat16 autocast
        step: Current training step for logging
        ds_engine: DeepSpeed engine (if None, use standard PyTorch)
        final_test: Whether this is final test (affects logging)
        save_predictions: Whether to save predictions
        hold_out: Whether this is held-out test set
    
    Returns:
        Dictionary with validation metrics
    """
    
    if ds_engine is not None:
        ds_engine.eval()
        use_autocast = False  # DeepSpeed handles precision
    else:
        model.eval()
        model.to(device)
        use_autocast = use_bf16 and device is not None and device.startswith("cuda") and torch.cuda.is_available()
    
    total_loss = 0
    num_batches = 0
    start_time = time.time()
    
    results = {}  # Initialize results dictionary
    predictions = [] if save_predictions else None
    targets = [] if save_predictions else None
    
    with torch.no_grad():
        for batch_in, batch_tgt in loader:
            if ds_engine is not None:
                batch_in = batch_in.to(ds_engine.local_rank)
                batch_tgt = batch_tgt.to(ds_engine.local_rank)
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
    
    # Average the metrics
    results = {k: v / num_batches for k, v in results.items()}
    avg_loss = total_loss / num_batches  # Calculate average loss
    val_time = time.time() - start_time  # Calculate validation time
    results["loss"] = avg_loss
    results["time"] = val_time
    
    # Log metrics
    if wandb_run is not None:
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
    Test function - computes final metrics and optionally saves predictions.
    
    Args:
        loader: Test DataLoader
        model: Model to test
        device: Device to run on
        wandb_run: Optional wandb run for logging
        use_bf16: Whether to use bfloat16 autocast
        save_predictions: Whether to save predictions for analysis
    
    Returns:
        Dictionary with test metrics
    """
    if ds_engine is not None:
        ds_engine.eval()
    else:
        model.eval()
        model.to(device)
    
        use_autocast = use_bf16 and device is not None and device.startswith("cuda") and torch.cuda.is_available()
    
    total_loss = 0
    num_batches = 0
    start_time = time.time()
    
    results = {}  # Initialize results dictionary
    
    predictions = [] if save_predictions else None
    targets = [] if save_predictions else None
    
    with torch.no_grad():
        for batch_in, batch_tgt in loader:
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
    
    # Average the metrics
    results = {k: v / num_batches for k, v in results.items()}
    avg_loss = total_loss / num_batches  # Calculate average loss
    test_time = time.time() - start_time  # Calculate test time
    results["loss"] = avg_loss
    results["time"] = test_time
    # Attach CUDA memory stats if available
    try:
        if torch.cuda.is_available() and (device is not None and str(device).startswith("cuda")):
            results["mem_alloc_gb"] = float(torch.cuda.memory_allocated() / 1e9)
            results["mem_reserved_gb"] = float(torch.cuda.memory_reserved() / 1e9)
            results["mem_max_alloc_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
    except Exception:
        pass
    
    # Log metrics
    if wandb_run is not None:
        try:
            if hold_out:
                wandb_run.log({f"heldout_test/{k}": v for k, v in results.items()})
            else:
                wandb_run.log({f"test/{k}": v for k, v in results.items()})
        except Exception:
            pass
    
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
        
        if ds_engine is not None:
            batch_in = batch_in.to(ds_engine.local_rank)
            batch_tgt = batch_tgt.to(ds_engine.local_rank)
            pred = ds_engine(batch_in) # TODO: aurora not support bf16, need a wrapper function
            # the meta data lon after turn to bf16 will fall out of range and not monopolically increase
            loss = next_step_loss(pred, batch_tgt)
            # ds_engine.zero_grad()
            ds_engine.backward(loss)
            # rely on DeepSpeed for gradient clipping per config
            ds_engine.step()
            # print("loss (deepspeed):", loss.item())
            
            if i == 0:
                for name, param in ds_engine.module.named_parameters():
                    print("Param:", name, "dtype:", param.dtype)
                    break

                # Input + Pred dtype
                # print("batch_in dtype:", batch_in.dtype)
                # print("pred dtype:", pred.dtype)
                # print("loss dtype:", loss.dtype)
                global_rank = ds_engine.global_rank
                mem_allocated = torch.cuda.memory_allocated() / (1024 ** 3)
                mem_reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                mem_max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)

                print(f"[Global Rank {global_rank}] GPU memory allocated: {mem_allocated:.2f} GB | reserved: {mem_reserved:.2f} GB | max allocated: {mem_max_allocated:.2f} GB")
                print(f"[Global Rank {global_rank}] loss at batch {i}: {loss.item():.4f}")
                print(f"[Global Rank {global_rank}] meta data at batch {i}: {batch_in.metadata.time}")
            # deepspeed.comm.barrier()
            # global_rank = ds_engine.global_rank
            # print('global rank', global_rank, 'loss', loss.item())
        else:
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext():
                batch_in = batch_in.to(device)
                batch_tgt = batch_tgt.to(device)    
                pred = model.forward(batch_in)
                loss = next_step_loss(pred, batch_tgt)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()
        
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


def train_with_validation(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model,
    epochs: int = 100,
    val_every: int = 100,
    log_every: int = 10,
    lr: float = 3e-4,
    clip_grad: float = 1.0,
    device: str = "cuda",
    wandb_run = None,
    use_bf16: bool = True,
    ds_train_cfg: Optional[Dict] = None,
):
    """
    Training loop with periodic validation.
    
    Args:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        model: Model to train
        steps: Number of training steps
        val_every: Validate every N steps
        lr: Learning rate
        clip_grad: Gradient clipping value
        device: Device to run on
        wandb_run: Optional wandb run for logging
        use_bf16: Whether to use bfloat16 autocast
        ds_train_cfg: DeepSpeed configuration dictionary
    
    Returns:
        Tuple[model, best_val_loss, best_checkpoint_path]
    """
    
    # model.to(device)
    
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

    # Prepare checkpoint filename components
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = None
    try:
        if wandb_run is not None:
            run_name = getattr(wandb_run, 'name', None) or getattr(wandb_run, 'id', None)
    except Exception:
        pass
    if run_name is None:
        run_name = 'no-wandb'
    ckpt_dir = '/pscratch/sd/g/gzhao27/OFM/checkpoints'
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_filename = f"{ts}_{run_name}_best_model.pt"
    ckpt_fullpath = os.path.join(ckpt_dir, ckpt_filename)
    
    for step in range(epochs):
        # Reset CUDA peak memory stats at the start of each step for clearer per-step max values
        torch.cuda.reset_peak_memory_stats()
        # Training step
        train_loader.sampler.set_epoch(step)
        train_metrics = train(
            loader=train_loader,
            model=model,
            optimizer=opt,
            clip_grad=clip_grad,
            device=device,
            wandb_run=wandb_run,
            use_bf16=use_bf16,
            step=step,
            ds_engine=ds_engine,
        )
        
        print(f"step {step} | train loss {train_metrics['loss']:.4f}")
        
        # Periodic validation (every val_every) and always validate at the final step
        is_periodic = (step % val_every == 0 and step > 0)
        is_final = (step == epochs - 1)
        if is_periodic or is_final:
            val_metrics = validate(
                loader=val_loader,
                model=model,
                device=device,
                wandb_run=wandb_run,
                use_bf16=use_bf16,
                step=step,
                ds_engine=ds_engine,
            )
            
            # Save best model
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                print(f"New best validation loss: {best_val_loss:.4f}")
                torch.save(model.state_dict(), ckpt_fullpath)
                best_ckpt_path = ckpt_fullpath
                print(f"Saved best model to: {best_ckpt_path}")
    
    return model, best_val_loss, best_ckpt_path, ds_engine
