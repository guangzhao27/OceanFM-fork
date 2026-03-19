import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent.parent
print("Adding repo root to sys.path:", repo_root)
sys.path.append(str(repo_root))

from omegaconf import OmegaConf, DictConfig
import hydra
import torch
import os
import numpy as np
import matplotlib.pyplot as plt
import cmocean

from src.models.aurora_wrappers import build_aurora_model
from src.data.loaders import build_train_val_test_dataloaders
from src.train.aurora_train import validate
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint


def is_rank_zero():
    return True  # Single GPU evaluation, always rank 0


def plot_comparison(pred, gt, var_name, level_idx, save_path):
    """Plot ground truth, prediction, and error side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Choose colormap based on variable
    if var_name in ['tos', 'thetao']:
        cmap = cmocean.cm.thermal
    elif var_name in ['sos', 'so']:
        cmap = cmocean.cm.haline
    elif var_name in ['uo', 'vo', 'uas', 'vas']:
        cmap = cmocean.cm.balance
    elif var_name == 'zos':
        cmap = cmocean.cm.balance
    elif var_name in ['sithick', 'siconc']:
        cmap = cmocean.cm.ice
    else:
        cmap = 'viridis'
    
    # Ground Truth
    im1 = axes[0].imshow(gt, cmap=cmap, aspect='auto')
    axes[0].set_title(f'Ground Truth - {var_name}')
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    plt.colorbar(im1, ax=axes[0])
    
    # Prediction
    vmin, vmax = gt.min(), gt.max()
    im2 = axes[1].imshow(pred, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    axes[1].set_title(f'Prediction - {var_name}')
    axes[1].set_xlabel('Longitude')
    axes[1].set_ylabel('Latitude')
    plt.colorbar(im2, ax=axes[1])
    
    # Error
    error = pred - gt
    im3 = axes[2].imshow(error, cmap='RdBu_r', aspect='auto', 
                         vmin=-abs(error).max(), vmax=abs(error).max())
    axes[2].set_title(f'Error (Pred - GT) - {var_name}')
    axes[2].set_xlabel('Longitude')
    axes[2].set_ylabel('Latitude')
    plt.colorbar(im3, ax=axes[2])
    
    plt.suptitle(f'{var_name} - Level {level_idx}', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {save_path}")


@torch.no_grad()
def run_inference_and_plot(model, loader, device, var_2d_names, var_3d_names, 
                           num_depth_levels, output_dir, use_bf16=True):
    """Run inference on one batch and generate plots."""
    model.eval()
    
    # Get one batch
    batch = next(iter(loader))
    
    # Move to device
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
             for k, v in batch.items()}
    
    # Run inference
    if use_bf16:
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            pred = model(batch)
    else:
        pred = model(batch)
    
    # Extract predictions and ground truth
    pred_2d = pred.surf_vars[0].cpu().numpy()  # [B, C_2d, H, W]
    pred_3d = pred.atmos_vars[0].cpu().numpy()  # [B, C_3d*L, H, W]
    
    gt_2d = batch['target_surface_level'][0].cpu().numpy()  # [B, C_2d, H, W]
    gt_3d = batch['target_atmospheric_level'][0].cpu().numpy()  # [B, C_3d*L, H, W]
    
    # Reshape 3D variables
    B, _, H, W = pred_3d.shape
    pred_3d = pred_3d.reshape(B, len(var_3d_names), num_depth_levels, H, W)
    gt_3d = gt_3d.reshape(B, len(var_3d_names), num_depth_levels, H, W)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save batch and predictions for later analysis
    save_path = os.path.join(output_dir, 'inference_data.npz')
    np.savez(
        save_path,
        pred_2d=pred_2d,
        pred_3d=pred_3d,
        gt_2d=gt_2d,
        gt_3d=gt_3d,
        var_2d_names=var_2d_names,
        var_3d_names=var_3d_names,
        num_depth_levels=num_depth_levels
    )
    print(f"Saved batch and predictions to {save_path}")
    print(f"  pred_2d shape: {pred_2d.shape} (B, C_2d, H, W)")
    print(f"  pred_3d shape: {pred_3d.shape} (B, C_3d, L, H, W)")
    print(f"  gt_2d shape: {gt_2d.shape}")
    print(f"  gt_3d shape: {gt_3d.shape}")
    
    # Plot first sample (index 0)
    sample_idx = 0
    
    # Plot 2D variables (surface level = 0)
    for var_idx, var_name in enumerate(var_2d_names):
        pred_slice = pred_2d[sample_idx, var_idx]
        gt_slice = gt_2d[sample_idx, var_idx]
        save_path = os.path.join(output_dir, f'{var_name}_surface.png')
        plot_comparison(pred_slice, gt_slice, var_name, 0, save_path)
    
    # Plot 3D variables (first level = 0)
    level_idx = 0
    for var_idx, var_name in enumerate(var_3d_names):
        pred_slice = pred_3d[sample_idx, var_idx, level_idx]
        gt_slice = gt_3d[sample_idx, var_idx, level_idx]
        save_path = os.path.join(output_dir, f'{var_name}_level{level_idx}.png')
        plot_comparison(pred_slice, gt_slice, var_name, level_idx, save_path)
    
    print(f"\nGenerated {len(var_2d_names) + len(var_3d_names)} plots in {output_dir}")


@hydra.main(version_base=None, config_path="../../configs", config_name="deepspeed_config")
def main(cfg: DictConfig):
    if is_rank_zero():
        print("="*80)
        print("EVALUATION MODE - No Training")
        print("="*80)
        print(OmegaConf.to_yaml(cfg))
    
    xcfg = cfg.xarray
    model_cfg = cfg.model_stages[cfg.aurora_model.stage]
    train_cfg = cfg.training
    
    # Check checkpoint path
    checkpoint_path = train_cfg.get('resume_checkpoint_path', None)
    if not checkpoint_path:
        raise ValueError("resume_checkpoint_path must be provided for evaluation mode!")
    
    print(f"Checkpoint path: {checkpoint_path}")
    
    # Single GPU setup
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Build dataloaders
    data_paths = xcfg.data_paths
    loaders = build_train_val_test_dataloaders(
        file_paths=data_paths,
        use_deepspeed=True,
        xcfg=xcfg,
        external_stats_path=xcfg.external_stats_path,
        ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
        ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
        batch_size=train_cfg.batch_size,
        num_workers=0,
        sampling_rate=float(getattr(train_cfg, 'sampling_rate', 1.0)),
    )
    
    val_loader = loaders['val']
    test_loader = loaders['test']
    
    if is_rank_zero():
        print(f"Val loader size: {len(val_loader.dataset)}")
        print(f"Test loader size: {len(test_loader.dataset)}")
    
    # Build model
    use_small = train_cfg.get('use_small_model', True)
    model = build_aurora_model(xcfg, model_cfg, use_small_model=use_small)
    
    total_params = sum(p.numel() for p in model.parameters())
    if is_rank_zero():
        print(f"Model built. Total parameters: {total_params/1e9:.2f}B")
    
    # Load checkpoint
    if is_rank_zero():
        print(f"\nLoading checkpoint from: {checkpoint_path}")
    
    # Auto-detect checkpoint tag (best_model, global_stepXXXX, etc.)
    checkpoint_tag = None
    if os.path.exists(os.path.join(checkpoint_path, "best_model")):
        checkpoint_tag = "best_model"
    else:
        # Look for global_step directories
        for item in os.listdir(checkpoint_path):
            if item.startswith("global_step") and os.path.isdir(os.path.join(checkpoint_path, item)):
                checkpoint_tag = item
                break
    
    if checkpoint_tag:
        print(f"Detected checkpoint tag: {checkpoint_tag}")
    
    try:
        # Try DeepSpeed Zero checkpoint extraction
        if checkpoint_tag:
            state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_path, tag=checkpoint_tag)
        else:
            state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_path)
        model.load_state_dict(state_dict)
        if is_rank_zero():
            print(f"Successfully loaded DeepSpeed Zero checkpoint (tag: {checkpoint_tag})")
    except Exception as e:
        if is_rank_zero():
            print(f"DeepSpeed loading failed: {e}")
            print("Trying alternative loading methods...")
        
        # Try model.pt
        model_pt = os.path.join(checkpoint_path, "model.pt")
        if os.path.exists(model_pt):
            state_dict = torch.load(model_pt, map_location=device)
            model.load_state_dict(state_dict)
            if is_rank_zero():
                print(f"Loaded from {model_pt}")
        else:
            raise FileNotFoundError(f"Could not load checkpoint from {checkpoint_path}")
    
    model = model.to(device)
    model.eval()
    
    # Run validation
    if is_rank_zero():
        print("\n" + "="*80)
        print("VALIDATION")
        print("="*80)
    
    val_metrics = validate(
        loader=val_loader,
        model=model,
        device=device,
        wandb_run=None,
        use_bf16=train_cfg.use_bf16,
        final_test=False,
        save_predictions=False,
        ds_engine=None,
    )
    
    if is_rank_zero():
        print(f"Validation metrics: {val_metrics}")
    
    # Run test
    if is_rank_zero():
        print("\n" + "="*80)
        print("TEST")
        print("="*80)
    
    test_metrics = validate(
        loader=test_loader,
        model=model,
        device=device,
        wandb_run=None,
        use_bf16=train_cfg.use_bf16,
        final_test=True,
        save_predictions=False,
        ds_engine=None,
    )
    
    if is_rank_zero():
        print(f"Test metrics: {test_metrics}")
    
    # Run held-out test if specified
    heldout_test_path = xcfg.get('heldout_test_path', None)
    if heldout_test_path:
        if is_rank_zero():
            print("\n" + "="*80)
            print(f"HELD-OUT TEST: {heldout_test_path}")
            print("="*80)
        
        heldout_loader = build_train_val_test_dataloaders(
            file_paths=heldout_test_path,
            xcfg=xcfg,
            use_deepspeed=train_cfg.deepspeed.enabled,
            external_stats_path=xcfg.external_stats_path,
            ocean_mask_2d_path=xcfg.ocean_mask_2d_path,
            ocean_mask_3d_path=xcfg.ocean_mask_3d_path,
            batch_size=train_cfg.batch_size,
            num_workers=0,
        )['test']
        
        heldout_metrics = validate(
            loader=heldout_loader,
            model=model,
            device=device,
            wandb_run=None,
            use_bf16=train_cfg.use_bf16,
            final_test=True,
            save_predictions=False,
            ds_engine=None,
        )
        
        if is_rank_zero():
            print(f"Held-out test metrics: {heldout_metrics}")
    
    # Generate plots (only on rank 0)
    if is_rank_zero():
        print("\n" + "="*80)
        print("GENERATING PLOTS")
        print("="*80)
        
        output_dir = os.path.join(checkpoint_path, "evaluation_plots")
        
        run_inference_and_plot(
            model=model,
            loader=test_loader,
            device=device,
            var_2d_names=xcfg.var_2d_names,
            var_3d_names=xcfg.var_3d_names,
            num_depth_levels=xcfg.num_depth_levels,
            output_dir=output_dir,
            use_bf16=train_cfg.use_bf16
        )
        
        print("\n" + "="*80)
        print("EVALUATION COMPLETE")
        print("="*80)


if __name__ == "__main__":
    import sys
    
    # Filter out DeepSpeed-specific arguments
    filtered_args = []
    i = 0
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg.startswith('--local_rank'):
            i += 1
            if '=' not in arg and i < len(sys.argv) and not sys.argv[i].startswith('--'):
                i += 1
        else:
            filtered_args.append(arg)
            i += 1
    
    sys.argv = filtered_args
    main()
