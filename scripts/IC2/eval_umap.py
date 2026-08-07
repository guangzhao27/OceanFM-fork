import sys, os
from pathlib import Path

repo_root = Path("/hpcgpfs01/scratch/mmorrison/OceanFM-fork").resolve()
os.chdir(repo_root)
sys.path.append(str(repo_root))

import torch
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

from src.models.oasis_wrappers import build_oasis_model
from src.data.loaders import build_train_val_test_dataloaders
cfg = OmegaConf.load("configs/deepspeed_config.yaml")

cfg.aurora_model.stage = "S"

cfg.xarray.var_2d_names = []
cfg.xarray.var_3d_names = ["thetao", "so"]
cfg.xarray.static_names = ["ocean_mask_2d"]
cfg.xarray.static3d_names = ["ocean_mask_3d"]

cfg.xarray.history = 2
cfg.xarray.horizon = 1   # original task: t-1, t -> t+1

BASE = "/hpcgpfs01/scratch/gzhao/OMIP-zarr"

cfg.xarray.external_stats_path = f"{BASE}/averaged_summary_statistics.nc"
cfg.xarray.ocean_mask_2d_path = f"{BASE}/2d_land_mask.nc"
cfg.xarray.ocean_mask_3d_path = f"{BASE}/3d_land_mask.nc"

with open(f"{BASE}/train_file_list.txt") as f:
    files = [line.strip() for line in f if line.strip()]

cfg.xarray.data_paths = [f"{BASE}/{name}" for name in files[:14]]
loaders = build_train_val_test_dataloaders(
    file_paths=list(cfg.xarray.data_paths),
    xcfg=cfg.xarray,
    use_deepspeed=True,
    external_stats_path=str(cfg.xarray.external_stats_path),
    ocean_mask_2d_path=str(cfg.xarray.ocean_mask_2d_path),
    ocean_mask_3d_path=str(cfg.xarray.ocean_mask_3d_path),
    batch_size=4,
    num_workers=0,
    sampling_rate=1.0,
)

train_loader = loaders["train"]
device = "cuda" if torch.cuda.is_available() else "cpu"

model_cfg = cfg.model_stages[cfg.aurora_model.stage]

model = build_oasis_model(
    cfg.xarray,
    model_cfg,
    use_small_model=bool(cfg.training.get("use_small_model", False)),
).to(device)

checkpoint_path = "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_1/global_step12000"

state = get_fp32_state_dict_from_zero_checkpoint(
    str(Path(checkpoint_path).parent),
    tag=Path(checkpoint_path).name,
)

cleaned = {}
for k, v in state.items():
    k = k.removeprefix("module.")
    k = k.removeprefix("model.")
    k = k.removeprefix("aurora.")
    cleaned[k] = v

missing, unexpected = model.load_state_dict(cleaned, strict=False)
print("missing:", len(missing), "unexpected:", len(unexpected))

model.eval()
captured = {}

def save_backbone_output(module, inputs, output):
    captured["embedding"] = output.detach()

hook_handle = model.backbone.register_forward_hook(save_backbone_output)

batch_in, batch_tgt = next(iter(train_loader))
batch_in = batch_in.to(device)
batch_tgt = batch_tgt.to(device)

# Choose which sample inside the batch to visualize
sample_idx = 0

with torch.no_grad():
    captured.clear()
    _ = model(batch_in)

emb = captured["embedding"].float()

# Keep only one sample/time example
emb = emb[sample_idx : sample_idx + 1]  # [1, tokens, dim]

#modify this line to select different variable for UMAP visualization
so = batch_tgt.atmos_vars["thetao"].float()
so = so[sample_idx : sample_idx + 1]

# Expected so shape: [1, T, depth, H, W]
time_idx = 0
depth_idx = 12 
so_field = so[:, time_idx, depth_idx, :, :]  # [1, H, W]

patch_size = int(model_cfg.patch_size)
latent_levels = int(model_cfg.latent_levels)

B, tokens, dim = emb.shape
H, W = so_field.shape[-2:]

height = (H // patch_size) * patch_size
width = (W // patch_size) * patch_size

so_field = so_field[:, :height, :width]

patch_h = height // patch_size
patch_w = width // patch_size

# Convert grid so into patch-aligned labels.
# Each UMAP point corresponds to one model patch location.
so_patches = so_field.reshape(
    B,
    patch_h,
    patch_size,
    patch_w,
    patch_size,
).mean(dim=(2, 4))  # [1, patch_h, patch_w]

# Backbone tokens include latent levels.
emb = emb.reshape(B, latent_levels, patch_h, patch_w, dim)

# Collapse latent levels, but keep spatial patch locations.
emb = emb.mean(dim=1)  # [1, patch_h, patch_w, dim]

X = emb.reshape(B * patch_h * patch_w, dim).cpu().numpy()
so_labels = so_patches.reshape(B * patch_h * patch_w).cpu().numpy()

print("UMAP points:", X.shape[0])
print("Embedding shape:", X.shape)
print("so label shape:", so_labels.shape)
import umap

reducer = umap.UMAP(
    n_neighbors=30,
    min_dist=0.1,
    metric="euclidean",
    random_state=42,
)

X_umap = reducer.fit_transform(X)
plt.figure(figsize=(8, 7), dpi=160)
sc = plt.scatter(
    X_umap[:, 0],
    X_umap[:, 1],
    c=so_labels,
    cmap="coolwarm",
    s=14,
    alpha=0.85,
    linewidths=0,
)

plt.colorbar(sc, label="target thetao at depth=12")
plt.title("UMAP of OASIS Backbone Embeddings Colored by thetao")
plt.xlabel("UMAP-1")
plt.ylabel("UMAP-2")
plt.grid(alpha=0.15)
plt.tight_layout()
plt.savefig("/hpcgpfs01/scratch/mmorrison/umap_oasis_thetao_12.png", bbox_inches="tight")
plt.show()