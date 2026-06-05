# Plan: Flexible 2D-Only / 3D-Only Model Wrapper

## Problem

`src/models/aurora_wrappers.py` initialises `AuroraPretrained` / `AuroraSmallPretrained`
with both `surf_vars` (2-D surface fields) and `atmos_vars` (3-D volumetric fields).
Aurora's internal encoder hard-codes two separate patch-embed branches – one for each
kind – so passing an empty list to either breaks the model.

This means we cannot train on:
- **ocean-surface-only** datasets (e.g. GLORYS12 SST/SSH/SIC without depth levels)
- **depth-profile-only** datasets (just `thetao`, `so`, `uo`, `vo` with no surface fields)

The fix is a lightweight custom model that owns its own encoder/decoder and accepts
whichever of the two variable types is present.

---

## Scope of Changes

| Layer | File(s) | What changes |
|-------|---------|--------------|
| Config | `configs/xarray_config.py` | Allow `var_2d_names` or `var_3d_names` to be empty tuple |
| Dataset | `src/data/dataset.py` | Skip 2D or 3D slicing when the list is empty; emit empty dicts |
| Dataset | `src/data/glorys_dataset.py` | Same guard for GLORYS file-sequence dataset |
| Dataset | `src/data/era5_glorys_dataset.py` | Same guard |
| Stats loader | `src/data/dataset.py` (`load_external_stats_from_summary`) | Skip stat loading for absent var lists |
| Collation | `src/data/loaders.py` (`collate_xarray_aurora`) | Handle empty `var_2ds` / `var_3ds` dicts |
| **New model** | `src/models/flexible_model.py` | New class `FlexibleOceanModel` |
| Model builder | `src/models/aurora_wrappers.py` | Add `build_flexible_model()` factory |
| Loss / metrics | `src/train/loss.py` | Guard loops over `surf_vars` / `atmos_vars` for emptiness |
| Training | `src/train/aurora_train.py` | Pass model choice flag through; no structural change needed |
| Config YAML | `configs/glorys_config.yaml`, `configs/era5_glorys_config.yaml` | Document how to leave a list empty |

---

## Step-by-Step Implementation

### Step 1 – Config: allow empty variable lists

**File**: `configs/xarray_config.py`

The `XarrayConfig` dataclass already stores both lists. No type change is needed
because an empty tuple `()` is already valid. Add a post-init validator so that at
least one list is non-empty and, crucially, downstream code doesn't have to guess
what is valid:

```python
from dataclasses import dataclass, field
from typing import Tuple, Optional, List

@dataclass
class XarrayConfig:
    var_2d_names: Tuple[str, ...] = ()   # empty = 2D branch disabled
    var_3d_names: Tuple[str, ...] = ()   # empty = 3D branch disabled
    static_names: Tuple[str, ...] = ("sea_mask",)
    # ... rest unchanged ...

    def __post_init__(self):
        if not self.var_2d_names and not self.var_3d_names:
            raise ValueError("At least one of var_2d_names or var_3d_names must be non-empty.")
```

The YAML configs just set the relevant list to `[]`:

```yaml
# 2D-only example (glorys_surface_config.yaml)
xarray:
  var_2d_names: ['zos', 'mlotst', 'bottomT', 'sithick', 'siconc', 'usi', 'vsi']
  var_3d_names: []          # empty disables 3D branch
  static_names: ['ocean_mask_2d']
```

---

### Step 2 – Dataset: guard 2D/3D slicing

**File**: `src/data/dataset.py`

In `XarrayNextStep.__getitem__` (around line 417), the comprehensions that build
`var_2d_in` and `var_3d_in` already iterate over `self.var_2d_names` / `self.var_3d_names`.
If those tuples are empty the comprehensions naturally produce `{}` – **no logic change
needed here**.

The only fragile spot is the normalisation block, which has the same structure. Check:

```python
if self.normalise_inputs:
    for k, x in var_2d_in.items():   # safe: empty dict → zero iterations
        ...
    for k, x in var_3d_in.items():   # safe: empty dict → zero iterations
        ...
```

`load_external_stats_from_summary` iterates `cfg.var_3d_names` to fetch per-level
arrays. If 3D names are empty this is a no-op, **but** it currently calls
`summary_ds[level_name].values` unconditionally at the top to determine `num_levels`.
That line must be guarded:

```python
def load_external_stats_from_summary(cfg, summary_ds):
    level_name = _find_dim(summary_ds, cfg.level_dim_candidates)
    # Only resolve level array when 3D vars are actually present
    if cfg.var_3d_names:
        levels = summary_ds[level_name].values
        num_levels = len(levels)

    external_stats_2d = {}
    external_stats_3d = {}

    for var in cfg.var_2d_names:
        # unchanged ...

    for var in cfg.var_3d_names:
        # unchanged, but now only reached when list is non-empty
        m = summary_ds[f"{var}_mean"].values  # shape (num_levels,)
        s = summary_ds[f"{var}_std"].values
        external_stats_3d[var] = {"mean": m, "std": s}

    return external_stats_2d, external_stats_3d
```

Apply the same empty-guard pattern in `glorys_dataset.py` and
`era5_glorys_dataset.py` wherever they iterate `var_3d_names` or `var_2d_names`.

---

### Step 3 – Collation: handle empty variable dicts

**File**: `src/data/loaders.py`

`collate_xarray_aurora` builds an Aurora `Batch` object. Aurora's `Batch` is a
dataclass that accepts empty dicts for `surf_vars` / `atmos_vars`, so the stacking
logic is the only concern.

In `stack_side`, `stack_var_dict([d["var_2ds"] for d in side_dicts])` calls
`torch.cat` for each key. If every sample's `var_2ds` is `{}`, the result is `{}` –
which is fine. Verify that `stack_var_dict` (wherever it is defined) does not crash
on an empty list of dicts. If it does, add a short-circuit:

```python
def stack_var_dict(list_of_dicts):
    if not list_of_dicts or not list_of_dicts[0]:
        return {}
    return {k: torch.cat([d[k] for d in list_of_dicts], dim=0) for k in list_of_dicts[0]}
```

The `Metadata` object requires `atmos_levels`. When 3D vars are absent, pass an
empty tuple:

```python
levels = tuple(side_dicts[0]["metadata"]["levels"]) if cfg_has_3d else ()
```

Because `collate_xarray_aurora` does not currently receive the config, the cleaner
fix is to derive it from the data itself:

```python
levels = tuple(side_dicts[0]["metadata"].get("levels", ()))
```

and ensure the dataset sets `metadata["levels"] = ()` when `var_3d_names` is empty.

---

### Step 4 – New model: `FlexibleOceanModel`

**File**: `src/models/flexible_model.py` *(new file)*

This is the core of the plan. The model is a U-Net-style encoder–decoder that
processes whichever variable types are present. It does **not** inherit from Aurora.

#### Architecture overview

```
Input:
  surf_vars  (B, T, H, W) × N_2d   ← stacked along channel dim → (B, T*N_2d, H, W)
  atmos_vars (B, T, L, H, W) × N_3d ← collapsed L into channels → (B, T*N_3d*L, H, W)
  static_vars: broadcast to (B, N_s, H, W)

  → concat all present branches along channel dim
  → shared 2-D convolutional backbone (e.g. U-Net or simple ResNet)
  → split output channels back into surf / atmos predictions
```

The key design choices:
- **All spatial processing is 2D** (height × width). Depth levels in 3D vars are
  folded into the channel dimension before the backbone. This makes the backbone
  agnostic to whether 3D vars exist.
- **Separate input projection layers** for 2D and 3D branches so that either can be
  disabled without touching the backbone.
- **Separate output projection layers** per branch.

#### Class skeleton

```python
# src/models/flexible_model.py

import torch
import torch.nn as nn
from aurora import Batch  # reuse Aurora's Batch/Metadata data containers

class FlexibleOceanModel(nn.Module):
    """
    Convolutional ocean forecasting model that works with:
      - 2D-only inputs  (surf_vars non-empty, atmos_vars empty)
      - 3D-only inputs  (atmos_vars non-empty, surf_vars empty)
      - Mixed 2D+3D inputs (both non-empty)

    All spatial computation is 2-D.  3-D variables have their depth
    levels folded into the channel dimension.
    """

    def __init__(
        self,
        surf_vars: tuple[str, ...],      # names of 2D input/output variables
        atmos_vars: tuple[str, ...],     # names of 3D input/output variables
        static_vars: tuple[str, ...],
        history: int,                    # number of input time steps T
        num_levels: int,                 # number of depth levels L (ignored when atmos_vars=())
        hidden_channels: int = 256,
        num_backbone_blocks: int = 6,
    ):
        super().__init__()
        self.surf_vars   = surf_vars
        self.atmos_vars  = atmos_vars
        self.static_vars = static_vars
        self.history     = history
        self.num_levels  = num_levels if atmos_vars else 0

        # --- input channel counts ---
        c_surf   = len(surf_vars)  * history          # (N_2d * T) channels
        c_atmos  = len(atmos_vars) * history * max(num_levels, 1)  # (N_3d * T * L)
        c_static = len(static_vars)
        c_in     = c_surf + c_atmos + c_static        # total input channels

        # --- input projections (one per branch, so each can be zero-width) ---
        self.proj_surf   = nn.Conv2d(c_surf,   hidden_channels, 1) if surf_vars   else None
        self.proj_atmos  = nn.Conv2d(c_atmos,  hidden_channels, 1) if atmos_vars  else None
        self.proj_static = nn.Conv2d(c_static, hidden_channels, 1) if static_vars else None

        # merge: sum of present branch projections → single latent stream
        # backbone sees exactly `hidden_channels` regardless of which branches exist
        self.backbone = self._build_backbone(hidden_channels, num_backbone_blocks)

        # --- output projections ---
        self.out_surf  = nn.Conv2d(hidden_channels, len(surf_vars),               1) if surf_vars  else None
        self.out_atmos = nn.Conv2d(hidden_channels, len(atmos_vars) * num_levels, 1) if atmos_vars else None

    # -----------------------------------------------------------------
    @staticmethod
    def _build_backbone(channels: int, num_blocks: int) -> nn.Sequential:
        layers = []
        for _ in range(num_blocks):
            layers += [
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.GroupNorm(8, channels),
                nn.SiLU(),
            ]
        return nn.Sequential(*layers)

    # -----------------------------------------------------------------
    def _pack_surf(self, surf_vars: dict[str, torch.Tensor]) -> torch.Tensor:
        """Stack 2D vars: list of (B, T, H, W) → (B, T*N_2d, H, W)."""
        tensors = [surf_vars[k] for k in self.surf_vars]  # preserve order
        # each tensor: (B, T, H, W) → flatten T into channel
        return torch.cat([t.flatten(1, 1) for t in tensors], dim=1)
        # shape: (B, N_2d*T, H, W)

    def _pack_atmos(self, atmos_vars: dict[str, torch.Tensor]) -> torch.Tensor:
        """Stack 3D vars: list of (B, T, L, H, W) → (B, T*L*N_3d, H, W)."""
        tensors = [atmos_vars[k] for k in self.atmos_vars]
        # each: (B, T, L, H, W) → (B, T*L, H, W)
        return torch.cat([t.flatten(1, 2) for t in tensors], dim=1)

    def _pack_static(self, static_vars: dict[str, torch.Tensor]) -> torch.Tensor:
        """Stack static fields: (H, W) each → (B, N_s, H, W) (broadcast B)."""
        B = next(iter(static_vars.values())).shape[0] if static_vars else 1
        tensors = [static_vars[k].unsqueeze(0).expand(B, 1, -1, -1) for k in self.static_vars]
        return torch.cat(tensors, dim=1)

    # -----------------------------------------------------------------
    def forward(self, batch: "Batch") -> "Batch":
        latent = None

        if self.proj_surf and batch.surf_vars:
            x = self._pack_surf(batch.surf_vars)    # (B, C_surf, H, W)
            latent = self.proj_surf(x)

        if self.proj_atmos and batch.atmos_vars:
            x = self._pack_atmos(batch.atmos_vars)  # (B, C_atmos, H, W)
            contrib = self.proj_atmos(x)
            latent = contrib if latent is None else latent + contrib

        if self.proj_static and batch.static_vars:
            x = self._pack_static(batch.static_vars)
            contrib = self.proj_static(x)
            latent = contrib if latent is None else latent + contrib

        latent = self.backbone(latent)              # (B, hidden, H, W)

        # --- decode back to variable dicts ---
        out_surf  = {}
        out_atmos = {}

        if self.out_surf:
            raw = self.out_surf(latent)             # (B, N_2d, H, W)
            for i, name in enumerate(self.surf_vars):
                out_surf[name] = raw[:, i:i+1, :, :].unsqueeze(1)  # (B, 1, H, W)

        if self.out_atmos:
            raw = self.out_atmos(latent)            # (B, N_3d*L, H, W)
            L = self.num_levels
            for i, name in enumerate(self.atmos_vars):
                chunk = raw[:, i*L:(i+1)*L, :, :]  # (B, L, H, W)
                out_atmos[name] = chunk.unsqueeze(1)  # (B, 1, L, H, W)

        return Batch(
            surf_vars=out_surf,
            atmos_vars=out_atmos,
            static_vars=batch.static_vars,
            metadata=batch.metadata,
        )
```

---

### Step 5 – Model factory

**File**: `src/models/aurora_wrappers.py`

Add a new factory function alongside `build_aurora_model`:

```python
from src.models.flexible_model import FlexibleOceanModel

def build_flexible_model(xcfg, model_cfg) -> FlexibleOceanModel:
    """
    Build FlexibleOceanModel from config.  Works when either
    xcfg.var_2d_names or xcfg.var_3d_names is empty.
    """
    return FlexibleOceanModel(
        surf_vars=xcfg.var_2d_names,
        atmos_vars=xcfg.var_3d_names,
        static_vars=xcfg.static_names,
        history=xcfg.history,
        num_levels=getattr(xcfg, "level_num", 50),
        hidden_channels=model_cfg.get("hidden_channels", 256),
        num_backbone_blocks=model_cfg.get("num_backbone_blocks", 6),
    )
```

In `scripts/launch_train.py` (or wherever `build_aurora_model` is called), add a
`use_flexible_model` flag (e.g. from a YAML key `model.type: flexible`) and dispatch:

```python
if model_cfg.get("type", "aurora") == "flexible":
    model = build_flexible_model(xcfg, model_cfg)
else:
    model = build_aurora_model(xcfg, model_cfg, use_small_model=...)
```

---

### Step 6 – Loss and metrics: guard empty variable dicts

**File**: `src/train/loss.py`

The loops in `next_step_loss` and `next_step_metrics` already iterate over
`pred.surf_vars.items()` and `pred.atmos_vars.items()`. If a dict is empty, the
loop body never runs. **No changes strictly needed** here.

However, the loss currently sums raw MSE values across all variables. When a branch
is absent, the sum is simply smaller. Verify this is intentional and doesn't cause
division-by-zero in any normalisation downstream. If you normalise by the number of
active variables, guard:

```python
n_surf  = len([k for k in pred.surf_vars  if k not in exclude_vars])
n_atmos = len([k for k in pred.atmos_vars if k not in exclude_vars])
n_total = n_surf + n_atmos
if n_total == 0:
    raise ValueError("No active variables in loss computation.")
loss = loss / n_total   # only if you want per-variable-average loss
```

---

### Step 7 – Training loop: no structural change needed

**File**: `src/train/aurora_train.py`

The training loop calls `model(inp_batch)` and then `next_step_loss(pred, tgt)`.
Both the new model and the loss function produce and consume standard `Batch` objects
with empty `surf_vars` or `atmos_vars` dicts when those branches are absent.

The only thing to verify is that any code that calls `.surf_vars` or `.atmos_vars`
for logging / checkpointing does so via `dict.items()` rather than assuming specific
keys exist. A quick grep for `pred.surf_vars[` or `batch.atmos_vars[` should reveal
any hard-coded key access.

---

## Testing Checklist

After implementation, run the following scenarios:

1. **2D-only config** (`var_3d_names: []`):
   - `XarrayConfig.__post_init__` does not raise.
   - `XarrayNextStep.__getitem__` returns `var_3ds={}`.
   - `collate_xarray_aurora` produces `Batch(atmos_vars={}, ...)`.
   - `FlexibleOceanModel.forward` runs without error; output `atmos_vars == {}`.
   - Loss computation completes without NaN.

2. **3D-only config** (`var_2d_names: []`):
   - Same checks with surf branches swapped.

3. **Mixed config** (both non-empty):
   - Behaviour identical to original Aurora path (modulo model architecture).
   - Loss value is sum over both branches.

4. **Unit test for `FlexibleOceanModel`**:
   - Instantiate with only surf vars, only atmos vars, and both.
   - Pass a synthetic `Batch` through `.forward()`.
   - Check output shapes match expected `(B, 1, H, W)` and `(B, 1, L, H, W)`.

---

## File Checklist

```
configs/xarray_config.py            – add __post_init__ validator
configs/glorys_config.yaml          – document [] syntax
configs/era5_glorys_config.yaml     – document [] syntax
src/data/dataset.py                 – guard level_name resolution in stats loader
src/data/glorys_dataset.py          – guard 3D/2D iteration loops
src/data/era5_glorys_dataset.py     – guard 3D/2D iteration loops
src/data/loaders.py                 – guard stack_var_dict; default levels to ()
src/models/flexible_model.py        – NEW: FlexibleOceanModel class
src/models/aurora_wrappers.py       – add build_flexible_model() factory
src/train/loss.py                   – verify no crash on empty dicts; optional norm
src/train/aurora_train.py           – dispatch to flexible model when configured
scripts/launch_train.py             – add model.type: flexible flag
```
