from __future__ import annotations

import contextlib
import dataclasses
from dataclasses import dataclass

import torch
from torch import nn

from src.models.oasis import Batch


@dataclass
class RegionalPrediction:
    predictions: torch.Tensor
    task_name: str
    target_variable: str


@dataclass
class MultiRegionalPrediction:
    predictions: dict[str, torch.Tensor]


class RegionalCrossAttentionHead(nn.Module):
    def __init__(self, embed_dim: int, num_leads: int, target_height: int, target_width: int, dropout: float = 0.0):
        super().__init__()
        self.num_leads = num_leads
        self.target_height = target_height
        self.target_width = target_width
        self.target_size = target_height * target_width

        self.lead_queries = nn.Parameter(torch.randn(num_leads, embed_dim))
        self.target_queries = nn.Parameter(torch.randn(self.target_size, embed_dim))
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.output_projection = nn.Linear(embed_dim, 1)

    def forward(self, hidden_tokens: torch.Tensor) -> torch.Tensor:
        batch_size, _, embed_dim = hidden_tokens.shape
        lead_queries = self.lead_queries[:, None, :].expand(self.num_leads, self.target_size, embed_dim)
        target_queries = self.target_queries[None, :, :].expand(self.num_leads, self.target_size, embed_dim)
        queries = (lead_queries + target_queries).reshape(self.num_leads * self.target_size, embed_dim)
        queries = queries.unsqueeze(0).expand(batch_size, -1, -1)
        attended, _ = self.cross_attention(queries, hidden_tokens, hidden_tokens, need_weights=False)
        attended = self.norm(attended)
        outputs = self.output_projection(attended)
        outputs = outputs.view(batch_size, self.num_leads, 1, self.target_height, self.target_width)
        return outputs


class RegionalFineTuningModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: RegionalCrossAttentionHead, task_name: str, target_variable: str):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.task_name = task_name
        self.target_variable = target_variable

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    def forward(self, batch) -> RegionalPrediction:
        tokens = self.backbone.encode_tokens(batch["inputs"])
        predictions = self.head(tokens)
        return RegionalPrediction(
            predictions=predictions,
            task_name=self.task_name,
            target_variable=self.target_variable,
        )


class MultiRegionalFineTuningModel(nn.Module):
    """A three-head downstream model with independently parameterised attention heads."""

    REQUIRED_HEAD_NAMES = (
        "nino34_sst",
        "north_america_psl",
        "north_america_pr",
    )

    def __init__(self, backbone: nn.Module, heads: dict[str, RegionalCrossAttentionHead]):
        super().__init__()
        missing = [name for name in self.REQUIRED_HEAD_NAMES if name not in heads]
        extras = [name for name in heads if name not in self.REQUIRED_HEAD_NAMES]
        if missing:
            raise ValueError(f"Missing required downstream head(s): {missing}")
        if extras:
            raise ValueError(f"Unsupported downstream head name(s): {extras}")

        self.backbone = backbone
        self.heads = nn.ModuleDict({name: heads[name] for name in self.REQUIRED_HEAD_NAMES})

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    def forward(self, batch) -> MultiRegionalPrediction:
        tokens = self.backbone.encode_tokens(batch["inputs"])
        outputs = {name: head(tokens) for name, head in self.heads.items()}
        return MultiRegionalPrediction(predictions=outputs)


class OASISBackboneAdapter(nn.Module):
    def __init__(self, oasis_model: nn.Module):
        super().__init__()
        self.oasis_model = oasis_model

    def forward(self, batch: Batch) -> torch.Tensor:
        return self.encode_tokens(batch)

    def encode_tokens(self, batch: Batch) -> torch.Tensor:
        model = self.oasis_model
        batch = model.batch_transform_hook(batch)

        parameter = next(model.parameters())
        batch = batch.type(parameter.dtype)
        batch = batch.normalise(surf_stats=model.surf_stats)
        batch = batch.crop(patch_size=model.patch_size)
        batch = batch.to(parameter.device)

        if batch.metadata.packed_3d_pre_normalised:
            batch.validate_packed_inputs()

        height, width = batch.spatial_shape
        patch_res = (
            model.encoder.latent_levels,
            height // model.encoder.patch_size,
            width // model.encoder.patch_size,
        )

        present = batch.surf_vars or batch.atmos_vars
        if not present:
            raise ValueError("Batch has neither surface nor atmospheric variables.")

        batch_size, history = next(iter(present.values())).shape[:2]
        batch = dataclasses.replace(
            batch,
            static_vars={
                name: value[None, None].repeat(batch_size, history, *([1] * value.dim()))
                for name, value in batch.static_vars.items()
            },
        )

        transformed_batch = batch
        if model.positive_surf_vars:
            transformed_batch = dataclasses.replace(
                transformed_batch,
                surf_vars={
                    name: value.clamp(min=0) if name in model.positive_surf_vars else value
                    for name, value in batch.surf_vars.items()
                },
            )
        if model.positive_atmos_vars:
            transformed_batch = dataclasses.replace(
                transformed_batch,
                atmos_vars={
                    name: value.clamp(min=0) if name in model.positive_atmos_vars else value
                    for name, value in batch.atmos_vars.items()
                },
            )

        transformed_batch = model._pre_encoder_hook(transformed_batch)
        tokens = model.encoder(transformed_batch, lead_time=model.timestep)
        if model.bf16_mode:
            tokens = tokens.to(torch.bfloat16)
        tokens = model.backbone(
            tokens,
            lead_time=model.timestep,
            patch_res=patch_res,
            rollout_step=batch.metadata.rollout_step,
        )
        if model.bf16_mode:
            context = torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            context = contextlib.nullcontext()
        with context:
            return tokens.float() if tokens.dtype != torch.float32 else tokens


def build_regional_finetuning_model(
    oasis_model: nn.Module,
    *,
    task_name: str,
    target_variable: str,
    target_height: int,
    target_width: int,
    num_leads: int,
    dropout: float,
) -> RegionalFineTuningModel:
    embed_dim = infer_oasis_embed_dim(oasis_model)
    head = RegionalCrossAttentionHead(
        embed_dim=embed_dim,
        num_leads=num_leads,
        target_height=target_height,
        target_width=target_width,
        dropout=dropout,
    )
    return RegionalFineTuningModel(
        backbone=OASISBackboneAdapter(oasis_model),
        head=head,
        task_name=task_name,
        target_variable=target_variable,
    )


def infer_oasis_embed_dim(oasis_model: nn.Module) -> int:
    embed_dim = int(getattr(oasis_model.decoder, "embed_dim", 0) or getattr(oasis_model.encoder, "embed_dim", 0))
    if embed_dim <= 0:
        raise ValueError("Could not infer embedding dimension from OASIS model.")
    return embed_dim


def build_three_head_regional_finetuning_model(
    oasis_model: nn.Module,
    *,
    target_shapes: dict[str, tuple[int, int]],
    num_leads: int,
    dropout: float,
) -> MultiRegionalFineTuningModel:
    required = set(MultiRegionalFineTuningModel.REQUIRED_HEAD_NAMES)
    provided = set(target_shapes.keys())
    missing = sorted(required - provided)
    extras = sorted(provided - required)
    if missing:
        raise ValueError(f"Missing target shape(s) for required downstream head(s): {missing}")
    if extras:
        raise ValueError(f"Unsupported target shape key(s): {extras}")

    embed_dim = infer_oasis_embed_dim(oasis_model)
    heads = {
        name: RegionalCrossAttentionHead(
            embed_dim=embed_dim,
            num_leads=num_leads,
            target_height=int(target_shapes[name][0]),
            target_width=int(target_shapes[name][1]),
            dropout=dropout,
        )
        for name in MultiRegionalFineTuningModel.REQUIRED_HEAD_NAMES
    }
    return MultiRegionalFineTuningModel(backbone=OASISBackboneAdapter(oasis_model), heads=heads)
