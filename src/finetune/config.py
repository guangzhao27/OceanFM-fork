from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


_TASK_NAME_ALIASES = {
    "north_america_precipitation": "north_america_pr",
}


@dataclass(frozen=True)
class RegionSpec:
    latitude_min: float
    latitude_max: float
    longitude_min: float
    longitude_max: float
    global_region: bool = False


@dataclass(frozen=True)
class FineTuningTaskConfig:
    name: str
    input_variables: tuple[str, ...]
    target_variables: tuple[str, ...]
    input_region: RegionSpec
    target_region: RegionSpec
    target_mask: str
    output_channels: int
    history: int
    horizon: int

    @property
    def target_variable(self) -> str:
        return self.target_variables[0]


def _to_region_spec(raw_region: DictConfig | dict[str, Any]) -> RegionSpec:
    region = OmegaConf.to_container(raw_region, resolve=True) if isinstance(raw_region, DictConfig) else dict(raw_region)
    if region.get("global", False):
        return RegionSpec(
            latitude_min=-90.0,
            latitude_max=90.0,
            longitude_min=0.0,
            longitude_max=360.0,
            global_region=True,
        )
    return RegionSpec(
        latitude_min=float(region["latitude_min"]),
        latitude_max=float(region["latitude_max"]),
        longitude_min=float(region["longitude_min"]),
        longitude_max=float(region["longitude_max"]),
    )


def _validate_task_config(task: FineTuningTaskConfig) -> None:
    if len(task.target_variables) != 1:
        raise ValueError(
            f"Fine-tuning task '{task.name}' must define exactly one target variable; "
            f"got {list(task.target_variables)}."
        )
    if int(task.output_channels) != 1:
        raise ValueError(
            f"Fine-tuning task '{task.name}' must use output_channels=1; "
            f"got {task.output_channels}."
        )
    if task.target_mask not in {"ocean", "land", "geographic"}:
        raise ValueError(
            f"Fine-tuning task '{task.name}' has unsupported target_mask='{task.target_mask}'."
        )


def load_finetuning_task_config(task_name: str, task_config_dir: str | Path) -> FineTuningTaskConfig:
    canonical_name = _TASK_NAME_ALIASES.get(str(task_name), str(task_name))
    config_path = Path(task_config_dir) / f"{canonical_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Fine-tuning task config not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    raw_task = cfg.task
    task = FineTuningTaskConfig(
        name=str(raw_task.name),
        input_variables=tuple(str(name) for name in raw_task.input_variables),
        target_variables=tuple(str(name) for name in raw_task.target_variables),
        input_region=_to_region_spec(raw_task.input_region),
        target_region=_to_region_spec(raw_task.target_region),
        target_mask=str(raw_task.target_mask),
        output_channels=int(raw_task.output_channels),
        history=int(raw_task.history),
        horizon=int(raw_task.horizon),
    )
    _validate_task_config(task)
    return task