"""
Model stage configuration utility.

Provides functions to load and apply model configurations for different stages (S, M, L).
"""

from typing import Dict, Any, Literal
import yaml
from pathlib import Path

StageType = Literal["S", "M", "L"]


def get_stage_config(stage: StageType, config_path: str = None) -> Dict[str, Any]:
    """
    Get the model configuration for a specific stage.
    
    Args:
        stage: Stage identifier - "S" (Small), "M" (Medium), or "L" (Large)
        config_path: Path to the config.yaml file. If None, uses default path.
    
    Returns:
        Dictionary with model configuration parameters for the specified stage
    
    Example:
        >>> config = get_stage_config("M")
        >>> print(config["encoder_depths"])
        [4, 8, 4]
    """
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    if stage not in config.get("model_stages", {}):
        raise ValueError(f"Stage '{stage}' not found in config. Available stages: S, M, L")
    
    return config["model_stages"][stage]


def apply_stage_to_config(config: Dict[str, Any], stage: StageType) -> Dict[str, Any]:
    """
    Apply a stage configuration to the aurora_model section of a config dict.
    
    Args:
        config: Full configuration dictionary (e.g., from Hydra)
        stage: Stage identifier - "S" (Small), "M" (Medium), or "L" (Large)
    
    Returns:
        Updated configuration dictionary with stage settings applied
    
    Example:
        >>> from omegaconf import OmegaConf
        >>> cfg = OmegaConf.load("config.yaml")
        >>> cfg = apply_stage_to_config(cfg, "L")
    """
    stage_config = get_stage_config(stage)
    
    # Update aurora_model with stage-specific parameters
    if "aurora_model" not in config:
        config["aurora_model"] = {}
    
    config["aurora_model"].update(stage_config)
    config["aurora_model"]["stage"] = stage
    
    return config


def print_stage_comparison():
    """Print a comparison table of all stage configurations."""
    config_path = Path(__file__).parent / "config.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    stages = config.get("model_stages", {})
    
    print("\n" + "="*80)
    print("Model Stage Comparison: S (Small) | M (Medium) | L (Large)")
    print("="*80)
    
    # Get all keys from all stages
    all_keys = set()
    for stage_config in stages.values():
        all_keys.update(stage_config.keys())
    
    # Print header
    print(f"{'Parameter':<25} | {'S':<20} | {'M':<20} | {'L':<20}")
    print("-" * 80)
    
    # Print each parameter
    for key in sorted(all_keys):
        s_val = str(stages.get("S", {}).get(key, "N/A"))
        m_val = str(stages.get("M", {}).get(key, "N/A"))
        l_val = str(stages.get("L", {}).get(key, "N/A"))
        print(f"{key:<25} | {s_val:<20} | {m_val:<20} | {l_val:<20}")
    
    print("="*80 + "\n")


def get_model_complexity(stage: StageType) -> Dict[str, int]:
    """
    Calculate approximate model complexity metrics for a stage.
    
    Args:
        stage: Stage identifier - "S", "M", or "L"
    
    Returns:
        Dictionary with complexity metrics (total_depth, total_heads, embed_dim)
    """
    config = get_stage_config(stage)
    
    total_encoder_depth = sum(config["encoder_depths"])
    total_decoder_depth = sum(config["decoder_depths"])
    total_encoder_heads = sum(config["encoder_num_heads"])
    total_decoder_heads = sum(config["decoder_num_heads"])
    
    return {
        "stage": stage,
        "total_encoder_depth": total_encoder_depth,
        "total_decoder_depth": total_decoder_depth,
        "total_depth": total_encoder_depth + total_decoder_depth,
        "total_encoder_heads": total_encoder_heads,
        "total_decoder_heads": total_decoder_heads,
        "total_heads": total_encoder_heads + total_decoder_heads,
        "embed_dim": config["embed_dim"],
        "latent_levels": config["latent_levels"],
        "approximate_relative_size": config["embed_dim"] * (total_encoder_depth + total_decoder_depth)
    }


if __name__ == "__main__":
    # Print comparison table
    print_stage_comparison()
    
    # Print complexity metrics
    print("\nModel Complexity Metrics:")
    print("-" * 80)
    for stage in ["S", "M", "L"]:
        metrics = get_model_complexity(stage)
        print(f"\nStage {stage}:")
        for key, value in metrics.items():
            if key != "stage":
                print(f"  {key}: {value}")
