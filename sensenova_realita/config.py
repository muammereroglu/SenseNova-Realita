from __future__ import annotations

from pathlib import Path
from typing import Literal

from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ModelConfig(StrictModel):
    repo_path: str | Path
    revision: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{40}$")
    dtype: Literal["bf16", "fp16"] = "bf16"
    offload: Literal["none", "model", "sequential"] = "none"


class InputConfig(StrictModel):
    manifests: list[Path]
    audio_sample_rate: Literal[32000] = 32000
    reference_resize_mode: Literal["match"] = "match"

    @field_validator("manifests")
    @classmethod
    def require_manifest(cls, value: list[Path]) -> list[Path]:
        if not value:
            raise ValueError("input.manifests must contain at least one path")
        return value


class AttentionConfig(StrictModel):
    backend: Literal["auto", "fa3", "fa4", "sdpa"] = "auto"
    chunk_size: Literal[5] = 5
    sink_chunk_num: Literal[1] = 1
    latest_chunk_num: Literal[2] = 2
    audio_latest_chunk_num: int = Field(default=7, ge=latest_chunk_num, strict=True)
    media_rope_max_chunk_offset: Literal[7] = 7
    sink_text_condition: Literal[True] = True
    sink_ref_condition: Literal[True] = True
    motion_prompt_origin: Literal[20480] = 20480
    media_origin: Literal[30000] = 30000


class InferenceConfig(StrictModel):
    model: ModelConfig
    input: InputConfig
    attention: AttentionConfig = Field(default_factory=AttentionConfig)
    output_dir: Path = Path("results")
    log_level: str = "INFO"
    sp_size: int = Field(default=4, ge=1, strict=True)
    num_inference_steps: Literal[4] = 4
    seed: int = 42
    video_flow_shift: float = Field(default=5.0, gt=0, allow_inf_nan=False, strict=True)
    audio_flow_shift: float = Field(default=3.0, gt=0, allow_inf_nan=False, strict=True)

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        value = value.upper()
        if value not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"unsupported log level: {value}")
        return value

    @classmethod
    def load(cls, path: str | Path) -> "InferenceConfig":
        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"configuration not found: {config_path}")
        raw = OmegaConf.to_container(
            OmegaConf.load(config_path), resolve=True, throw_on_missing=True
        )
        return cls.model_validate(raw)
