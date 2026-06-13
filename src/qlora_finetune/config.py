"""Configuration models and YAML loading."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class DataFormat(str, Enum):
    """How raw dataset rows are turned into training text."""

    PROMPT_COMPLETION = "prompt_completion"
    CHAT = "chat"
    TEXT = "text"
    INSTRUCTION = "instruction"


class DataSource(str, Enum):
    HUGGINGFACE = "huggingface"
    LOCAL = "local"


class ProjectConfig(BaseModel):
    name: str = "qlora-finetune"
    run_name: str | None = None
    output_dir: str | None = None
    seed: int = 42

    def resolved_run_name(self, lite_suffix: bool = False) -> str:
        base = self.run_name or datetime.now().strftime("%Y-%m-%d_%H.%M.%S")
        if lite_suffix:
            base += "-lite"
        return base

    def resolved_output_dir(self, run_name: str) -> str:
        if self.output_dir:
            return self.output_dir
        return f"{self.name}-{run_name}"


class ModelConfig(BaseModel):
    base_model: str
    trust_remote_code: bool = True
    quant_4bit: bool = True
    quant_type: Literal["nf4", "fp4"] = "nf4"
    use_double_quant: bool = True
    load_in_8bit: bool = False


class DataConfig(BaseModel):
    source: DataSource = DataSource.HUGGINGFACE
    dataset_name: str | None = None
    dataset_config: str | None = None
    local_path: str | None = None
    train_split: str = "train"
    val_split: str | None = "val"
    test_split: str | None = "test"
    val_size: int | None = None
    train_size: int | None = None
    format: DataFormat = DataFormat.PROMPT_COMPLETION
    prompt_field: str = "prompt"
    completion_field: str = "completion"
    text_field: str = "text"
    instruction_field: str = "instruction"
    input_field: str = "input"
    response_field: str = "response"
    messages_field: str = "messages"
    chat_template: bool = True

    @model_validator(mode="after")
    def validate_source_fields(self) -> DataConfig:
        if self.source == DataSource.HUGGINGFACE and not self.dataset_name:
            raise ValueError("dataset_name is required when source is 'huggingface'")
        if self.source == DataSource.LOCAL and not self.local_path:
            raise ValueError("local_path is required when source is 'local'")
        return self


class LoraConfig(BaseModel):
    r: int = 32
    alpha: int | None = None
    dropout: float = 0.1
    bias: Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )
    task_type: str = "CAUSAL_LM"

    @field_validator("alpha", mode="before")
    @classmethod
    def default_alpha(cls, v: int | None, info) -> int | None:
        return v

    @model_validator(mode="after")
    def set_alpha_default(self) -> LoraConfig:
        if self.alpha is None:
            self.alpha = self.r * 2
        return self


class TrainingConfig(BaseModel):
    epochs: int = 1
    batch_size: int = 8
    eval_batch_size: int = 1
    max_sequence_length: int = 128
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.001
    warmup_ratio: float = 0.01
    lr_scheduler_type: str = "cosine"
    optimizer: str = "paged_adamw_32bit"
    max_grad_norm: float = 0.3
    max_steps: int = -1
    logging_steps: int = 10
    save_steps: int = 100
    save_total_limit: int = 10
    eval_steps: int | None = None
    eval_strategy: Literal["no", "steps", "epoch"] = "steps"
    save_strategy: Literal["no", "steps", "epoch"] = "steps"
    group_by_length: bool = False
    packing: bool = False

    @field_validator("eval_strategy", "save_strategy", mode="before")
    @classmethod
    def coerce_yaml_bool_literals(cls, v: object) -> object:
        """YAML parses bare `no` as False; normalize back to the string literal."""
        if v is False:
            return "no"
        return v


class HubConfig(BaseModel):
    user: str | None = None
    push_to_hub: bool = False
    private: bool = True
    hub_model_id: str | None = None
    hub_strategy: Literal["end", "every_save", "checkpoint", "all_checkpoints"] = "every_save"

    def resolved_hub_model_id(self, project_name: str, run_name: str) -> str | None:
        if not self.push_to_hub:
            return None
        if self.hub_model_id:
            return self.hub_model_id
        if not self.user:
            raise ValueError("hub.user or hub.hub_model_id is required when push_to_hub is true")
        return f"{self.user}/{project_name}-{run_name}"


class WandbConfig(BaseModel):
    enabled: bool = False
    project: str | None = None
    log_model: bool = False
    watch: bool = False


class LitePreset(BaseModel):
    """Optional preset that overrides hyperparameters for quick local/GPU-lite runs."""

    enabled: bool = False
    epochs: int = 1
    batch_size: int = 32
    lora_r: int = 32
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )
    val_size: int = 500
    logging_steps: int = 5
    save_steps: int = 100


class FinetuneConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    model: ModelConfig
    data: DataConfig
    lora: LoraConfig = Field(default_factory=LoraConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    hub: HubConfig = Field(default_factory=HubConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    lite: LitePreset = Field(default_factory=LitePreset)

    def apply_lite_preset(self) -> FinetuneConfig:
        if not self.lite.enabled:
            return self
        self.training.epochs = self.lite.epochs
        self.training.batch_size = self.lite.batch_size
        self.training.logging_steps = self.lite.logging_steps
        self.training.save_steps = self.lite.save_steps
        self.training.eval_steps = self.lite.save_steps
        self.lora.r = self.lite.lora_r
        self.lora.alpha = self.lite.lora_r * 2
        self.lora.target_modules = self.lite.target_modules
        if self.data.val_size is None:
            self.data.val_size = self.lite.val_size
        return self

    @property
    def run_name(self) -> str:
        return self.project.resolved_run_name(lite_suffix=self.lite.enabled)

    @property
    def output_dir(self) -> str:
        return self.project.resolved_output_dir(self.run_name)

    @property
    def hub_model_id(self) -> str | None:
        return self.hub.resolved_hub_model_id(self.project.name, self.run_name)


def load_config(path: Path | str) -> FinetuneConfig:
    """Load and validate a YAML configuration file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open() as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    config = FinetuneConfig.model_validate(raw)
    return config.apply_lite_preset()
