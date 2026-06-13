"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest

from qlora_finetune.config import DataFormat, FinetuneConfig, load_config
from qlora_finetune.data import build_formatting_func

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.mark.parametrize(
    "config_path",
    [
        EXAMPLES / "price_prediction" / "config.yaml",
        EXAMPLES / "sentiment_analysis" / "config.yaml",
        EXAMPLES / "instruction_following" / "config.yaml",
        EXAMPLES / "local_jsonl" / "config.yaml",
    ],
)
def test_example_configs_load(config_path: Path) -> None:
    config = load_config(config_path)
    assert config.model.base_model
    assert config.output_dir


def test_lite_preset_applied() -> None:
    config = load_config(EXAMPLES / "price_prediction" / "config.yaml")
    assert config.lite.enabled
    assert config.training.epochs == config.lite.epochs
    assert config.lora.r == config.lite.lora_r


def test_hub_model_id_requires_user() -> None:
    config = load_config(EXAMPLES / "price_prediction" / "config.yaml")
    assert config.hub.push_to_hub
    assert config.hub_model_id == f"your-hf-username/price-prediction-{config.run_name}"


def test_prompt_completion_formatting() -> None:
    config = FinetuneConfig.model_validate(
        {
            "model": {"base_model": "test-model"},
            "data": {
                "dataset_name": "dummy",
                "format": "prompt_completion",
                "prompt_field": "prompt",
                "completion_field": "completion",
            },
        }
    )
    fmt = build_formatting_func(config)
    row = {"prompt": "Hello ", "completion": "World"}
    assert fmt(row) == "Hello World"


def test_instruction_formatting_without_chat_template() -> None:
    config = FinetuneConfig.model_validate(
        {
            "model": {"base_model": "test-model"},
            "data": {
                "dataset_name": "dummy",
                "format": "instruction",
                "instruction_field": "instruction",
                "input_field": "input",
                "response_field": "output",
                "chat_template": False,
            },
        }
    )
    fmt = build_formatting_func(config)
    row = {
        "instruction": "Do something",
        "input": "with this",
        "output": "done",
    }
    text = fmt(row)
    assert "### Instruction:" in text
    assert "### Response:" in text
    assert "done" in text


def test_missing_dataset_name_raises() -> None:
    with pytest.raises(ValueError, match="dataset_name"):
        FinetuneConfig.model_validate(
            {
                "model": {"base_model": "test-model"},
                "data": {"source": "huggingface"},
            }
        )
