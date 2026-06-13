"""Dataset loading and text formatting for SFT."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from datasets import Dataset, load_dataset

from qlora_finetune.config import DataConfig, DataFormat, DataSource, FinetuneConfig

logger = logging.getLogger(__name__)


def load_datasets(config: FinetuneConfig) -> tuple[Dataset, Dataset | None, Dataset | None]:
    """Load train, validation, and optional test splits."""
    data_cfg = config.data

    if data_cfg.source == DataSource.HUGGINGFACE:
        dataset = load_dataset(
            data_cfg.dataset_name,
            data_cfg.dataset_config,
            trust_remote_code=True,
        )
    else:
        local_path = Path(data_cfg.local_path)
        if not local_path.exists():
            raise FileNotFoundError(f"Local dataset not found: {local_path}")
        dataset = load_dataset(
            "json",
            data_files=str(local_path),
            split="train",
        )
        dataset = {"train": dataset}

    train = dataset[data_cfg.train_split]
    if data_cfg.train_size is not None:
        train = train.select(range(min(data_cfg.train_size, len(train))))

    val: Dataset | None = None
    if data_cfg.val_split and data_cfg.val_split in dataset:
        val = dataset[data_cfg.val_split]
        if data_cfg.val_size is not None:
            val = val.select(range(min(data_cfg.val_size, len(val))))

    test: Dataset | None = None
    if data_cfg.test_split and data_cfg.test_split in dataset:
        test = dataset[data_cfg.test_split]

    logger.info(
        "Loaded datasets — train: %d, val: %s, test: %s",
        len(train),
        len(val) if val else "none",
        len(test) if test else "none",
    )
    return train, val, test


def build_formatting_func(
    config: FinetuneConfig,
    tokenizer=None,
) -> Callable[[dict], str]:
    """Return a function that formats a single dataset row into training text."""
    data_cfg = config.data

    if data_cfg.format == DataFormat.TEXT:
        return lambda row: row[data_cfg.text_field]

    if data_cfg.format == DataFormat.PROMPT_COMPLETION:
        return lambda row: row[data_cfg.prompt_field] + row[data_cfg.completion_field]

    if data_cfg.format == DataFormat.INSTRUCTION:
        def format_instruction(row: dict) -> str:
            instruction = row[data_cfg.instruction_field]
            input_text = row.get(data_cfg.input_field, "")
            response = row[data_cfg.response_field]
            if input_text:
                user_content = f"{instruction}\n\n{input_text}"
            else:
                user_content = instruction
            if tokenizer and data_cfg.chat_template:
                messages = [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": response},
                ]
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            return f"### Instruction:\n{user_content}\n\n### Response:\n{response}"

        return format_instruction

    if data_cfg.format == DataFormat.CHAT:
        def format_chat(row: dict) -> str:
            messages = row[data_cfg.messages_field]
            if tokenizer and data_cfg.chat_template:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            parts = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"### {role}:\n{content}")
            return "\n\n".join(parts)

        return format_chat

    raise ValueError(f"Unsupported data format: {data_cfg.format}")
