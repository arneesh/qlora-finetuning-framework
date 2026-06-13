"""SFTTrainer orchestration."""

from __future__ import annotations

import logging

from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from qlora_finetune.config import FinetuneConfig
from qlora_finetune.data import build_formatting_func, load_datasets
from qlora_finetune.model import build_lora_config, load_model, load_tokenizer, use_bf16
from qlora_finetune.tracking import finish_wandb, init_wandb, setup_auth

logger = logging.getLogger(__name__)


def build_sft_config(config: FinetuneConfig) -> SFTConfig:
    training = config.training
    bf16 = use_bf16()
    eval_steps = training.eval_steps or training.save_steps

    return SFTConfig(
        output_dir=config.output_dir,
        num_train_epochs=training.epochs,
        per_device_train_batch_size=training.batch_size,
        per_device_eval_batch_size=training.eval_batch_size,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        optim=training.optimizer,
        save_steps=training.save_steps,
        save_total_limit=training.save_total_limit,
        logging_steps=training.logging_steps,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        fp16=not bf16,
        bf16=bf16,
        max_grad_norm=training.max_grad_norm,
        max_steps=training.max_steps,
        warmup_ratio=training.warmup_ratio,
        group_by_length=training.group_by_length,
        lr_scheduler_type=training.lr_scheduler_type,
        report_to="wandb" if config.wandb.enabled else None,
        run_name=config.run_name,
        max_length=training.max_sequence_length,
        packing=training.packing,
        save_strategy=training.save_strategy,
        hub_strategy=config.hub.hub_strategy if config.hub.push_to_hub else "end",
        push_to_hub=config.hub.push_to_hub,
        hub_model_id=config.hub_model_id,
        hub_private_repo=config.hub.private,
        eval_strategy=training.eval_strategy if training.eval_strategy != "no" else "no",
        eval_steps=eval_steps if training.eval_strategy == "steps" else None,
    )


def train(config: FinetuneConfig) -> SFTTrainer:
    """Run the full QLoRA fine-tuning pipeline."""
    set_seed(config.project.seed)
    setup_auth(config)

    train_data, val_data, _ = load_datasets(config)
    tokenizer = load_tokenizer(config)
    model = load_model(config)
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    formatting_func = build_formatting_func(config, tokenizer=tokenizer)
    lora_config = build_lora_config(config)
    sft_config = build_sft_config(config)

    init_wandb(config)

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        peft_config=lora_config,
        args=sft_config,
        processing_class=tokenizer,
        formatting_func=formatting_func,
    )

    logger.info("Starting training — output: %s", config.output_dir)
    trainer.train()

    if config.hub.push_to_hub and config.hub_model_id:
        trainer.model.push_to_hub(config.hub_model_id, private=config.hub.private)
        logger.info("Pushed model to hub: %s", config.hub_model_id)

    finish_wandb(config)
    logger.info("Training complete — artifacts saved to %s", config.output_dir)
    return trainer
