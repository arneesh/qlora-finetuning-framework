"""Model and tokenizer loading with QLoRA quantization."""

from __future__ import annotations

import logging

import torch
from peft import LoraConfig as PeftLoraConfig
from peft import prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from qlora_finetune.config import FinetuneConfig

logger = logging.getLogger(__name__)


def get_compute_dtype() -> torch.dtype:
    """Pick bf16 on Ampere+ GPUs, otherwise fp16."""
    if not torch.cuda.is_available():
        return torch.float16
    capability = torch.cuda.get_device_capability()
    return torch.bfloat16 if capability[0] >= 8 else torch.float16


def load_tokenizer(config: FinetuneConfig) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.base_model,
        trust_remote_code=config.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def build_quantization_config(config: FinetuneConfig) -> BitsAndBytesConfig:
    compute_dtype = get_compute_dtype()
    model_cfg = config.model

    if model_cfg.quant_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=model_cfg.use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=model_cfg.quant_type,
        )

    return BitsAndBytesConfig(
        load_in_8bit=True,
        bnb_8bit_compute_dtype=compute_dtype,
    )


def load_model(config: FinetuneConfig) -> AutoModelForCausalLM:
    quant_config = build_quantization_config(config)
    model = AutoModelForCausalLM.from_pretrained(
        config.model.base_model,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=config.model.trust_remote_code,
    )
    model = prepare_model_for_kbit_training(model)
    footprint_mb = model.get_memory_footprint() / 1e6
    logger.info("Model loaded — memory footprint: %.1f MB", footprint_mb)
    return model


def build_lora_config(config: FinetuneConfig) -> PeftLoraConfig:
    lora = config.lora
    return PeftLoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        bias=lora.bias,
        task_type=lora.task_type,
        target_modules=lora.target_modules,
    )


def use_bf16() -> bool:
    return get_compute_dtype() == torch.bfloat16
