"""WandB and Hugging Face Hub authentication."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from huggingface_hub import login

from qlora_finetune.config import FinetuneConfig

logger = logging.getLogger(__name__)


def setup_auth(config: FinetuneConfig) -> None:
    """Authenticate with Hugging Face and optionally Weights & Biases."""
    load_dotenv()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN is required. Set it in your environment or .env file."
        )
    login(hf_token, add_to_git_credential=True)
    logger.info("Logged in to Hugging Face")

    if config.hub.push_to_hub and config.hub_model_id:
        logger.info("Hub model id: %s", config.hub_model_id)

    if config.wandb.enabled:
        wandb_key = os.environ.get("WANDB_API_KEY")
        if not wandb_key:
            raise EnvironmentError(
                "WANDB_API_KEY is required when wandb.enabled is true."
            )
        os.environ["WANDB_API_KEY"] = wandb_key
        os.environ["WANDB_PROJECT"] = config.wandb.project or config.project.name
        os.environ["WANDB_LOG_MODEL"] = "true" if config.wandb.log_model else "false"
        os.environ["WANDB_WATCH"] = "true" if config.wandb.watch else "false"

        import wandb

        wandb.login()
        logger.info("Logged in to Weights & Biases")


def init_wandb(config: FinetuneConfig) -> None:
    if not config.wandb.enabled:
        return
    import wandb

    wandb.init(
        project=config.wandb.project or config.project.name,
        name=config.run_name,
    )


def finish_wandb(config: FinetuneConfig) -> None:
    if not config.wandb.enabled:
        return
    import wandb

    wandb.finish()
