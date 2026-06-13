"""Command-line interface."""

from __future__ import annotations

import logging
from pathlib import Path

import typer
import yaml

from qlora_finetune.config import FinetuneConfig, load_config
from qlora_finetune.trainer import train

app = typer.Typer(
    name="qlora-finetune",
    help="Production-grade QLoRA fine-tuning for causal language models.",
    no_args_is_help=True,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)


@app.command()
def run(
    config: Path = typer.Argument(
        ...,
        help="Path to YAML configuration file",
        exists=True,
        readable=True,
    ),
) -> None:
    """Fine-tune a model using the given configuration."""
    finetune_config = load_config(config)
    train(finetune_config)


@app.command("validate-config")
def validate_config(
    config: Path = typer.Argument(
        ...,
        help="Path to YAML configuration file",
        exists=True,
        readable=True,
    ),
) -> None:
    """Validate a configuration file without starting training."""
    finetune_config = load_config(config)
    typer.echo("Configuration is valid.")
    typer.echo(f"  Project:     {finetune_config.project.name}")
    typer.echo(f"  Base model:  {finetune_config.model.base_model}")
    typer.echo(f"  Dataset:     {finetune_config.data.dataset_name or finetune_config.data.local_path}")
    typer.echo(f"  Output dir:  {finetune_config.output_dir}")
    if finetune_config.hub_model_id:
        typer.echo(f"  Hub model:   {finetune_config.hub_model_id}")


@app.command("print-config")
def print_config(
    config: Path = typer.Argument(
        ...,
        help="Path to YAML configuration file",
        exists=True,
        readable=True,
    ),
) -> None:
    """Print the resolved configuration as YAML."""
    finetune_config = load_config(config)
    resolved = finetune_config.model_dump(mode="json")
    typer.echo(yaml.dump(resolved, default_flow_style=False, sort_keys=False))


if __name__ == "__main__":
    app()
