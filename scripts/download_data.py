"""
Step 1: download the Hotel Booking Demand data from Kaggle and save it as csv in data/raw

Usage: uv run python scripts/download_data.py --config config.yml
"""

# import libraries/packages
import shutil
from pathlib import Path

import click
import kagglehub
import yaml


@click.command()
@click.option("--config", "config_path", default="config.yml", show_default=True, type=click.Path(exists=True), help="Path to the YAML config file.")
@click.option("--input-path", help="Kaggle dataset ID. [default: data.kaggle_dataset]")
@click.option("--output-path", help="Where to save the raw CSV. [default: data.raw]")
def main(config_path, input_path, output_path):
    # read config file into dictionary object cfg
    cfg = yaml.safe_load(Path(config_path).read_text())
    dataset = input_path or cfg["data"]["kaggle_dataset"]
    output = Path(output_path or cfg["data"]["raw"])

    download_dir = Path(kagglehub.dataset_download(dataset))
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(download_dir / cfg["data"]["file_name"], output)
    click.echo(f"Saved raw data to {output}")

if __name__ == "__main__":
    main()