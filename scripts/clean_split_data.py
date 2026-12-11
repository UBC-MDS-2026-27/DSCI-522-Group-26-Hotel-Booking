"""Step 3: clean raw data, then make a stratified train/test split and save the train, test splits in data/processed

Usage: uv run python scripts/clean_split_data.py --config config.yml
"""
from pathlib import Path

import click
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


@click.command()
@click.option("--config", "config_path", default="config.yml", show_default=True,
              type=click.Path(exists=True), help="Path to the YAML config file.")
@click.option("--input-path", help="Raw CSV to read. [default: data.raw]")
@click.option("--train-output", help="Training CSV to write. [default: data.train]")
@click.option("--test-output", help="Test CSV to write. [default: data.test]")
@click.option("--seed", type=int, help="Random seed for the split. [default: seed]")
def main(config_path, input_path, train_output, test_output, seed):
    """Clean, validate and split the data."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    split = cfg["split"]
    target = split["target"]
    seed = cfg["seed"] if seed is None else seed
    train_output = Path(train_output or cfg["data"]["train"])
    test_output = Path(test_output or cfg["data"]["test"])

    df = pd.read_csv(input_path or cfg["data"]["raw"])

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count:
        df = df.drop_duplicates()
        click.echo(
            f"Removed {duplicate_count:,} duplicate observations before splitting."
        )

    # Clean
    df = df.drop(columns=split["drop_columns"])
    for col in split["id_columns"]:
        df[col] = df[col].fillna(-1).astype(int).astype(str)

    # Split
    train, test = train_test_split(
        df, test_size=split["test_size"], stratify=df[target], random_state=seed
    )
    for data, path in [(train, train_output), (test, test_output)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False)
        click.echo(f"Saved {len(data):,} rows to {path}")


if __name__ == "__main__":
    main()
