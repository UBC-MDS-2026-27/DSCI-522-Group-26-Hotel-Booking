"""Step 7: evaluate the fitted model once on the held-out test set.

Usage: uv run python scripts/evaluate_model.py --config config.yml
"""
import pickle
from pathlib import Path

import click
import pandas as pd
import yaml

from src.evaluate import evaluate


@click.command()
@click.option("--config", "config_path", default="config.yml", show_default=True,
              type=click.Path(exists=True), help="Path to the YAML config file.")
@click.option("--input-path", help="Test CSV to read. [default: data.test]")
@click.option("--model-path", help="Pickled model to read. [default: results.model]")
@click.option("--output-path",
              help="CSV of test metrics. [default: results.tables/test_results.csv]")
def main(config_path, input_path, model_path, output_path):
    """Score the baseline and final model on the test set."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    target = cfg["split"]["target"]
    output = Path(output_path or Path(cfg["results"]["tables"]) / "test_results.csv")
    id_types = {col: str for col in cfg["split"]["id_columns"]}
    test = pd.read_csv(input_path or cfg["data"]["test"], dtype=id_types)
    X, y = test.drop(columns=target), test[target]

    # Only unpickle files that this pipeline created
    with Path(model_path or cfg["results"]["model"]).open("rb") as f:
        saved = pickle.load(f)

    name, model, threshold = saved["name"], saved["model"], saved["threshold"]
    results = pd.DataFrame({
        "Dummy (0.5)": evaluate(saved["baseline"], X, y),
        f"{name} (0.5)": evaluate(model, X, y),
        f"{name} ({threshold})": evaluate(model, X, y, threshold),
    }).T.rename_axis("model").round(3)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output)
    click.echo(results.to_string())


if __name__ == "__main__":
    main()