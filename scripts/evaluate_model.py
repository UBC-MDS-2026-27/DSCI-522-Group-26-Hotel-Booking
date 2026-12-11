"""Step 7: evaluate the fitted model once on the held-out test set.

Usage: uv run python scripts/evaluate_model.py --config config.yml
"""

import pickle
import sys
from pathlib import Path

import click
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix

# Support both direct CLI use and Makefile execution from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import evaluate


@click.command()
@click.option(
    "--config",
    "config_path",
    default="config.yml",
    show_default=True,
    type=click.Path(exists=True),
    help="Path to the YAML config file.",
)
@click.option("--input-path", help="Test CSV to read. [default: data.test]")
@click.option("--model-path", help="Pickled model to read. [default: results.model]")
@click.option(
    "--output-path",
    help="CSV of test metrics; confusion_matrices.csv is saved alongside it. "
    "[default: results.tables/test_results.csv]",
)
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
    results = (
        pd.DataFrame(
            {
                "Dummy (0.5)": evaluate(saved["baseline"], X, y),
                f"{name} (0.5)": evaluate(model, X, y),
                f"{name} ({threshold})": evaluate(model, X, y, threshold),
            }
        )
        .T.rename_axis("model")
        .round(3)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output)
    click.echo(results.to_string())

    # Describe the same held-out predictions at two prespecified thresholds.
    # This comparison does not tune the model or choose a threshold on test data.
    probabilities = model.predict_proba(X)[:, 1]
    counts = []
    for comparison_threshold in (0.35, 0.50):
        predicted = (probabilities >= comparison_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        counts.append(
            {
                "threshold": comparison_threshold,
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
            }
        )

    confusion_output = output.parent / "confusion_matrices.csv"
    pd.DataFrame(counts).to_csv(confusion_output, index=False)
    click.echo(f"Saved confusion-matrix counts to {confusion_output}")


if __name__ == "__main__":
    main()
