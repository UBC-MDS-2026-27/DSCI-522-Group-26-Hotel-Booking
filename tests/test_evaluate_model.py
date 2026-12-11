"""Check evaluation CSVs against manually calculated booking counts."""

import pickle

import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from scripts.evaluate_model import main


class ProbabilityModel:
    """Return the test fixture's known probabilities without training."""

    def predict_proba(self, X):
        probabilities = X["probability"].to_numpy()
        return np.column_stack([1 - probabilities, probabilities])


@pytest.fixture
def evaluation_files(tmp_path):
    """Provide a model, test data and config isolated from project outputs."""
    test_path = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "probability": [0.1, 0.4, 0.45, 0.9],
            "is_canceled": [0, 0, 1, 1],
        }
    ).to_csv(test_path, index=False)
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as stream:
        pickle.dump(
            {
                "name": "Known probabilities",
                "model": ProbabilityModel(),
                "baseline": ProbabilityModel(),
                "threshold": 0.35,
            },
            stream,
        )
    tables = tmp_path / "tables"
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data": {"test": str(test_path)},
                "results": {"model": str(model_path), "tables": str(tables)},
                "split": {"target": "is_canceled", "id_columns": []},
            }
        )
    )
    return config_path, test_path, model_path, tables


def test_confusion_counts_match_manual_calculation(evaluation_files):
    config_path, _, _, tables = evaluation_files
    result = CliRunner().invoke(main, ["--config", str(config_path)])
    assert result.exit_code == 0, result.output

    counts = pd.read_csv(tables / "confusion_matrices.csv")
    expected = pd.DataFrame(
        {
            "threshold": [0.35, 0.50],
            "true_negatives": [1, 2],
            "false_positives": [1, 0],
            "false_negatives": [0, 1],
            "true_positives": [2, 1],
        }
    )
    pd.testing.assert_frame_equal(counts, expected)
    assert counts.drop(columns="threshold").sum(axis=1).tolist() == [4, 4]
    assert (tables / "test_results.csv").is_file()


def test_custom_output_saves_counts_alongside_metrics(evaluation_files, tmp_path):
    config_path, _, _, tables = evaluation_files
    output = tmp_path / "custom" / "metrics.csv"
    result = CliRunner().invoke(
        main,
        [
            "--config",
            str(config_path),
            "--output-path",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.is_file()
    assert (output.parent / "confusion_matrices.csv").is_file()
    assert not tables.exists()


def test_threshold_equality_counts_as_positive(evaluation_files):
    config_path, test_path, _, tables = evaluation_files
    pd.DataFrame(
        {
            "probability": [0.1, 0.35, 0.50, 0.9],
            "is_canceled": [0, 0, 1, 1],
        }
    ).to_csv(test_path, index=False)
    result = CliRunner().invoke(main, ["--config", str(config_path)])
    assert result.exit_code == 0, result.output
    counts = pd.read_csv(tables / "confusion_matrices.csv")
    assert counts["false_positives"].tolist() == [1, 0]
    assert counts["true_positives"].tolist() == [2, 2]


def test_missing_model_does_not_write_outputs(evaluation_files):
    config_path, _, model_path, tables = evaluation_files
    model_path.unlink()
    result = CliRunner().invoke(main, ["--config", str(config_path)])
    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
    assert not tables.exists()
