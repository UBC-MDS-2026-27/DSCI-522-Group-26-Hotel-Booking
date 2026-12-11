"""Tests for removing duplicate source rows before splitting."""

import pandas as pd
import yaml
from click.testing import CliRunner

from scripts.clean_split_data import main


def test_duplicate_rows_are_removed_before_split(tmp_path):
    source = pd.DataFrame(
        {
            "feature": range(10),
            "is_canceled": [0, 1] * 5,
        }
    )
    source = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    input_path = tmp_path / "raw.csv"
    source.to_csv(input_path, index=False)
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    config_path = tmp_path / "config.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "data": {"raw": str(input_path)},
                "split": {
                    "target": "is_canceled",
                    "test_size": 0.2,
                    "drop_columns": [],
                    "id_columns": [],
                },
            }
        )
    )

    result = CliRunner().invoke(
        main,
        [
            "--config",
            str(config_path),
            "--train-output",
            str(train_path),
            "--test-output",
            str(test_path),
        ],
    )

    assert result.exit_code == 0, result.output
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    assert len(train) + len(test) == len(source) - 1
    assert set(train["feature"]).isdisjoint(test["feature"])
    assert "Removed 1 duplicate observations before splitting." in result.output
