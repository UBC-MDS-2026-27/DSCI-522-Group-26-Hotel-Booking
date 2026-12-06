"""Step 5: second-stage validation - check the training split (checklist items 9-11).

Runs after clean_split_data.py. Uses the training split only, so the held-out
test set does not influence any data decisions. Covers the target distribution
and anomalous target-feature and feature-feature associations.
Items 1-8 run on the raw data in validate_data_stage_1.py.

Usage: uv run python scripts/validate_split_data.py --config config.yml
"""

from itertools import combinations
from pathlib import Path

import click
import pandas as pd
import pointblank as pb
import yaml
from pandas.api.types import is_numeric_dtype
from scipy.stats.contingency import association


# Item 9: expected share of cancelled bookings.
TARGET_RATE_RANGE = (0.30, 0.45)

# Items 10 and 11: coorelation thresholds for anomalous associations.
TARGET_ASSOCIATION_LIMIT = 0.9
FEATURE_ASSOCIATION_LIMIT = 0.95


def association_strength(x: pd.Series, y: pd.Series) -> float:
    """Absolute Pearson r for two numeric columns, otherwise Cramer's V."""
    if is_numeric_dtype(x) and is_numeric_dtype(y):
        return abs(x.corr(y))
    return association(pd.crosstab(x, y), method="cramer")


@click.command()
@click.option(
    "--config",
    default="config.yml",
    show_default=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the project YAML configuration.",
)
@click.option(
    "--input-path",
    type=click.Path(exists=True, dir_okay=False),
    help="Training CSV path. Defaults to data.train in the configuration.",
)
@click.option(
    "--output-path",
    type=click.Path(dir_okay=False),
    help="CSV report path. Defaults to results/tables/split_validation_results.csv.",
)
def main(config, input_path, output_path):
    """Check the training split before exploratory analysis and modelling."""
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    split = cfg["split"]
    target = split["target"]

    # ID columns were saved as category labels by clean_split_data.py;
    # read them back as text so they are not mistaken for numbers.
    train = pd.read_csv(
        input_path or cfg["data"]["train"],
        dtype=dict.fromkeys(split["id_columns"], "str"),
    )
    feature_columns = [column for column in train if column != target]

    # Item 9: target has the expected class balance.
    rate_low, rate_high = TARGET_RATE_RANGE
    target_rate = train[target].mean()

    target_check = (
        pb.Validate(data=train)
        .col_vals_in_set(columns=target, set=[0, 1])
        .specially(
            expr=lambda data: [
                bool(rate_low <= data[target].mean() <= rate_high)
            ],
            brief="The cancellation rate is within the expected range.",
        )
        .interrogate()
    )

    try:
        target_check.assert_passing()
    except AssertionError as exc:
        raise click.ClickException(
            f"Item 9 failed: {target} must be 0/1 with a rate from "
            f"{rate_low:.0%} to {rate_high:.0%}; observed rate {target_rate:.1%}."
        ) from exc

    click.echo(f"PASS - Item 9: {target} rate {target_rate:.1%}.")

    # Item 10: no feature is suspiciously associated with the target. A very
    # strong association usually means target leakage.
    target_strength = {
        column: association_strength(train[column], train[target])
        for column in feature_columns
    }
    leaky = {
        column: strength
        for column, strength in target_strength.items()
        if strength > TARGET_ASSOCIATION_LIMIT
    }

    target_corr_check = (
        pb.Validate(data=train)
        .specially(
            expr=lambda data: [not leaky],
            brief="No feature is anomalously associated with the target.",
        )
        .interrogate()
    )

    try:
        target_corr_check.assert_passing()
    except AssertionError as exc:
        raise click.ClickException(
            "Item 10 failed (possible target leakage): "
            + "; ".join(f"{column} {value:.2f}" for column, value in leaky.items())
        ) from exc

    strongest = max(target_strength, key=target_strength.get)
    click.echo(
        "PASS - Item 10: no anomalous target associations "
        f"(strongest: {strongest} {target_strength[strongest]:.2f})."
    )

    # Item 11: no two features are too high of a correlation.
    pair_strength = {
        (a, b): association_strength(train[a], train[b])
        for a, b in combinations(feature_columns, 2)
    }
    redundant = {
        pair: strength
        for pair, strength in pair_strength.items()
        if strength > FEATURE_ASSOCIATION_LIMIT
    }

    feature_corr_check = (
        pb.Validate(data=train)
        .specially(
            expr=lambda data: [not redundant],
            brief="No pair of features is anomalously associated.",
        )
        .interrogate()
    )

    try:
        feature_corr_check.assert_passing()
    except AssertionError as exc:
        raise click.ClickException(
            "Item 11 failed (near-duplicate features): "
            + "; ".join(f"{a} vs {b} {value:.2f}" for (a, b), value in redundant.items())
        ) from exc

    strongest_pair = max(pair_strength, key=pair_strength.get)
    click.echo(
        "PASS - Item 11: no anomalous feature associations "
        f"(strongest: {' vs '.join(strongest_pair)} "
        f"{pair_strength[strongest_pair]:.2f})."
    )

    # Save results only after all blocking checks have passed.
    validation_results = pd.DataFrame([
        {
            "item": 9,
            "check": "Target follows expected distribution",
            "status": "PASS",
            "details": (
                f"Training {target} rate {target_rate:.1%}; "
                f"expected {rate_low:.0%} to {rate_high:.0%}."
            ),
        },
        {
            "item": 10,
            "check": "No anomalous target-feature correlations",
            "status": "PASS",
            "details": (
                f"All below {TARGET_ASSOCIATION_LIMIT}; strongest {strongest} "
                f"{target_strength[strongest]:.2f}."
            ),
        },
        {
            "item": 11,
            "check": "No anomalous feature-feature correlations",
            "status": "PASS",
            "details": (
                f"All below {FEATURE_ASSOCIATION_LIMIT}; strongest "
                f"{' vs '.join(strongest_pair)} {pair_strength[strongest_pair]:.2f}."
            ),
        },
    ])

    report_path = (
        Path(output_path)
        if output_path
        else Path(cfg["results"]["tables"]) / "split_validation_results.csv"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    validation_results.to_csv(report_path, index=False)

    click.echo(f"Validation results saved to {report_path}")


if __name__ == "__main__":
    main()
