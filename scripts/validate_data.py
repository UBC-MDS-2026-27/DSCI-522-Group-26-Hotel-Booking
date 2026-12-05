"""
Validate raw or processed hotel booking data against data-quality requirements.

Milestone 3 purpose: check the data file format and apply the 11-item validation
checklist, including schema, missing values, duplicates, categories, target
distribution, and anomalous correlations before the data is used downstream.
"""

"""Validate raw hotel data: checklist items 1, 2 and 5.

The remaining basic checks will be added next.
"""

from itertools import combinations
from pathlib import Path

import click
import pandas as pd
import pointblank as pb
import yaml
from pandas.api.types import is_numeric_dtype
from scipy.stats.contingency import association


# Expected types when reading the original, unmodified CSV.
TEXT_COLUMNS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "assigned_room_type",
    "deposit_type",
    "customer_type",
    "reservation_status",
    "reservation_status_date",
]

FLOAT_COLUMNS = ["children", "agent", "company", "adr"]

INTEGER_COLUMNS = [
    "is_canceled",
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

EXPECTED_TYPES = {
    **dict.fromkeys(TEXT_COLUMNS, "str"),
    **dict.fromkeys(FLOAT_COLUMNS, "float64"),
    **dict.fromkeys(INTEGER_COLUMNS, "int64"),
}

# Item 7: values outside these bounds are impossible or extremely unlikely.
# Bounds are generous enough.
POSSIBLE_RANGES = {
    "lead_time": (0, 1000),                      
    "arrival_date_year": (2015, 2017),           
    "arrival_date_week_number": (1, 53),
    "arrival_date_day_of_month": (1, 31),
    "stays_in_weekend_nights": (0, 20),          
    "stays_in_week_nights": (0, 51),            
    "adults": (0, 56),                         
    "children": (0, 11),                        
    "babies": (0, 11),                          
    "previous_cancellations": (0, 27),         
    "previous_bookings_not_canceled": (0, 73), 
    "booking_changes": (0, 22),                 
    "days_in_waiting_list": (0, 392),          
    "required_car_parking_spaces": (0, 10),      
    "total_of_special_requests": (0, 6)}

# Item 7: a nightly rate outside this range is implausible, reported as a warning 
PLAUSIBLE_ADR = (0, 1000)

# Item 9: expected share of cancelled bookings (source: 37.0%).
TARGET_RATE_RANGE = (0.30, 0.45)

# Items 10 and 11: association strength treated as anomalous. In the source,
# the strongest feature-target association is deposit_type (Cramer's V 0.48)
# and the strongest feature-feature association is arrival_date_month vs
# arrival_date_week_number (V 0.94: week number nearly determines month).
TARGET_ASSOCIATION_LIMIT = 0.9
FEATURE_ASSOCIATION_LIMIT = 0.9


def association_strength(x: pd.Series, y: pd.Series) -> float:
    """Absolute Pearson r for two numeric columns, otherwise Cramer's V."""
    if is_numeric_dtype(x) and is_numeric_dtype(y):
        return abs(x.corr(y))
    return association(pd.crosstab(x, y), method="cramer")


def modelling_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return the raw data as the model sees it: leaky columns dropped and
    ID columns treated as categories (mirrors clean_split_data.py)."""
    split = cfg["split"]
    features = df.drop(columns=split["drop_columns"])
    for column in split["id_columns"]:
        features[column] = features[column].fillna(-1).astype(int).astype(str)
    return features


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
    help="Raw CSV path. Defaults to data.raw in the configuration.",
)
@click.option(
    "--output-path",
    type=click.Path(dir_okay=False),
    help="CSV report path. Defaults to results/tables/basic_validation_results.csv.",
)
def main(config, input_path, output_path):
    """Check the original CSV before cleaning or splitting."""
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    source = Path(input_path or cfg["data"]["raw"])

    # Item 1: correct file format and readable CSV.
    if source.suffix.lower() != ".csv":
        raise click.ClickException("Item 1 failed: input must be a CSV file.")

    try:
        df = pd.read_csv(source, skip_blank_lines=False)
    except (OSError, ValueError, UnicodeError) as exc:
        raise click.ClickException(
            f"Item 1 failed: cannot read the CSV: {exc}"
        ) from exc

    click.echo("PASS - Item 1: CSV file format.")

    # Item 2: all expected columns, without unexpected columns.
    column_check = (
        pb.Validate(data=df)
        .col_exists(columns=list(EXPECTED_TYPES))
        .specially(
            expr=lambda data: [
                set(data.columns) == set(EXPECTED_TYPES)
            ],
            brief="Column names match the original source.",
        )
        .interrogate()
    )

    try:
        column_check.assert_passing()
    except AssertionError as exc:
        raise click.ClickException(
            "Item 2 failed: missing, renamed or unexpected columns."
        ) from exc

    click.echo("PASS - Item 2: column names.")


        # Item 3: no completely empty observations.
    empty_check = (
        pb.Validate(data=df)
        .specially(
            expr=lambda data: [
                len(data) > 0 and not data.isna().all(axis=1).any()
            ],
            brief="The dataset is non-empty and has no entirely empty rows.",
        )
        .interrogate()
    )

    try:
        empty_check.assert_passing()
    except AssertionError as exc:
        raise click.ClickException(
            "Item 3 failed: the dataset is empty or contains entirely empty rows."
        ) from exc

    click.echo("PASS - Item 3: no empty observations.")

    # Item 4: explicit missingness limits for the original source.
    # Existing missingness is approximately:
    # children 0.0034%, country 0.41%, agent 13.69%, company 94.31%.
    # These ceilings allow a small margin; other columns must be complete.
    missing_limits = {
        "children": 0.001,
        "country": 0.01,
        "agent": 0.15,
        "company": 0.96,
    }

    missing_check = (
        pb.Validate(data=df)
        .specially(
            expr=lambda data: [
                all(
                    data[column].isna().mean()
                    <= missing_limits.get(column, 0.0)
                    for column in EXPECTED_TYPES
                )
            ],
            brief="Every column is within its missingness limit.",
        )
        .interrogate()
    )

    try:
        missing_check.assert_passing()
    except AssertionError as exc:
        exceeded = [
            (
                f"{column}: {df[column].isna().mean():.3%} missing "
                f"(limit {missing_limits.get(column, 0.0):.3%})"
            )
            for column in EXPECTED_TYPES
            if df[column].isna().mean() > missing_limits.get(column, 0.0)
        ]
        raise click.ClickException(
            "Item 4 failed: " + "; ".join(exceeded)
        ) from exc

    click.echo("PASS - Item 4: missingness thresholds.")

    # Item 6: detect duplicates, warn and preserve the original observations.
    duplicate_check = (
        pb.Validate(data=df)
        .rows_distinct()
        .interrogate()
    )

    try:
        duplicate_check.assert_passing()
        click.echo("PASS - Item 6: no duplicate observations.")
    except AssertionError:
        duplicate_count = int(df.duplicated().sum())
        click.echo(
            f"WARNING - Item 6: {duplicate_count:,} duplicate observations "
            "after the first occurrence. Rows are preserved.",
            err=True,
        )




    # Item 5: check every column against its expected raw-data type.
    type_check = (
        pb.Validate(data=df)
        .specially(
            expr=lambda data: [
                all(
                    str(data[column].dtype) == expected
                    for column, expected in EXPECTED_TYPES.items()
                )
            ],
            brief="Every raw-data column has its expected type.",
        )
        .interrogate()
    )

    try:
        type_check.assert_passing()
    except AssertionError as exc:
        mismatches = [
            f"{column}: expected {expected}, got {df[column].dtype}"
            for column, expected in EXPECTED_TYPES.items()
            if str(df[column].dtype) != expected
        ]
        raise click.ClickException(
            "Item 5 failed: " + "; ".join(mismatches)
        ) from exc

    click.echo("PASS - Item 5: column data types.")




        # Item 8: fixed category levels from the original source.
    # Do not derive allowed values from the file currently being validated.
    country_levels = """
    ABW AGO AIA ALB AND ARE ARG ARM ASM ATA ATF AUS AUT AZE BDI BEL BEN
    BFA BGD BGR BHR BHS BIH BLR BOL BRA BRB BWA CAF CHE CHL CHN CIV CMR
    CN COL COM CPV CRI CUB CYM CYP CZE DEU DJI DMA DNK DOM DZA ECU EGY
    ESP EST ETH FIN FJI FRA FRO GAB GBR GEO GGY GHA GIB GLP GNB GRC GTM
    GUY HKG HND HRV HUN IDN IMN IND IRL IRN IRQ ISL ISR ITA JAM JEY JOR
    JPN KAZ KEN KHM KIR KNA KOR KWT LAO LBN LBY LCA LIE LKA LTU LUX
    LVA MAC MAR MCO MDG MDV MEX MKD MLI MLT MMR MNE MOZ MRT MUS MWI MYS
    MYT NAM NCL NGA NIC NLD NOR NPL NZL OMN PAK PAN PER PHL PLW POL PRI
    PRT PRY PYF QAT ROU RUS RWA SAU SDN SEN SGP SLE SLV SMR SRB STP
    SUR SVK SVN SWE SYC SYR TGO THA TJK TMP TUN TUR TWN TZA UGA UKR
    UMI URY USA UZB VEN VGB VNM ZAF ZMB ZWE
    """.split()

    allowed_categories = {
        "hotel": ["City Hotel", "Resort Hotel"],
        "arrival_date_month": [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
        "meal": ["BB", "FB", "HB", "SC", "Undefined"],
        "country": country_levels,
        "market_segment": [
            "Aviation", "Complementary", "Corporate", "Direct",
            "Groups", "Offline TA/TO", "Online TA", "Undefined",
        ],
        "distribution_channel": [
            "Corporate", "Direct", "GDS", "TA/TO", "Undefined",
        ],
        "reserved_room_type": list("ABCDEFGHLP"),
        "assigned_room_type": list("ABCDEFGHIKLP"),
        "deposit_type": ["No Deposit", "Non Refund", "Refundable"],
        "customer_type": [
            "Contract", "Group", "Transient", "Transient-Party",
        ],
        "reservation_status": ["Canceled", "Check-Out", "No-Show"],
        "is_canceled": [0, 1],
        "is_repeated_guest": [0, 1],
    }

    for column, allowed in allowed_categories.items():
        category_check = (
            pb.Validate(data=df)
            .col_vals_in_set(
                columns=column,
                set=allowed,
                # Missing values were checked separately in item 4.
                pre=lambda data: data.loc[data[column].notna()],
            )
            .specially(
                expr=lambda data: [
                    bool(data[column].nunique(dropna=True) > 1)
                ],
                brief="The categorical column has multiple observed levels.",
            )
            .interrogate()
        )

        try:
            category_check.assert_passing()
        except AssertionError as exc:
            unexpected = df.loc[
                df[column].notna() & ~df[column].isin(allowed),
                column,
            ].unique().tolist()

            raise click.ClickException(
                f"Item 8 failed for {column}: "
                f"unexpected values={unexpected}; "
                f"observed levels={df[column].nunique(dropna=True)}."
            ) from exc

    # Agent and company are categorical IDs stored numerically in the raw CSV.
    for column in ["agent", "company"]:
        identifier_check = (
            pb.Validate(data=df)
            .specially(
                expr=lambda data: [
                    bool(
                        data[column].dropna().mod(1).eq(0).all()
                        and data[column].nunique(dropna=True) > 1
                    )
                ],
                brief="Identifiers are integral and have multiple levels.",
            )
            .interrogate()
        )

        try:
            identifier_check.assert_passing()
        except AssertionError as exc:
            raise click.ClickException(
                f"Item 8 failed for {column}: "
                "expected integral identifiers with multiple levels."
            ) from exc

    click.echo("PASS - Item 8: category levels.")

    # Item 7a: no impossible values (blocking).
    range_check = pb.Validate(data=df)
    for column, (low, high) in POSSIBLE_RANGES.items():
        range_check = range_check.col_vals_between(
            columns=column,
            left=low,
            right=high,
            # Missing values were checked separately in item 4.
            na_pass=True,
        )
    range_check = range_check.interrogate()

    try:
        range_check.assert_passing()
    except AssertionError as exc:
        out_of_range = [
            f"{column}: {(~df[column].between(low, high) & df[column].notna()).sum()} "
            f"value(s) outside [{low}, {high}]"
            for column, (low, high) in POSSIBLE_RANGES.items()
            if (~df[column].between(low, high) & df[column].notna()).any()
        ]
        raise click.ClickException(
            "Item 7 failed: " + "; ".join(out_of_range)
        ) from exc

    click.echo("PASS - Item 7: no impossible values.")

    # Item 7b: implausible values (warning only).
    adr_low, adr_high = PLAUSIBLE_ADR
    implausible = {
        f"adr outside [{adr_low}, {adr_high}]":
            int((~df["adr"].between(adr_low, adr_high)).sum()),
        "bookings with no guests":
            int((df[["adults", "children", "babies"]].fillna(0).sum(axis=1) == 0).sum())}
    implausible = {label: count for label, count in implausible.items() if count}

    if implausible:
        click.echo(
            "WARNING - Item 7: "
            + "; ".join(f"{count:,} {label}" for label, count in implausible.items())
            + ". Rows are preserved.",
            err=True)
    else:
        click.echo("PASS - Item 7: no implausible values.")

    # Item 9: target has the expected class balance (values 0/1 checked in item 8).
    target = cfg["split"]["target"]
    rate_low, rate_high = TARGET_RATE_RANGE
    target_rate = df[target].mean()

    target_check = (
        pb.Validate(data=df)
        .specially(
            expr=lambda data: [
                bool(rate_low <= data[target].mean() <= rate_high)
            ],
            brief="The cancellation rate is within the expected range.")
        .interrogate())

    try:
        target_check.assert_passing()
    except AssertionError as exc:
        raise click.ClickException(
            f"Item 9 failed: {target} rate is {target_rate:.1%}, "
            f"expected {rate_low:.0%} to {rate_high:.0%}."
        ) from exc

    click.echo(f"PASS - Item 9: {target} rate {target_rate:.1%}.")

    # Items 10 and 11 run on the columns the model will actually use, so the
    # outcome columns dropped on purpose (e.g. reservation_status) don't count.
    features = modelling_features(df, cfg)
    feature_columns = [column for column in features if column != target]

    # Item 10: no feature is suspiciously associated with the target. A very
    # strong association usually means target leakage.
    target_strength = {
        column: association_strength(features[column], features[target])
        for column in feature_columns
    }
    leaky = {
        column: strength
        for column, strength in target_strength.items()
        if strength > TARGET_ASSOCIATION_LIMIT
    }

    target_corr_check = (
        pb.Validate(data=features)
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

    # Item 11: no two features are near-duplicates of each other.
    pair_strength = {
        (a, b): association_strength(features[a], features[b])
        for a, b in combinations(feature_columns, 2)
    }
    redundant = {
        pair: strength
        for pair, strength in pair_strength.items()
        if strength > FEATURE_ASSOCIATION_LIMIT
    }

    feature_corr_check = (
        pb.Validate(data=features)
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
    duplicate_count = int(df.duplicated().sum())

    validation_results = pd.DataFrame([
        {
            "item": 1,
            "check": "Correct data file format",
            "status": "PASS",
            "details": "Raw CSV read successfully.",
        },
        {
            "item": 2,
            "check": "Correct column names",
            "status": "PASS",
            "details": "All 32 original column names matched.",
        },
        {
            "item": 3,
            "check": "No empty observations",
            "status": "PASS",
            "details": "Dataset is non-empty; no entirely empty rows.",
        },
        {
            "item": 4,
            "check": "Missingness within thresholds",
            "status": "PASS",
            "details": (
                "Limits: children 0.1%, country 1%, agent 15%, "
                "company 96%; all other columns 0%."
            ),
        },
        {
            "item": 5,
            "check": "Correct column data types",
            "status": "PASS",
            "details": "All original column types matched.",
        },
        {
            "item": 6,
            "check": "No duplicate observations",
            "status": "WARNING" if duplicate_count else "PASS",
            "details": (
                f"{duplicate_count:,} duplicate rows after the first "
                "occurrence; observations preserved."
            ),
        },
        {
            "item": 7,
            "check": "No outlier or anomalous values",
            "status": "WARNING" if implausible else "PASS",
            "details": (
                "No impossible values. "
                + (
                    "Implausible (preserved): "
                    + "; ".join(f"{count:,} {label}" for label, count in implausible.items())
                    if implausible else "No implausible values."
                )
            ),
        },
        {
            "item": 8,
            "check": "Correct category levels",
            "status": "PASS",
            "details": "Allowed labels and multiple levels checked.",
        },
        {
            "item": 9,
            "check": "Target follows expected distribution",
            "status": "PASS",
            "details": (
                f"{target} rate {target_rate:.1%}; "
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
        else Path(cfg["results"]["tables"]) / "basic_validation_results.csv"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    validation_results.to_csv(report_path, index=False)

    click.echo(f"Validation results saved to {report_path}")



if __name__ == "__main__":
    main()