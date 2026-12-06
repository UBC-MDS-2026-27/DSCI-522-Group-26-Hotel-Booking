"""Step 2: first-stage validation - check the raw hotel booking CSV (checklist items 1-8).

Runs after download_data.py and before clean_split_data.py. Covers file format,
column names, empty rows, missingness, data types, duplicates, outliers and
category levels. Items 9-11 run on the training split in validate_data_stage_2.py.

Usage: uv run python scripts/validate_data.py --config config.yml
"""

from pathlib import Path

import click
import pandas as pd
import pointblank as pb
import yaml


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