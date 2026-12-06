"""
Step 4: Generate exploratory tables and figures for the hotel booking analysis.

The script reads the training data and saves CSV summaries and PNG figures
under results/.

Usage: uv run python scripts/exploratory_analysis.py --config config.yml
"""
from pathlib import Path

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib.ticker import PercentFormatter


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@click.command()
@click.option("--config", "config_path", default="config.yml", show_default=True,
              type=click.Path(exists=True), help="Path to the YAML config file.")
@click.option("--input-path", help="Training CSV to read. [default: data.train]")
@click.option("--figures-dir", help="Folder for PNG figures. [default: results.figures]")
@click.option("--tables-dir", help="Folder for CSV tables. [default: results.tables]")
def main(config_path, input_path, figures_dir, tables_dir):
    """Create training-set exploratory summaries and figures."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    target = cfg["split"]["target"]
    figures = Path(figures_dir or cfg["results"]["figures"])
    tables = Path(tables_dir or cfg["results"]["tables"])
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    # Keep ID columns categorical when loading the saved training CSV.
    id_types = {col: str for col in cfg["split"]["id_columns"]}
    train = pd.read_csv(input_path or cfg["data"]["train"], dtype=id_types)
    train_eda = train.copy()

    lead_time_labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]
    train_eda["lead_time_band"] = pd.cut(
        train_eda["lead_time"],
        bins=[-1, 7, 30, 90, 180, 365, np.inf],
        labels=lead_time_labels,
    )

    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    train_eda["arrival_date_month"] = pd.Categorical(
        train_eda["arrival_date_month"],
        categories=month_order,
        ordered=True,
    )

    status_counts = train_eda[target].value_counts().reindex([0, 1], fill_value=0)
    status_shares = status_counts / status_counts.sum()
    status_summary = pd.DataFrame({
        "status": ["Not cancelled", "Cancelled"],
        "bookings": status_counts.values,
        "share": status_shares.values,
    })
    lead_summary = (
        train_eda.groupby("lead_time_band", observed=True)
        .agg(
            cancellation_rate=(target, "mean"),
            bookings=(target, "size"),
        )
        .reset_index()
    )
    deposit_summary = (
        train_eda.groupby("deposit_type", observed=True)
        .agg(
            cancellation_rate=(target, "mean"),
            bookings=(target, "size"),
        )
        .reset_index()
        .sort_values("cancellation_rate")
    )
    monthly_summary = (
        train_eda.groupby(
            ["hotel", "arrival_date_month"], observed=True
        )[target]
        .mean()
        .rename("cancellation_rate")
        .reset_index()
    )
    monthly_rates = (
        monthly_summary.pivot(
            index="hotel",
            columns="arrival_date_month",
            values="cancellation_rate",
        )
        .reindex(index=["City Hotel", "Resort Hotel"], columns=month_order)
    )

    status_summary.to_csv(tables / "cancellation_balance.csv", index=False)
    lead_summary.to_csv(tables / "cancellation_by_lead_time.csv", index=False)
    deposit_summary.to_csv(tables / "cancellation_by_deposit_type.csv", index=False)
    monthly_summary.to_csv(tables / "cancellation_by_hotel_month.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    status_bars = ax.bar(
        ["Not cancelled", "Cancelled"],
        status_counts.values,
        color=["#4C78A8", "#F28E2B"],
    )
    ax.set_title("Training-set cancellation balance")
    ax.set_ylabel("Number of bookings")
    ax.set_ylim(0, status_counts.max() * 1.18)
    for bar, share in zip(status_bars, status_shares):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 0.88,
            f"{int(bar.get_height()):,}\n{share:.1%}",
            ha="center",
            va="top",
            color="white",
            fontweight="bold",
        )
    save(fig, figures / "cancellation_balance.png")

    fig, ax = plt.subplots(figsize=(6.3, 3))
    lead_bars = ax.bar(
        lead_summary["lead_time_band"].astype(str),
        lead_summary["cancellation_rate"],
        color="#5B8E7D",
    )
    ax.set_title("Cancellation rate by booking lead time")
    ax.set_xlabel("Days between booking and arrival")
    ax.set_ylabel("Cancellation rate")
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for bar, row in zip(lead_bars, lead_summary.itertuples()):
        ax.annotate(
            f"{row.cancellation_rate:.0%}\nn={row.bookings:,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 3),
            textcoords="offset points",
        )
    save(fig, figures / "cancellation_by_lead_time.png")

    fig, ax = plt.subplots(figsize=(6.3, 3))
    deposit_bars = ax.bar(
        deposit_summary["deposit_type"],
        deposit_summary["cancellation_rate"],
        color="#D17A4A",
    )
    ax.set_title("Cancellation rate by deposit type")
    ax.set_xlabel("Deposit type (ordered by observed rate)")
    ax.set_ylabel("Cancellation rate")
    ax.set_ylim(
        0,
        max(1.3, deposit_summary["cancellation_rate"].max() + 0.3),
    )
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.tick_params(axis="x", rotation=15)
    for bar, row in zip(deposit_bars, deposit_summary.itertuples()):
        ax.annotate(
            f"{row.cancellation_rate:.0%}\nn={row.bookings:,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 3),
            textcoords="offset points",
        )
    save(fig, figures / "cancellation_by_deposit_type.png")

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    sns.heatmap(
        monthly_rates,
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".0%",
        annot_kws={"fontsize": 7},
        linewidths=0.5,
        cbar_kws={"label": "Cancellation rate"},
        ax=ax,
    )
    ax.set_title("Arrival-month pattern by hotel type")
    ax.set_xlabel("Arrival month")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", labelsize=9)
    save(fig, figures / "cancellation_by_hotel_month.png")

    click.echo(f"Saved exploratory figures to {figures}")
    click.echo(f"Saved exploratory tables to {tables}")


if __name__ == "__main__":
    main()
