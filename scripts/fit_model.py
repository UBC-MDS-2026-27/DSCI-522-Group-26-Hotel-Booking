"""Step 6: compare models by cross-validation, select one, choose a decision threshold, and fit the final model using the training set only. Fitted model is saved into results/models/hotel_cancellation_model.pkl

Usage: uv run python scripts/fit_model.py --config config.yml
"""
import pickle
from pathlib import Path

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@click.command()
@click.option("--config", "config_path", default="config.yml", show_default=True,
              type=click.Path(exists=True), help="Path to the YAML config file.")
@click.option("--input-path", help="Training CSV to read. [default: data.train]")
@click.option("--output-path", help="Pickle file for the model. [default: results.model]")
@click.option("--figures-dir", help="Folder for PNG figures. [default: results.figures]")
@click.option("--tables-dir", help="Folder for CSV tables. [default: results.tables]")
@click.option("--seed", type=int, help="Random seed for CV and the model. [default: seed]")
def main(config_path, input_path, output_path, figures_dir, tables_dir, seed):
    """Select, tune and fit the cancellation model."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    params = cfg["model"]
    target = cfg["split"]["target"]
    seed = cfg["seed"] if seed is None else seed
    np.random.seed(seed)
    output = Path(output_path or cfg["results"]["model"])
    figures = Path(figures_dir or cfg["results"]["figures"])
    tables = Path(tables_dir or cfg["results"]["tables"])
    for folder in (output.parent, figures, tables):
        folder.mkdir(parents=True, exist_ok=True)

    # ID columns must stay strings, or read_csv turns them back into numbers
    id_types = {col: str for col in cfg["split"]["id_columns"]}
    train = pd.read_csv(input_path or cfg["data"]["train"], dtype=id_types)
    X, y = train.drop(columns=target), train[target]

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer(
        [("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                   StandardScaler()), numeric),
         ("categorical", make_pipeline(
             SimpleImputer(strategy="constant", fill_value="Unknown"),
             OneHotEncoder(
                 handle_unknown="ignore",
                 min_frequency=params["one_hot_min_frequency"],
             )), categorical)],
        sparse_threshold=1.0)
    models = {
        "Dummy (majority class)": make_pipeline(
            clone(preprocessor), DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": make_pipeline(
            clone(preprocessor),
            LogisticRegression(max_iter=params["max_iter"], random_state=seed)),
    }

    # Cross-validated comparison
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }
    cv = StratifiedKFold(n_splits=params["cv_folds"], shuffle=True, random_state=seed)
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=cv, scoring=scoring)
        rows.append({"model": name, **{m: res[f"test_{m}"].mean() for m in scoring}})
    cv_results = pd.DataFrame(rows).set_index("model")
    cv_results.round(3).to_csv(tables / "cv_results.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    cv_results[["average_precision", "f1"]].plot(
        kind="bar", color=["#4C78A8", "#F28E2B"], ax=ax)
    ax.set(title="Training cross-validation: baseline vs. logistic regression",
           xlabel="", ylabel="Mean cross-validation score", ylim=(0, 1))
    ax.legend(["Average precision", "F1 (threshold = 0.5)"], title="Metric")
    ax.tick_params(axis="x", rotation=0)
    save(fig, figures / "cv_performance.png")

    # Model selection
    best = cv_results[params["selection_metric"]].idxmax()
    click.echo(f"Selected model: {best}")

    # Threshold selection on out-of-fold probabilities
    proba = cross_val_predict(models[best], X, y, cv=cv, method="predict_proba")[:, 1]
    grid = np.arange(params["threshold_min"],
                     params["threshold_max"] + params["threshold_step"] / 2,
                     params["threshold_step"]).round(2)
    rows = []
    for t in grid:
        pred = (proba >= t).astype(int)
        rows.append({"threshold": t,
                     "precision": precision_score(y, pred, zero_division=0),
                     "recall": recall_score(y, pred),
                     "f1": f1_score(y, pred, zero_division=0)})
    thresholds = pd.DataFrame(rows).set_index("threshold")
    thresholds.round(3).to_csv(tables / "threshold_results.csv")
    threshold = float(thresholds["f1"].idxmax())
    click.echo(f"Chosen threshold: {threshold}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    thresholds.plot(marker="o", ax=ax)
    ax.axvline(threshold, color="#C44E52", linestyle="--",
               label=f"Selected threshold = {threshold:.2f}")
    ax.set(title="Training data: precision-recall trade-off by threshold",
           xlabel="Decision threshold", ylabel="Score", ylim=(0, 1))
    ax.legend(title="Metric / selection")
    save(fig, figures / "threshold_tradeoff.png")

    # Fit on the full training set and save
    final_model = clone(models[best]).fit(X, y)
    baseline = clone(models["Dummy (majority class)"]).fit(X, y)
    n_features = len(final_model[0].get_feature_names_out())
    pd.DataFrame([{"model": best, "threshold": threshold,
                   "encoded_features": n_features}]).to_csv(
        tables / "model_info.csv", index=False)
    with output.open("wb") as f:
        pickle.dump({"model": final_model, "baseline": baseline,
                     "name": best, "threshold": threshold}, f)
    click.echo(f"Saved fitted model to {output}")


if __name__ == "__main__":
    main()
