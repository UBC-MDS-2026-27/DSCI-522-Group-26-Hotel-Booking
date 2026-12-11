from itertools import combinations

import pandas as pd

from src.association_strength import association_strength


def pairwise_associations(data, columns=None):
    """Measure the association between every pair of columns.

    Parameters
    ----------
    data : pandas.DataFrame
        Non-empty dataset.
    columns : list of str, optional
        Columns to compare. Defaults to all columns in data.

    Returns
    -------
    pandas.DataFrame
        One row per pair with columns feature_a, feature_b and strength,
        sorted from strongest to weakest association.

    Raises
    ------
    TypeError
        If data is not a DataFrame.
    ValueError
        If data is empty, a column is absent, or fewer than two columns are given.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("data must contain rows and columns.")

    columns = list(data.columns) if columns is None else list(columns)
    absent = [column for column in columns if column not in data.columns]
    if absent:
        raise ValueError(f"Columns missing from data: {absent}")
    if len(columns) < 2:
        raise ValueError("At least two columns are needed to form a pair.")

    rows = [
        {"feature_a": a, "feature_b": b,
         "strength": association_strength(data[a], data[b])}
        for a, b in combinations(columns, 2)
    ]
    return pd.DataFrame(rows).sort_values(
        "strength", ascending=False, ignore_index=True
    )