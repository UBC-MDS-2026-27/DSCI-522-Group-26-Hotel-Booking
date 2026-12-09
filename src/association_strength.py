import pandas as pd
from pandas.api.types import is_numeric_dtype
from scipy.stats.contingency import association


def association_strength(x: pd.Series, y: pd.Series) -> float:
    """Measure the association between two pandas Series.

    Parameters
    ----------
    x : pandas.Series
        The first variable to compare.
    y : pandas.Series
        The second variable to compare.

    Returns
    -------
    float
        Absolute Pearson correlation for two numeric variables, otherwise
        Cramer's V for categorical variables.

    Raises
    ------
    TypeError
        If either input is not a pandas Series.
    ValueError
        If the Series have different lengths or are empty.
    """
    if not isinstance(x, pd.Series) or not isinstance(y, pd.Series):
        raise TypeError("x and y must be pandas Series.")
    if len(x) == 0 or len(y) == 0:
        raise ValueError("x and y must not be empty.")
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")

    if is_numeric_dtype(x) and is_numeric_dtype(y):
        strength = abs(x.corr(y))
    else:
        strength = association(pd.crosstab(x, y), method="cramer")

    if pd.isna(strength):
        raise ValueError("Association strength is undefined for the supplied values.")
    return float(strength)
