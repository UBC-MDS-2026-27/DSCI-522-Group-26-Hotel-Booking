import pandas as pd


def check_missingness(data, limits):
    """Find columns whose missing-value proportion exceeds a limit.

    Parameters
    ----------
    data : pandas.DataFrame
        Non-empty dataset to validate.
    limits : dict
        Column names mapped to allowed missing proportions between 0 and 1.
        Columns absent from this dictionary have a limit of zero.

    Returns
    -------
    dict
        Columns exceeding their limits, mapped to their missing proportions.
        An empty dictionary means all columns passed.

    Raises
    ------
    TypeError
        If data is not a DataFrame or limits is not a dictionary.
    ValueError
        If data is empty, a limit is invalid, or a named column is absent.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")

    if not isinstance(limits, dict):
        raise TypeError("limits must be a dictionary.")

    if data.empty:
        raise ValueError("data must contain rows and columns.")

    for column, limit in limits.items():
        if column not in data.columns:
            raise ValueError(f"Column '{column}' is missing from data.")

        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not 0 <= limit <= 1
        ):
            raise ValueError(
                f"Limit for '{column}' must be a number between 0 and 1."
            )

    missing_proportions = data.isna().mean()

    return {
        column: float(proportion)
        for column, proportion in missing_proportions.items()
        if proportion > limits.get(column, 0.0)
    }