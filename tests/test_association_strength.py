import pandas as pd
import pytest

from src.association_strength import association_strength


def test_perfect_positive_numeric_association():
    x = pd.Series([1, 2, 3, 4])
    y = pd.Series([10, 20, 30, 40])

    assert association_strength(x, y) == pytest.approx(1.0)


def test_perfect_negative_numeric_association():
    x = pd.Series([1, 2, 3, 4])
    y = pd.Series([40, 30, 20, 10])

    assert association_strength(x, y) == pytest.approx(1.0)


def test_identical_categorical_values_have_full_association():
    x = pd.Series(["city", "city", "resort", "resort"])
    y = pd.Series(["city", "city", "resort", "resort"])

    assert association_strength(x, y) == pytest.approx(1.0)


def test_constant_numeric_values_raise_error():
    x = pd.Series([1, 1, 1, 1])
    y = pd.Series([10, 20, 30, 40])

    with pytest.raises(ValueError, match="undefined"):
        association_strength(x, y)


def test_wrong_input_type_raises_error():
    with pytest.raises(TypeError, match="pandas Series"):
        association_strength([1, 2, 3], pd.Series([1, 2, 3]))
