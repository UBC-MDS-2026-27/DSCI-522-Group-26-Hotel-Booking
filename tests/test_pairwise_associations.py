import pandas as pd
import pytest

from src.pairwise_associations import pairwise_associations


@pytest.fixture
def data():
    return pd.DataFrame({
        "a": [1, 2, 3, 4],
        "b": [2, 4, 6, 8],          # perfectly correlated with a
        "c": [4, 1, 3, 2],
        "hotel": ["City", "Resort", "City", "Resort"],
    })


def test_returns_every_pair(data):
    """Normal case: 4 columns give 4C2 = 6 pairs."""
    assert len(pairwise_associations(data)) == 6


def test_strongest_pair_first(data):
    """Normal case: the duplicate-like pair is ranked first."""
    top = pairwise_associations(data).iloc[0]
    assert {top.feature_a, top.feature_b} == {"a", "b"}
    assert top.strength == pytest.approx(1.0)


def test_column_subset(data):
    """Edge case: only the requested columns are compared."""
    result = pairwise_associations(data, ["a", "c"])
    assert len(result) == 1


def test_invalid_data_type():
    with pytest.raises(TypeError):
        pairwise_associations([[1, 2]])


def test_missing_column(data):
    with pytest.raises(ValueError):
        pairwise_associations(data, ["a", "nope"])


def test_fewer_than_two_columns(data):
    with pytest.raises(ValueError):
        pairwise_associations(data, ["a"])