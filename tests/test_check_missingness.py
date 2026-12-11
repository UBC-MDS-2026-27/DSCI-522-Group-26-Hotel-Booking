import pandas as pd
import pytest

from src.check_missingness import check_missingness


def test_missingness_within_limits():
    """Normal case: missingness stays below the allowed limit."""
    data = pd.DataFrame({
        "children": [1.0, None, 0.0, 2.0],
        "hotel": ["City Hotel"] * 4,
    })

    assert check_missingness(data, {"children": 0.5}) == {}


def test_missingness_exceeds_limit():
    """Normal case: report the column exceeding its limit."""
    data = pd.DataFrame({
        "children": [1.0, None, None, 2.0],
        "hotel": ["City Hotel"] * 4,
    })

    assert check_missingness(data, {"children": 0.25}) == {
        "children": 0.5
    }


def test_missingness_exactly_at_limit():
    """Edge case: a proportion equal to the limit passes."""
    data = pd.DataFrame({"children": [1.0, None]})

    assert check_missingness(data, {"children": 0.5}) == {}


def test_missingness_without_explicit_limit():
    """Columns without an explicit limit must have no missing values."""
    data = pd.DataFrame({"hotel": ["City Hotel", None]})

    assert check_missingness(data, {}) == {"hotel": 0.5}


def test_invalid_data_type():
    """Wrong input: data must be a DataFrame."""
    with pytest.raises(TypeError):
        check_missingness([1, 2], {})


def test_invalid_limit():
    """Wrong input: a missingness limit cannot exceed one."""
    data = pd.DataFrame({"children": [1.0, None]})

    with pytest.raises(ValueError):
        check_missingness(data, {"children": 1.5})


def test_empty_data():
    """An empty dataset cannot provide a missingness proportion."""
    with pytest.raises(ValueError):
        check_missingness(pd.DataFrame(), {})


def test_unknown_column():
    """Limits must refer to columns that exist in the dataset."""
    data = pd.DataFrame({"children": [1.0, 0.0]})

    with pytest.raises(ValueError):
        check_missingness(data, {"country": 0.01})