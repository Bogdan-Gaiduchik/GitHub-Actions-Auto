"""
Автоматические тесты MLOps-пайплайна для датасета Titanic.
Запуск: pytest -v
"""

import pytest
import pandas as pd
import pandera as pa
from scipy.stats import ks_2samp

from data_validation import validate_data, validate_with_great_expectations


# ----------------------------------------------------------------------
# Фикстура: загружаем датасет один раз на сессию
# ----------------------------------------------------------------------
@pytest.fixture(scope="session")
def titanic_df() -> pd.DataFrame:
    return pd.read_csv("data.csv")


# ----------------------------------------------------------------------
# 1. ТЕСТЫ ВАЛИДАЦИИ СХЕМЫ (PANDERA)
# ----------------------------------------------------------------------
def test_valid_data_pandera(titanic_df):
    """Корректный датасет должен проходить схему Pandera."""
    validated = validate_data(titanic_df)
    assert not validated.empty
    assert len(validated) == len(titanic_df)


def test_invalid_data_pandera_negative_fare(titanic_df):
    """Отрицательный Fare должен приводить к SchemaError."""
    bad = titanic_df.copy()
    bad.loc[0, "Fare"] = -10.0
    with pytest.raises(pa.errors.SchemaError):
        validate_data(bad)


def test_invalid_data_pandera_bad_sex(titanic_df):
    """Недопустимое значение Sex должно приводить к SchemaError."""
    bad = titanic_df.copy()
    bad.loc[0, "Sex"] = "unknown"
    with pytest.raises(pa.errors.SchemaError):
        validate_data(bad)


# ----------------------------------------------------------------------
# 2. ТЕСТЫ GREAT EXPECTATIONS
# ----------------------------------------------------------------------
def test_great_expectations_checks(titanic_df):
    """Корректные данные должны проходить все Expectations."""
    assert validate_with_great_expectations(titanic_df) is True


def test_great_expectations_detects_bad_survived(titanic_df):
    """Испорченный Survived (значение 2) должен ломать проверку GX."""
    bad = titanic_df.copy()
    bad.loc[0, "Survived"] = 2
    assert validate_with_great_expectations(bad) is False


# ----------------------------------------------------------------------
# 3. ТЕСТЫ ДРЕЙФА ДАННЫХ (KS-ТЕСТ)
# ----------------------------------------------------------------------
def test_no_drift_between_halves(titanic_df):
    """
    Между двумя половинами датасета не должно быть значимого дрейфа.
    Проверяем числовые признаки: Age и Fare.
    """
    half = len(titanic_df) // 2
    part1 = titanic_df.iloc[:half]
    part2 = titanic_df.iloc[half:]

    for col in ["Age", "Fare"]:
        s1 = part1[col].dropna()
        s2 = part2[col].dropna()
        p_value = ks_2samp(s1, s2).pvalue
        assert p_value > 0.01, f"Обнаружен дрейф в колонке {col}: p={p_value}"


def test_simulated_drift_failure(titanic_df):
    """
    Искусственный сдвиг Fare (Fare * 5 + 100) должен быть обнаружен KS-тестом.
    """
    half = len(titanic_df) // 2
    reference = titanic_df.iloc[:half]["Fare"].dropna()
    drifted = titanic_df.iloc[half:]["Fare"].dropna() * 5 + 100

    p_value = ks_2samp(reference, drifted).pvalue
    assert p_value < 0.05, f"Дрейф не обнаружен: p={p_value}"
