"""
Валидация данных Titanic:
- Pandera: строгая схема (типы, диапазоны, nullable)
- Great Expectations: качественный аудит
"""

import pandas as pd
import pandera as pa
from pandera import Column, Check
from great_expectations.dataset import PandasDataset


# ----------------------------------------------------------------------
# 1. PANDERA: декларативная схема
# ----------------------------------------------------------------------
titanic_schema = pa.DataFrameSchema(
    {
        "PassengerId": Column(int, checks=[Check.ge(1)], nullable=False),
        "Survived":    Column(int, checks=[Check.isin([0, 1])], nullable=False),
        "Pclass":      Column(int, checks=[Check.isin([1, 2, 3])], nullable=False),
        "Name":        Column(str, nullable=False),
        "Sex":         Column(str, checks=[Check.isin(["male", "female"])], nullable=False),
        "Age":         Column(float, checks=[Check.ge(0), Check.le(120)], nullable=True),
        "SibSp":       Column(int, checks=[Check.ge(0)], nullable=False),
        "Parch":       Column(int, checks=[Check.ge(0)], nullable=False),
        "Ticket":      Column(str, nullable=True),
        "Fare":        Column(float, checks=[Check.ge(0)], nullable=False),
        "Cabin":       Column(str, nullable=True),
        "Embarked":    Column(str, checks=[Check.isin(["C", "Q", "S"])], nullable=True),
    },
    strict=False,
    coerce=True,
)


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет DataFrame по схеме Pandera. Бросает SchemaError при нарушениях."""
    return titanic_schema.validate(df)


# ----------------------------------------------------------------------
# 2. GREAT EXPECTATIONS: качественный аудит
# ----------------------------------------------------------------------
def validate_with_great_expectations(df: pd.DataFrame) -> bool:
    """
    Проверяет качественные правила (Expectations) с помощью Great Expectations.
    Возвращает True, если все проверки прошли успешно.
    """
    ge_df = PandasDataset(df)

    results = [
        ge_df.expect_column_to_exist("PassengerId"),
        ge_df.expect_column_to_exist("Survived"),
        ge_df.expect_column_to_exist("Sex"),
        ge_df.expect_column_to_exist("Fare"),
        ge_df.expect_column_values_to_be_unique("PassengerId"),
        ge_df.expect_column_values_to_be_in_set("Sex", ["male", "female"]),
        ge_df.expect_column_values_to_be_in_set("Survived", [0, 1]),
        ge_df.expect_column_values_to_be_between("Fare", min_value=0, max_value=1000),
        ge_df.expect_column_values_to_be_between(
            "Age", min_value=0, max_value=120, mostly=0.95
        ),
    ]

    return all(r.success for r in results)
