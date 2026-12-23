"""New features as data, not code: an operation and its input columns, which code computes.

Only row-wise operations: they need no fitting, so they cannot leak across folds, and they export
as a few lines of pandas. Trees ignore monotone changes of one column, so there is no log, square
or scaling: every operation combines two columns, or takes a cyclic part of the time column.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# op: (word in the new name, symmetric?)
BINARY = {
    "ratio": ("per", False),
    "difference": ("minus", False),
    "product": ("times", True),
    "sum": ("plus", True),
}
# part: days of data needed to hold one full cycle
DATEPARTS = {"hour": 1, "dayofweek": 7, "weekofyear": 365, "month": 365}
_PANDAS = {"hour": "hour", "dayofweek": "day_of_week", "month": "month"}  # `.dt` attributes
OPS = (*BINARY, "datepart")


@dataclass(frozen=True)
class FeatureSpec:
    """One new feature. Symmetric operations keep their inputs sorted, so duplicates match."""

    op: str
    inputs: tuple[str, ...]
    part: str | None = None

    @property
    def name(self) -> str:
        if self.op == "datepart":
            return f"{self.inputs[0]}_{self.part}"
        return f"{self.inputs[0]}_{BINARY[self.op][0]}_{self.inputs[1]}"

    def build(self, X: pd.DataFrame) -> pd.Series:
        """The new column for the rows of X (which must hold the input columns)."""
        if self.op == "datepart":
            time = pd.to_datetime(X[self.inputs[0]])
            if self.part == "weekofyear":
                values = time.dt.isocalendar().week
            else:
                values = getattr(time.dt, _PANDAS[self.part])
            return values.astype("float64").rename(self.name)
        a, b = (X[name].astype("float64") for name in self.inputs)
        values = {
            "ratio": lambda: a / b.where(b != 0),  # division by zero gives NaN, not infinity
            "difference": lambda: a - b,
            "product": lambda: a * b,
            "sum": lambda: a + b,
        }[self.op]()
        return values.rename(self.name)

    def code(self) -> str:
        """The same computation as one pandas line, for `Result.to_python()`."""
        if self.op == "datepart":
            time = f"pd.to_datetime(df[{self.inputs[0]!r}])"
            values = (
                f"{time}.dt.isocalendar().week"
                if self.part == "weekofyear"
                else f"{time}.dt.{_PANDAS[self.part]}"
            )
            return f"df[{self.name!r}] = {values}.astype('float64')"
        a, b = (f"df[{name!r}].astype('float64')" for name in self.inputs)
        expression = {
            "ratio": f"{a} / {b}.where({b} != 0)",
            "difference": f"{a} - {b}",
            "product": f"{a} * {b}",
            "sum": f"{a} + {b}",
        }[self.op]
        return f"df[{self.name!r}] = {expression}"

    def __str__(self) -> str:
        return self.name


def add_columns(X: pd.DataFrame, specs) -> pd.DataFrame:
    """X with the new columns added. X itself is not changed."""
    specs = list(specs)
    if not specs:
        return X
    return pd.concat([X, *(spec.build(X) for spec in specs)], axis=1)


@dataclass(frozen=True)
class Columns:
    """What code needs to know to validate a new feature against the current setup."""

    numeric: frozenset[str]  # raw numeric columns that are still model features
    categorical: frozenset[str]  # the other current raw features
    taken: frozenset[str]  # names already in use: every data column and every new feature
    added: tuple[FeatureSpec, ...]  # new features already in the setup
    time_column: str | None  # set only when it holds datetimes
    time_span_days: float  # days covered by the development rows (0 without a time column)
    max_added: int

    @classmethod
    def of(
        cls,
        X: pd.DataFrame,
        features,
        time_column: str | None,
        max_added: int,
        added=(),
    ) -> Columns:
        """`features` are the current raw model features (after removals)."""
        raw = [f for f in features if f in X.columns]
        numeric = {f for f in raw if _numeric(X[f])}
        span, time = 0.0, None
        if time_column and pd.api.types.is_datetime64_any_dtype(X[time_column]):
            time = time_column
            values = X[time_column].dropna()
            if len(values):
                span = (values.max() - values.min()) / pd.Timedelta(days=1)
        added = tuple(added)
        return cls(
            numeric=frozenset(numeric),
            categorical=frozenset(set(raw) - numeric),
            taken=frozenset({*map(str, X.columns), *(s.name for s in added)}),
            added=added,
            time_column=time,
            time_span_days=float(span),
            max_added=max_added,
        )

    def with_added(self, spec: FeatureSpec) -> Columns:
        return Columns(
            self.numeric,
            self.categorical,
            self.taken | {spec.name},
            (*self.added, spec),
            self.time_column,
            self.time_span_days,
            self.max_added,
        )

    @property
    def dateparts(self) -> list[str]:
        """The parts whose full cycle the development rows cover."""
        if self.time_column is None:
            return []
        return [part for part, days in DATEPARTS.items() if self.time_span_days >= days]


def _numeric(column: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(column) and not isinstance(
        column.dtype, pd.CategoricalDtype
    )


def check_feature(item: dict, columns: Columns) -> FeatureSpec:
    """Turn an add_feature proposal into a FeatureSpec, or raise ValueError with the broken rule."""
    op = item.get("op")
    inputs = item.get("inputs")
    if op not in OPS:
        raise ValueError(f"unknown operation {op!r}; allowed: {', '.join(OPS)}")
    if not isinstance(inputs, list) or not all(isinstance(n, str) for n in inputs):
        raise ValueError("add_feature needs a list of input column names")
    if op == "datepart":
        part = item.get("part")
        if part not in DATEPARTS:
            raise ValueError(f"unknown date part {part!r}; allowed: {', '.join(DATEPARTS)}")
        if columns.time_column is None:
            raise ValueError("datepart needs context.time_column, holding datetimes")
        if inputs != [columns.time_column]:
            raise ValueError(f"datepart takes only the time column '{columns.time_column}'")
        if part not in columns.dateparts:
            raise ValueError(
                f"the rows cover {columns.time_span_days:.0f} days, less than one full cycle of "
                f"{part} ({DATEPARTS[part]} days), so its values in validation were never seen"
            )
        spec = FeatureSpec("datepart", (columns.time_column,), part)
    else:
        if len(inputs) != 2 or inputs[0] == inputs[1]:
            raise ValueError(f"{op} needs two different input columns")
        for name in inputs:
            if name in columns.categorical:
                raise ValueError(f"'{name}' is not numeric")
            if name not in columns.numeric:
                raise ValueError(
                    f"'{name}' is not a current feature of the model; new features are built "
                    "only from the model's own numeric features"
                )
        ordered = tuple(sorted(inputs)) if BINARY[op][1] else tuple(inputs)
        spec = FeatureSpec(op, ordered)
    if spec in columns.added:
        raise ValueError(f"'{spec.name}' is already added")
    if spec.name in columns.taken:
        raise ValueError(f"a column named '{spec.name}' already exists")
    if len(columns.added) >= columns.max_added:
        raise ValueError(f"at most {columns.max_added} new features")
    return spec
