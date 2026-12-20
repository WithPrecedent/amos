"""Describers that summarize columns.

Contents:
    Describe: the `pandas` description of every column.
    DummyFrequencies: the number and percent of rows in which each dummy is 1.
    Frequencies: the count and share of each value of the categorical columns.
    LabelBalance: the count and share of each value of the label.
    MissingValues: the count and share of missing values in each column.
    Summarize: summary statistics of the numeric columns.

"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ...core import base
from ._base import Describer


@dataclasses.dataclass
class Describe(Describer):
    """Tabulates `pandas`' description of every column, one row per column.

    Wraps:
        [`pandas.DataFrame.describe`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.describe.html)
        from pandas.

    """

    visual: ClassVar[str] = 'distribution_plots'

    def describe(self, item: base.Dataset, **kwargs: Any) -> pd.DataFrame:
        """Returns `DataFrame.describe` for every column, transposed.

        Args:
            item: the dataset to describe.
            **kwargs: not used.

        Returns:
            One row for each column, with counts, unique values, means,
                quartiles, and so on (as each applies).

        """
        return item.data.describe(include = 'all').T

    """ Private Methods """

    def _visual_parameters(
        self,
        item: base.Dataset,
        parameters: Mapping[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        """Returns the parameters of `distribution_plots`.

        Args:
            item: the dataset, with the technique's table.
            parameters: the parameters that the technique was applied with.

        Returns:
            The columns that were described (every column of the data).

        """
        return {'columns': list(item.tables[self.name].index)}


@dataclasses.dataclass
class DummyFrequencies(Describer):
    """Counts the rows in which each dummy is 1 (or true), with their percent.

    A dummy is a column of 0s and 1s (or of booleans), with or without
    missing values. The percent is of the rows in which the dummy has a
    value, and the table also gives the number of those rows and the number
    of missing values, as papers usually report them.

    """

    visual: ClassVar[str] = 'dummy_bars'

    def describe(
        self,
        item: base.Dataset,
        columns: Sequence[str] | str | None = None,
        **kwargs: Any) -> pd.DataFrame:
        """Returns the number and percent of rows in which each dummy is 1.

        Args:
            item: the dataset to describe.
            columns: dummies to count. Defaults to `None`, which counts every
                feature that is a dummy (including the dummies of
                `set_kinds`), in order.
            **kwargs: not used.

        Raises:
            ValueError: if a column in `columns` is not a dummy.

        Returns:
            One row for each dummy, with "count" (the rows in which it is 1),
                "percent" (of the rows in which it has a value), "observed"
                (the rows in which it has a value), and "missing" columns.

        """
        if columns is None:
            columns = [c for c in item.features if _is_dummy(item.data[c])]
        else:
            columns = [columns] if isinstance(columns, str) else list(columns)
            for column in columns:
                if not _is_dummy(item.data[column]):
                    message = (
                        f'{column!r} is not a dummy: its values are not all '
                        f'0 or 1 (or false or true)')
                    raise ValueError(message)
        data = item.data[columns].astype(float)
        counts = data.sum()
        observed = data.count()
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            percents = 100 * counts / observed
        return pd.DataFrame({
            'count': counts.astype(int),
            'percent': percents,
            'observed': observed,
            'missing': data.isna().sum()})


@dataclasses.dataclass
class Frequencies(Describer):
    """Counts each value of the categorical columns, with its share."""

    visual: ClassVar[str] = 'frequency_plots'

    def describe(
        self,
        item: base.Dataset,
        columns: Sequence[str] | str | None = None,
        **kwargs: Any) -> pd.DataFrame:
        """Returns the count and share of each value in `columns`.

        Args:
            item: the dataset to describe.
            columns: columns to count, or "all". Defaults to `None`, which
                (like "all") counts the categorical and boolean features,
                including the dummies of `set_kinds`.
            **kwargs: not used.

        Returns:
            One row for each value of each column, with "column", "value",
                "count", and "share" columns.

        """
        if columns is None or columns == 'all':
            columns = item.categoricals + item.booleans
        elif isinstance(columns, str):
            columns = [columns]
        tables = []
        for column in columns:
            counts = item.data[column].value_counts(dropna = False)
            tables.append(pd.DataFrame({
                'column': column,
                'value': counts.index.astype(str),
                'count': counts.to_numpy(),
                'share': (counts / counts.sum()).to_numpy()}))
        if not tables:
            return pd.DataFrame(columns = ['column', 'value', 'count', 'share'])
        return pd.concat(tables, ignore_index = True)


@dataclasses.dataclass
class LabelBalance(Describer):
    """Counts each value of the label, with its share."""

    visual: ClassVar[str] = 'label_plot'

    def describe(self, item: base.Dataset, **kwargs: Any) -> pd.DataFrame:
        """Returns the count and share of each value of the label.

        Args:
            item: the dataset to describe. It must have a label.
            **kwargs: not used.

        Returns:
            One row for each value of the label, with "count" and "share"
                columns.

        """
        counts = item.y.value_counts(dropna = False).sort_index()
        return pd.DataFrame({
            'count': counts,
            'share': counts / counts.sum()})

    """ Private Methods """

    def _visual_parameters(
        self,
        item: base.Dataset,  # noqa: ARG002
        parameters: Mapping[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        """Returns the parameters of `label_plot`, which draws the label.

        Args:
            item: the dataset, with the technique's table.
            parameters: the parameters that the technique was applied with.

        Returns:
            No parameters.

        """
        return {}


@dataclasses.dataclass
class MissingValues(Describer):
    """Counts the missing values in each column, with their share."""

    visual: ClassVar[str] = 'missing_bars'

    def describe(self, item: base.Dataset, **kwargs: Any) -> pd.DataFrame:
        """Returns the count and share of missing values in each column.

        Args:
            item: the dataset to describe.
            **kwargs: not used.

        Returns:
            One row for each column, with "missing" and "share" columns.

        """
        missing = item.data.isna().sum()
        return pd.DataFrame({
            'missing': missing,
            'share': missing / max(len(item.data), 1)})


@dataclasses.dataclass
class Summarize(Describer):
    """Tabulates the summary statistics of numeric columns that papers report.

    Beyond `pandas.DataFrame.describe`, this includes the number of missing
    values, the median, the skew, and the kurtosis of each column.

    """

    visual: ClassVar[str] = 'box_plots'

    def describe(self, item: base.Dataset, **kwargs: Any) -> pd.DataFrame:
        """Returns summary statistics for the numeric and boolean columns.

        Args:
            item: the dataset to describe.
            **kwargs: not used.

        Returns:
            One row for each numeric or boolean column (including a numeric
                label).

        """
        columns = item.numerics + item.booleans
        if item.label is not None and pd.api.types.is_numeric_dtype(
            item.y.dtype):
            columns.append(item.label)
        data = item.data[columns].astype(float)
        return pd.DataFrame({
            'count': data.count(),
            'missing': data.isna().sum(),
            'mean': data.mean(),
            'std': data.std(),
            'min': data.min(),
            'q1': data.quantile(0.25),
            'median': data.median(),
            'q3': data.quantile(0.75),
            'max': data.max(),
            'skew': data.skew(),
            'kurtosis': data.kurt()})

    """ Private Methods """

    def _visual_parameters(
        self,
        item: base.Dataset,
        parameters: Mapping[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        """Returns the parameters of `box_plots`.

        Args:
            item: the dataset, with the technique's table.
            parameters: the parameters that the technique was applied with.

        Returns:
            The numeric columns that were summarized (booleans are left out,
                since a box of 0s and 1s says little), in boxes that are not
                split.

        """
        columns = [
            c for c in item.tables[self.name].index if c not in item.booleans]
        return {'columns': columns, 'split': False}


""" Private Functions """


def _is_dummy(values: pd.Series) -> bool:
    """Returns whether `values` are all 0 or 1 (or false or true).

    Missing values are left out, so a dummy may have them, but a column with
    no other values is not a dummy.

    Args:
        values: a column of data.

    Returns:
        Whether `values` are booleans, or numbers that are all 0 or 1, with
            at least one that is not missing. Categories are not dummies.

    """
    present = values.dropna()
    if present.empty or isinstance(present.dtype, pd.CategoricalDtype):
        return False
    if pd.api.types.is_bool_dtype(present.dtype):
        return True
    if pd.api.types.is_numeric_dtype(present.dtype):
        return bool(present.isin([0, 1]).all())
    # Booleans with missing values are often objects. `True` and `False`
    # equal 1 and 0, but text such as "1" does not.
    return all(
        isinstance(v, bool | int | float | np.bool_ | np.number)
        and v in {0, 1}
        for v in pd.unique(present.to_numpy()))
