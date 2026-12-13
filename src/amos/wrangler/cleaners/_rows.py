"""Cleaners that remove or keep rows.

Contents:
    _COMPARISON: the start of a condition of `filter_rows` that compares a
        column to a value: an operator, or "in" or "not in" as words.
    DropDuplicates: removes duplicate rows.
    DropMissing: removes rows with missing values.
    FilterRows: keeps the rows that match a query, or a condition for each
        column.
    _VALUE: a condition that compares a column to a value that may need
        quotes.

"""

from __future__ import annotations

import ast
import dataclasses
import re
from collections.abc import Collection, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ...core import utilities
from ._base import Cleaner

# The start of a condition of `filter_rows` that compares a column to a value:
# an operator, or "in" or "not in" as words.
_COMPARISON: re.Pattern[str] = re.compile(r'(==|!=|<=|>=|<|>|in\b|not\s+in\b)')
# A plain numeric literal (integer, float, scientific notation, or signed).
_NUMBER: re.Pattern[str] = re.compile(
    r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')
# A plain identifier or quoted/backticked expression token.
_SIMPLE_TOKEN: re.Pattern[str] = re.compile(
    r"^(?:[A-Za-z_]\w*|'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`)$")

# A condition that compares a column to a value that may need quotes.
_VALUE: re.Pattern[str] = re.compile(
    r'(?P<operator>==|!=|<=|>=|<|>|in\b|not\s+in\b)\s*(?P<value>.*)',
    re.DOTALL)


@dataclasses.dataclass
class DropDuplicates(Cleaner):
    """Removes rows that duplicate an earlier row.

    Wraps:
        [`pandas.DataFrame.drop_duplicates`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.drop_duplicates.html)
        from pandas.

    """

    def clean(
        self,
        data: pd.DataFrame,
        columns: Sequence[str] | None = None,
        **kwargs: Any) -> pd.DataFrame:
        """Removes duplicate rows, keeping the first.

        Args:
            data: the data to clean.
            columns: columns to compare. Defaults to `None`, which compares
                every column.
            **kwargs: not used.

        Returns:
            The data, without duplicate rows.

        """
        subset = (
            None if columns is None
            else utilities.select_columns(data, columns))
        if subset == []:
            return data
        return data.drop_duplicates(subset = subset)


@dataclasses.dataclass
class DropMissing(Cleaner):
    """Removes rows with missing values.

    Wraps:
        [`pandas.DataFrame.dropna`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.dropna.html)
        from pandas.

    """

    def clean(
        self,
        data: pd.DataFrame,
        columns: Sequence[str] | None = None,
        **kwargs: Any) -> pd.DataFrame:
        """Removes rows with a missing value in any of `columns`.

        Args:
            data: the data to clean.
            columns: columns to check. Defaults to `None`, which checks every
                column.
            **kwargs: not used.

        Returns:
            The data, without rows that have missing values.

        """
        subset = (
            None if columns is None
            else utilities.select_columns(data, columns))
        return data.dropna(subset = subset)


@dataclasses.dataclass
class FilterRows(Cleaner):
    """Keeps the rows that match a query, or a condition for each column.

    Each parameter other than "query" is a column, and its value is a
    condition for that column, so "state = not in ['GU', 'PR']" keeps the
    rows whose state is not "GU" or "PR". A condition can start with a
    comparison ("==", "!=", "<", "<=", ">", ">=", "in", or "not in"); "not"
    and a value (as in "not 1") means "!="; a list means "in"; and a value
    alone means "==". Words that are not columns are values, so they need no
    quotes (see `utilities.quote_bare_values`), and in a condition neither do
    values of several words ("New York" or "!= New York"). The rows kept match
    the query and every condition.

    Wraps:
        [`pandas.DataFrame.query`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.query.html)
        from pandas.

    """

    def clean(
        self,
        data: pd.DataFrame,
        query: str | None = None,
        **conditions: Any) -> pd.DataFrame:
        """Keeps the rows that match `query` and every condition.

        Args:
            data: the data to clean.
            query: a `pandas` query, such as "age >= 18". Column names with
                spaces go inside backticks. Defaults to `None`.
            **conditions: a condition for each column, by its name (see the
                class docstring).

        Raises:
            KeyError: if a condition is for a column that is not in the data.
            ValueError: if the query or a condition uses "@" or a private
                attribute (see `utilities.check_expression`).

        Returns:
            The rows that match `query` and every condition. If there are
                neither, every row.

        """
        missing = [c for c in conditions if c not in data.columns]
        if missing:
            message = (
                f'the columns {missing} that filter_rows has conditions for '
                f'are not in the data'
            )
            raise KeyError(message)
        parts = [] if query is None else [str(query)]
        parts.extend(
            _condition_query(c, v, data.columns)
            for c, v in conditions.items())
        if not parts:
            return data
        joined = ' and '.join(f'({p})' for p in parts)
        utilities.check_expression(joined)
        return data.query(
            utilities.quote_bare_values(joined, data),
            local_dict = {},
            global_dict = {})


""" Private Functions """


def _format_rhs(text: str) -> str:
    """Returns `text` formatted safely as the right-hand side of a query.

    Args:
        text: a value, as the settings write it.

    Returns:
        `text` itself if it is a number, one word (which may be a column), or
            text in quotes or backticks, and otherwise `text` in quotes.

    """
    if _NUMBER.match(text) or _SIMPLE_TOKEN.match(text):
        return text
    return repr(text)


def _condition_query(
    column: str,
    condition: Any,
    columns: Collection[Any] = ()) -> str:
    """Returns a `pandas` query of `condition` for `column`.

    Args:
        column: name of the column.
        condition: a comparison and a value (such as "> 5" or "not in [1,
            2]"), "not" and a value (which means "!="), a list (which means
            "in"), or a value alone (which means "==").
        columns: the columns of the data, which an expression can name.
            Defaults to an empty `tuple`.

    Returns:
        The query, with the column's name in backticks.

    """
    name = f'`{column}`'
    if isinstance(condition, list | tuple | set):
        items = [
            v.item() if isinstance(v, np.generic) else v for v in condition]
        return f'{name} in {items!r}'
    if isinstance(condition, np.generic):
        return f'{name} == {condition.item()!r}'
    if not isinstance(condition, str):
        return f'{name} == {condition!r}'
    text = condition.strip()
    if _COMPARISON.match(text):
        return f'{name} {_comparison(text, columns)}'
    if text.startswith('not '):
        rest = text[4:].strip()
        return f'{name} != {_format_rhs(rest)}'
    return f'{name} == {_format_rhs(text)}'


def _comparison(text: str, columns: Collection[Any]) -> str:
    """Returns a condition that starts with a comparison as a query writes it.

    A value after an operator, or in a list after "in" or "not in", may have
    spaces, apostrophes, or other characters that a query would read as
    something else (such as the dashes of a date), so it is put in quotes
    unless it is an expression.

    Args:
        text: the condition, such as "== New York", "> 5", or "in [Ohio, New
            York]".
        columns: the columns of the data.

    Raises:
        ValueError: if a value in a list has a comma inside of quotes, and
            another value of the list is not in quotes.

    Returns:
        The condition, with its values in quotes.

    """
    match = _VALUE.match(text)
    if match is None or _is_expression(match.group('value'), columns):
        return text
    operator, value = match.group('operator'), match.group('value')
    if not operator.endswith('in'):
        return f'{operator} {_format_rhs(value)}'
    if not (value.startswith('[') and value.endswith(']')):
        return text
    items = [item.strip() for item in value[1:-1].split(',')]
    items = [item for item in items if item]
    if any(i[0] in '"\'' and not (i[1:] and i[-1] == i[0]) for i in items):
        message = f'put each value of {value} in quotes'
        raise ValueError(message)
    listed = ', '.join(
        _format_rhs(item) for item in items)
    return f'{operator} [{listed}]'


def _is_expression(text: str, columns: Collection[Any]) -> bool:
    """Returns whether the text after a comparison is an expression.

    "age * 2" (if "age" is a column), "B or race == W", and "['a', 'b']" are
    expressions, but "New York" is not one that can be read, and "Research
    and Development" or "Smith-Jones" would do something with words that are
    not columns, and "2001-12-31" would subtract numbers, so they are values.

    Args:
        text: the text after the comparison.
        columns: the columns of the data.

    Returns:
        Whether it can be read as an expression in which each word that is
            not a column is only compared with something or in a list, and
            arithmetic is done with a column.

    """
    # A name in backticks is always a column.
    plain = re.sub(r'`[^`]*`', '_column', text)
    known = {'_column', *(str(c) for c in columns)}
    try:
        tree = ast.parse(f'_column == {plain}', mode = 'eval')
    except (SyntaxError, ValueError):
        return False
    body = tree.body
    for parent in ast.walk(tree):
        if isinstance(parent, ast.BinOp) and not any(
            isinstance(node, ast.Name) for node in ast.walk(parent)):
            return False
        for child in ast.iter_child_nodes(parent):
            if not isinstance(child, ast.Name) or child.id in known:
                continue
            called = isinstance(parent, ast.Call) and child is parent.func
            listed = isinstance(
                parent, ast.List | ast.Set | ast.Tuple) and parent is not body
            if not (called or listed or isinstance(parent, ast.Compare)):
                return False
    return True
