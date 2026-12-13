"""Tests the utilities and options modules."""

from __future__ import annotations

import importlib
import logging
import statistics

import chrisjen
import pandas as pd
import pytest
import scipy.stats
import sklearn.preprocessing
from conftest import requires

import amos
from amos import options, utilities


def test_accepted_parameters_uses_the_signature() -> None:
    accepted = utilities.accepted_parameters(
        sklearn.preprocessing.MinMaxScaler, {'clip': True, 'other': 1})
    assert accepted == {'clip': True}


def test_accepted_parameters_uses_get_params_for_any_keyword() -> None:
    requires('xgboost')
    xgboost = importlib.import_module('xgboost')
    accepted = utilities.accepted_parameters(
        xgboost.XGBClassifier, {'max_depth': 3, 'columns': ['a']})
    assert accepted == {'max_depth': 3}


def test_accepted_parameters_keeps_everything_if_it_cannot_tell() -> None:
    def anything(**kwargs):
        return kwargs

    class Opaque:
        # Makes `inspect.signature` fail.
        __signature__ = 'not a signature'

        def __call__(self, **kwargs):
            return kwargs

    assert utilities.accepted_parameters(anything, {'a': 1}) == {'a': 1}
    assert utilities.accepted_parameters(Opaque(), {'a': 1}) == {'a': 1}


def test_describe_tool() -> None:
    assert utilities.describe_tool(None) is None
    assert utilities.describe_tool('a.b') == 'a.b'
    assert utilities.describe_tool(statistics.fmean) == 'statistics.fmean'
    scaler = sklearn.preprocessing.MinMaxScaler()
    assert utilities.describe_tool(scaler).endswith('MinMaxScaler')


def test_environment_records_python_and_packages() -> None:
    environment = utilities.environment()
    assert set(environment) == {'python', 'platform', 'packages'}
    assert environment['packages']['amos'] == amos.__version__
    assert 'pandas' in environment['packages']


def test_import_tool() -> None:
    assert utilities.import_tool(len) is len
    assert utilities.import_tool('statistics.fmean') is statistics.fmean


def test_import_tool_names_the_extra_for_a_missing_package(
    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(options._EXTRAS, 'not_a_real_package', 'demo')
    with pytest.raises(ImportError, match = r'pip install amos\[demo\]'):
        utilities.import_tool('not_a_real_package.Tool')
    with pytest.raises(ImportError):
        utilities.import_tool('another_missing_package.Tool')


def test_the_extras_come_from_the_requirements() -> None:
    assert utilities._extra_of('imblearn') == 'sampling'
    assert utilities._extra_of('statsmodels') == 'statistics'
    assert utilities._extra_of('docx') == 'word'
    assert utilities._extra_of('yaml') == 'settings'
    assert utilities._extra_of('numpy') is None
    packages = utilities.environment()['packages']
    assert {'amos', 'camina', 'nagata', 'scikit-learn'} <= set(packages)


def test_importable() -> None:
    assert utilities.importable('json')
    assert not utilities.importable('not_a_real_package')


def test_feature_groups_is_not_a_worker() -> None:
    assert chrisjen.options.is_special_setting('feature_groups')


def test_accepted_parameters_keeps_the_names_of_a_class(
    monkeypatch: pytest.MonkeyPatch) -> None:

    class AnyKeyword:
        """A tool that takes any keyword and reports its parameters."""

        built = 0

        def __init__(self, **kwargs: object) -> None:
            type(self).built += 1

        def get_params(self) -> dict[str, object]:
            return {'depth': 3}

    utilities._default_parameter_names.cache_clear()
    for _ in range(3):
        assert utilities.accepted_parameters(
            AnyKeyword, {'depth': 2, 'other': 1}) == {'depth': 2}
    assert AnyKeyword.built == 1


def test_parameters_of() -> None:
    scaler = sklearn.preprocessing.MinMaxScaler(clip = True)
    assert utilities.parameters_of(scaler)['clip'] is True
    assert utilities.parameters_of(object()) == {}


def test_grid_search_space() -> None:
    fixed, space = utilities.search_space(
        {'max_depth': [3, 5], 'n_estimators': 10}, 'grid')
    assert fixed == {'n_estimators': 10}
    assert space == {'max_depth': [3, 5]}


def test_random_search_space_makes_ranges() -> None:
    _, space = utilities.search_space({
        'depth': [3, 9],
        'rate': [0.1, 0.01],
        'kind': ['gini', 'entropy'],
        'flags': [True, False],
        'three': [1, 2, 3]}, 'random')
    assert isinstance(space['depth'].dist, type(scipy.stats.randint))
    assert space['depth'].support() == (3, 9)
    assert space['rate'].support() == pytest.approx((0.01, 0.1))
    assert space['kind'] == ['gini', 'entropy']
    assert space['flags'] == [True, False]
    assert space['three'] == [1, 2, 3]


def test_search_space_rejects_unknown_searches() -> None:
    with pytest.raises(ValueError, match = 'grid'):
        utilities.search_space({}, 'bayes')


def test_optuna_search_space() -> None:
    requires('optuna')
    _, space = utilities.search_space({
        'depth': [3, 9],
        'rate': [0.001, 0.1],
        'share': [0.2, 0.8],
        'kind': ['gini', 'entropy']}, 'optuna')
    assert type(space['depth']).__name__ == 'IntDistribution'
    assert (space['depth'].low, space['depth'].high) == (3, 9)
    assert space['rate'].log
    assert not space['share'].log
    assert type(space['kind']).__name__ == 'CategoricalDistribution'


def test_preserved_logging_restores_the_root_logger() -> None:
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    with utilities.preserved_logging():
        logging.basicConfig(level = logging.INFO, force = True)
        assert root.level == logging.INFO
    assert root.level == level
    assert root.handlers == handlers


class _Named:
    """A fitted model that names its features as lightgbm does."""

    feature_names_in_ = ('mean_radius', 'texture', 'worst area')


def test_feature_names_gives_back_the_columns_a_tool_renamed() -> None:
    columns = ['mean radius', 'texture', 'worst area', 'target']
    assert utilities.feature_names(_Named(), columns) == [
        'mean radius', 'texture', 'worst area']
    # A name that matches a column exactly is kept, even if another column
    # would be renamed to it.
    assert utilities.feature_names(_Named(), ['mean_radius', 'mean radius'])[
        0] == 'mean_radius'
    # A name that matches no column is kept as the model names it.
    assert utilities.feature_names(_Named(), ['texture'])[0] == 'mean_radius'


def test_feature_names_is_none_for_a_model_without_names() -> None:
    assert utilities.feature_names(object(), ['a', 'b']) is None


@pytest.mark.parametrize(('expression', 'expected'), [
    ('race == W and sex == F', "race == 'W' and sex == 'F'"),
    ("race in ['W', 'B']", "race in ['W', 'B']"),
    ('race == "W" or race == `sex`', 'race == "W" or race == `sex`'),
    ('abs(age) > 1e5 and race.str.len() > @size',
     'abs(age) > 1e5 and race.str.len() > @size'),
    ('not member and age < 18', 'not member and age < 18'),
    ('total = age * 2', 'total = age * 2')])
def test_quote_bare_values(expression: str, expected: str) -> None:
    data = pd.DataFrame({
        'race': ['W', 'B'], 'sex': ['M', 'F'], 'age': [20, 30],
        'member': [True, False]})
    assert utilities.quote_bare_values(expression, data) == expected


def test_quote_bare_values_raises_for_a_value_that_is_a_column() -> None:
    data = pd.DataFrame({'race': ['W', 'B'], 'W': [1, 2]})
    with pytest.raises(ValueError, match = 'both a column and a value'):
        utilities.quote_bare_values('race == W', data)
    assert utilities.quote_bare_values('race == `W`', data) == 'race == `W`'


@pytest.mark.parametrize('expression', [
    'race == New York', 'race == New 1', 'race == W "B" or age > 5'])
def test_quote_bare_values_raises_for_a_value_of_several_words(
    expression: str) -> None:
    data = pd.DataFrame({'race': ['W', 'B'], 'age': [20, 30]})
    with pytest.raises(ValueError, match = 'more than one word'):
        utilities.quote_bare_values(expression, data)


def test_misspelled_parameters_are_reported(
    caplog: pytest.LogCaptureFixture) -> None:
    data = pd.DataFrame({'x': range(40), 'y': [0, 1] * 20})
    dataset = amos.Dataset(data, label = 'y', seed = 1)
    amos.models.DecisionTree(
        parameters = {'max_dept': 2, 'shuffle': True}).apply(dataset)
    assert "'max_dept': did you mean 'max_depth'" in caplog.text
    # A parameter of another technique is not a misspelling.
    assert 'shuffle' not in caplog.text
