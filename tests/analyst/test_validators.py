"""Tests the validators module and the synthetic rows of a dataset."""

from __future__ import annotations

import weakref
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from conftest import (
    SEED,
    SEED,
    make_fixest_courts,
    make_numeric,
    make_regression,
    requires,
)
from sklearn.dummy import DummyClassifier

import amos
from amos.analyst.validators import _base as validators_base

VALIDATORS = sorted(amos.library.get_genre('validator').items())


class _CountsLiveCopies(DummyClassifier):
    """A classifier that records how many fitted copies of it are alive.

    Each copy refers to itself, so only a collection can free it, as with the
    results of pyfixest.
    """

    copies: ClassVar[list[weakref.ref[Any]]] = []
    alive: ClassVar[list[int]] = []

    def fit(self, x: Any, y: Any, **kwargs: Any) -> _CountsLiveCopies:
        """Fits the classifier, first counting the fitted copies that live.

        Args:
            x: the features.
            y: the label.
            **kwargs: passed to `DummyClassifier.fit`.

        Returns:
            The fitted classifier.

        """
        self.alive.append(sum(c() is not None for c in self.copies))
        self.copies.append(weakref.ref(self))
        self.cycle = self
        return super().fit(x, y, **kwargs)


def _grouped() -> amos.Dataset:
    """Returns a split binary dataset with a group column and a fitted model."""
    data = make_numeric(rows = 240)
    data['court'] = np.repeat(list('abcdefgh'), 30)
    dataset = amos.Dataset(
        data, label = 'target', seed = SEED, groups = ['court'])
    amos.splitters.Stratified().apply(dataset)
    amos.models.Logit().apply(dataset)
    return dataset


@pytest.mark.parametrize(('name', 'kind'), VALIDATORS)
def test_every_validator_scores_the_training_rows(
    name: str,
    kind: type[amos.Validator]) -> None:
    dataset = _grouped()
    test = dataset.data.loc[dataset.test].copy()
    model = dataset.model
    kind().apply(dataset, metrics = ['accuracy', 'roc_auc'])
    table = dataset.tables[name]
    assert {'cv_accuracy', 'cv_roc_auc'} <= set(dataset.metrics)
    assert 0 <= dataset.metrics['cv_accuracy'] <= 1
    record = dataset.history[-1]
    assert record['technique'] == name
    assert record['tool'].startswith('sklearn.model_selection.')
    assert record['rows'] == len(dataset.train)
    assert record['folds'] == len(table)
    # The test rows and the fitted model are not changed.
    pd.testing.assert_frame_equal(dataset.data.loc[dataset.test], test)
    assert dataset.model is model
    if kind.pools:
        assert len(table) == len(dataset.train)
        assert list(table.columns) == ['fold', 'actual', 'prediction']
    else:
        assert list(table.columns) == [
            'train', 'validation', 'accuracy', 'roc_auc']


def test_folds_fitted_at_once_score_the_same() -> None:
    one, many = _grouped(), _grouped()
    amos.validators.StratifiedKFold().apply(one)
    amos.validators.StratifiedKFold().apply(many, n_jobs = 2)
    pd.testing.assert_frame_equal(
        one.tables['stratified_k_fold'], many.tables['stratified_k_fold'])
    assert one.metrics == many.metrics


def test_folds_are_shuffled_with_the_seed() -> None:
    first, second = _grouped(), _grouped()
    amos.validators.KFold().apply(first)
    amos.validators.KFold().apply(second)
    pd.testing.assert_frame_equal(
        first.tables['k_fold'], second.tables['k_fold'])
    # A splitter that does not shuffle is not given the seed, which
    # scikit-learn would refuse.
    amos.validators.KFold().apply(first, shuffle = False, n_splits = 3)
    assert first.history[-1]['folds'] == 3


def test_a_regression_is_scored_with_its_own_metrics(
    regressed: amos.Dataset) -> None:
    amos.models.Linear().apply(regressed)
    amos.validators.RepeatedKFold().apply(
        regressed, n_splits = 3, n_repeats = 2)
    assert len(regressed.tables['repeated_k_fold']) == 6
    assert {'cv_r2', 'cv_rmse', 'cv_mae'} <= set(regressed.metrics)
    scores = regressed.history[-1]['scores']['r2']
    assert set(scores) == {'mean', 'sd'}
    with pytest.raises(ValueError, match = 'classification task'):
        amos.validators.StratifiedKFold().apply(regressed)


def test_validators_check_what_they_need(classified: amos.Dataset) -> None:
    with pytest.raises(ValueError, match = 'apply a model first'):
        amos.validators.KFold().apply(classified)
    amos.models.Logit().apply(classified)
    with pytest.raises(ValueError, match = 'groups'):
        amos.validators.GroupKFold().apply(classified)
    with pytest.raises(KeyError):
        amos.validators.KFold().apply(classified, metrics = ['missing'])


def test_a_group_column_can_be_named(classified: amos.Dataset) -> None:
    amos.models.Logit().apply(classified)
    # The model did not learn from "court", so the validator does not use it.
    classified.data['court'] = np.resize(list('abcde'), len(classified.data))
    amos.validators.LeaveOneGroupOut().apply(classified, groups = 'court')
    assert len(classified.tables['leave_one_group_out']) == 5


def test_time_series_split_orders_the_rows(regressed: amos.Dataset) -> None:
    amos.models.Linear().apply(regressed)
    # The rows are in the reverse of the order of "when".
    regressed.data['when'] = pd.date_range(
        '2020-01-01', periods = len(regressed.data))[::-1]
    amos.validators.TimeSeriesSplit().apply(regressed, n_splits = 4)
    unordered = regressed.tables['time_series_split']
    amos.validators.TimeSeriesSplit().apply(
        regressed, n_splits = 4, order = 'when')
    ordered = regressed.tables['time_series_split']
    # Each fold learns from all of the rows before it.
    assert ordered['train'].is_monotonic_increasing
    assert ordered['validation'].nunique() == 1
    assert not ordered['r2'].equals(unordered['r2'])


def test_leave_one_row_out_scores_every_prediction_together(
    classified: amos.Dataset) -> None:
    amos.models.Logit().apply(classified)
    amos.validators.LeaveOneRowOut().apply(classified)
    table = classified.tables['leave_one_row_out']
    assert table.index.equals(classified.train)
    accuracy = (table['actual'] == table['prediction']).mean()
    assert classified.metrics['cv_accuracy'] == pytest.approx(accuracy)
    assert 0 < classified.metrics['cv_f1'] <= 1
    assert 'sd' not in classified.history[-1]['scores']['f1']


def test_samplers_are_applied_again_and_their_rows_are_not_scored() -> None:
    requires('imblearn')
    dataset = amos.Dataset(
        make_numeric(rows = 300, weights = [0.85]),
        label = 'target',
        seed = SEED)
    amos.splitters.Stratified().apply(dataset)
    real = len(dataset.train)
    amos.samplers.Smote().apply(dataset)
    assert len(dataset.synthetic) == len(dataset.train) - real
    amos.models.Logit().apply(dataset)
    amos.validators.StratifiedKFold().apply(dataset)
    table = dataset.tables['stratified_k_fold']
    assert table['validation'].sum() == real
    assert dataset.history[-1]['rows'] == real
    # Each copy of the model learned from rows that smote balanced again.
    assert (table['train'] > real - table['validation']).all()


def test_the_synthetic_rows_of_a_dataset() -> None:
    requires('imblearn')
    dataset = amos.Dataset(
        make_numeric(rows = 300, weights = [0.85]),
        label = 'target',
        seed = SEED)
    amos.splitters.Stratified().apply(dataset)
    real = len(dataset.train)
    amos.samplers.RandomOver().apply(dataset)
    # Each extra copy of a row is made up, and the first copy is real.
    assert len(dataset.train) - len(dataset.synthetic) == real
    amos.samplers.RandomUnder().apply(dataset)
    kept = dataset.train[~dataset.train.isin(dataset.synthetic)]
    assert len(kept) <= real
    dataset.replace(dataset.data.drop(index = dataset.synthetic[:5]))
    assert not dataset.synthetic.isin(dataset.synthetic[:0]).any()
    assert dataset.synthetic.isin(dataset.data.index).all()


def test_fixest_is_validated_by_group_with_its_average_fixed_effect() -> None:
    requires('pyfixest')
    data = make_regression(rows = 240)
    data['court'] = np.repeat(list('abcdef'), 40)
    dataset = amos.Dataset(
        data, label = 'target', seed = SEED, groups = ['court'])
    amos.splitters.TrainTest().apply(dataset)
    amos.models.Fixest().apply(dataset, fixed_effects = 'court')
    amos.validators.KFold().apply(dataset)
    assert 'cv_r2' in dataset.metrics
    # Each fold's courts are new to its copy of the model, which predicts
    # them with the average of the courts it learned from.
    amos.validators.GroupKFold().apply(dataset, n_splits = 3)
    assert np.isfinite(dataset.metrics['cv_r2'])


@pytest.mark.parametrize('sampler', ['smote', 'random_under'])
def test_a_validator_resamples_only_the_features_of_fixest(sampler: str) -> None:
    requires('pyfixest')
    requires('imblearn')
    # fixest needs its fixed effects ("court", which is text) as well as its
    # features, but a sampler can only resample the features: the validator
    # resamples them and gives each row the court of the row it copies.
    data = make_numeric(rows = 240)
    data['court'] = np.repeat(list('abcdef'), 40)
    dataset = amos.Dataset(
        data, label = 'target', seed = SEED, groups = ['court'])
    amos.splitters.Stratified().apply(dataset)
    amos.library.borrow(sampler, genre = 'sampler')().apply(dataset)
    amos.models.Fixest().apply(dataset, fixed_effects = 'court')
    amos.validators.StratifiedKFold().apply(
        dataset, metrics = ['roc_auc'], n_splits = 3)
    assert 0 <= dataset.metrics['cv_roc_auc'] <= 1


def test_a_model_with_numbered_classes_is_validated() -> None:
    requires('xgboost')
    dataset = amos.Dataset(
        make_numeric().assign(target = lambda d: d['target'].map(
            {0: 'no', 1: 'yes'})),
        label = 'target',
        seed = SEED)
    amos.splitters.Stratified().apply(dataset)
    amos.models.Xgboost().apply(dataset, n_estimators = 20)
    assert isinstance(dataset.model, amos.models.LabelCoded)
    amos.validators.StratifiedKFold().apply(dataset, n_splits = 3)
    assert 'cv_roc_auc' in dataset.metrics


def test_an_experiment_compares_the_scores_of_each_branch() -> None:
    settings = {
        'general': {'label': 'target', 'seed': SEED},
        'study_project': {'study_workers': 'analyst, critic'},
        'analyst': {
            'design': 'experiment',
            'criterion': 'accuracy',
            'steps': 'split, model, validate',
            'split_techniques': 'stratified',
            'model_techniques': 'logit, baseline',
            'validate_techniques': 'stratified_k_fold'},
        'critic': {'techniques': 'scorecard'}}
    project = amos.Project.create(settings, item = make_numeric(), id = 'run')
    table = project.scorecard.table
    assert set(table['validate']) == {'stratified_k_fold'}
    assert table['cv_accuracy'].notna().all()
    comparison = project.result.tables['analyst_comparison']
    assert 'cv_accuracy' in comparison.columns
    # The comparison ranks the branches by the score on the test rows.
    assert table.loc[0, 'model'] == 'logit'


def _spaced() -> amos.Dataset:
    """Returns a split dataset whose feature names have spaces."""
    data = make_numeric(rows = 200)
    data.columns = [
        str(c).replace('x', 'feature ') if c != 'target' else c
        for c in data.columns]
    dataset = amos.Dataset(data, label = 'target', seed = SEED)
    return amos.splitters.Stratified().apply(dataset)


def test_validators_use_the_columns_that_lightgbm_renamed() -> None:
    requires('lightgbm')
    dataset = _spaced()
    amos.models.Lightgbm().apply(dataset, n_estimators = 10)
    # lightgbm names the features "feature_0" and so on.
    assert 'feature_0' in list(dataset.model.feature_names_in_)
    amos.validators.StratifiedKFold().apply(dataset, metrics = ['accuracy'])
    assert 0 <= dataset.metrics['cv_accuracy'] <= 1


def test_each_fold_frees_its_model_before_the_next_is_fitted() -> None:
    dataset = _grouped()
    _CountsLiveCopies.copies.clear()
    _CountsLiveCopies.alive.clear()
    model = _CountsLiveCopies().fit(
        dataset.x_train, dataset.y_train)
    dataset.model = model
    amos.validators.KFold().apply(
        dataset, metrics = ['accuracy'], n_splits = 4)
    # Only the dataset's own model is alive when each fold's copy is fitted.
    assert _CountsLiveCopies.alive == [0, 1, 1, 1, 1]


def test_each_fold_frees_the_results_of_pyfixest(
    monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = make_fixest_courts()
    predict = validators_base._predict
    results: list[weakref.ref[Any]] = []
    alive: list[bool] = []

    def watched(estimator: Any, x: Any, item: Any) -> Any:
        """Predicts, checking whether the last fold's results were freed.

        Args:
            estimator: the fitted copy of the model.
            x: the rows of the fold.
            item: the dataset.

        Returns:
            What `validators._predict` returns.

        """
        if results:
            alive.append(results[-1]() is not None)
        results.append(weakref.ref(estimator.results))
        return predict(estimator, x, item)

    monkeypatch.setattr(validators_base, '_predict', watched)
    amos.validators.GroupKFold().apply(
        dataset, metrics = ['accuracy'], n_splits = 3)
    assert alive == [False, False]


def test_only_a_validator_that_does_not_pool_its_folds_collects_garbage(
    monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        validators_base.gc, 'collect', lambda: calls.append(1))
    amos.validators.KFold().apply(
        _grouped(), metrics = ['accuracy'], n_splits = 4)
    assert len(calls) == 4
    calls.clear()
    amos.validators.LeaveOneRowOut().apply(
        _grouped(), metrics = ['accuracy'])
    assert not calls


def test_time_series_split_uses_the_order_of_the_dataset() -> None:
    data = make_regression()
    data['day'] = np.random.default_rng(SEED).permutation(len(data))
    named = amos.Dataset(data.copy(), label = 'target', seed = SEED)
    named.data = named.data.drop(columns = 'day')
    ordered = amos.Dataset(
        data.copy(), label = 'target', seed = SEED, order = 'day')
    sorted_data = data.sort_values('day').drop(columns = 'day')
    expected = amos.Dataset(sorted_data, label = 'target', seed = SEED)
    tables = []
    for dataset in (ordered, expected):
        amos.models.Linear().apply(dataset)
        amos.validators.TimeSeriesSplit().apply(dataset)
        tables.append(dataset.tables['time_series_split'])
    pd.testing.assert_frame_equal(tables[0], tables[1])


def test_groups_of_whole_numbers_are_validated_after_a_sampler() -> None:
    requires('imblearn')
    requires('statsmodels')
    data = make_numeric(rows = 300, weights = [0.8])
    data['judge'] = np.arange(len(data)) % 7
    dataset = amos.Dataset(
        data, label = 'target', seed = SEED, groups = ['judge'])
    amos.splitters.Stratified().apply(dataset)
    amos.samplers.RandomOver().apply(dataset)
    amos.models.GEE().apply(dataset)
    amos.validators.StratifiedKFold().apply(dataset)
    assert 0 < dataset.metrics['cv_accuracy'] <= 1
