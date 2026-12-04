"""Regression tests for bugs and invariants fixed in the v0.10.3 audit."""

from __future__ import annotations

import math
import pathlib

import chrisjen
import numpy as np
import pandas as pd
import pytest
from conftest import SEED, make_numeric, make_regression, requires

import amos
from amos.core import assumptions, metrics, utilities


def test_safe_filename_and_safe_path_reject_traversal(
    tmp_path: pathlib.Path) -> None:
    cleaned = utilities.safe_filename('../evil.csv')
    assert '/' not in cleaned and '\\' not in cleaned and '..' not in cleaned
    with pytest.raises(ValueError, match = 'escapes'):
        utilities.safe_path(tmp_path, '../outside.csv')


def test_download_blocks_pickle_and_joblib_by_default(
    tmp_path: pathlib.Path) -> None:
    pkl = tmp_path / 'bad.pkl'
    pkl.write_bytes(b'not-a-pickle')
    with pytest.raises(ValueError, match = 'allow_unsafe'):
        amos.loaders.LoadFile().load(pkl, allow_unsafe = False)


def test_eval_and_query_isolate_local_scope() -> None:
    data = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    dataset = amos.Dataset(data, seed = SEED)
    with pytest.raises((ValueError, Exception)):
        amos.mungers.DeriveColumns().apply(
            dataset, columns = {'c': '@dataset'})
    with pytest.raises((ValueError, Exception)):
        amos.cleaners.FilterRows().apply(dataset, where = 'a == @dataset')


def test_pretest_for_technique_with_no_conditions_returns_empty(
    classified: amos.Dataset) -> None:
    amos.pretests.Pretest().apply(classified, techniques = ['baseline'])
    assert classified.tables['pretest'].empty


def test_box_tidwell_shifts_negative_features_and_detects_nonlinearity() -> None:
    rng = np.random.default_rng(SEED)
    x_linear = pd.DataFrame(rng.normal(size = (300, 3)), columns = ['a', 'b', 'c'])
    logits = 1.5 * x_linear['a'] - x_linear['b'] + 0.5 * x_linear['c']
    y_linear = pd.Series((rng.random(300) < 1 / (1 + np.exp(-logits))).astype(int))
    linear_result = assumptions.box_tidwell_test(x_linear, y_linear)
    assert linear_result is not None
    assert linear_result[1] > 0.05

    x_curved = pd.DataFrame(rng.normal(size = (400, 2)), columns = ['a', 'b'])
    curved_logits = 2.0 * (x_curved['a'] ** 2) - 1.5 + 0.5 * x_curved['b']
    y_curved = pd.Series(
        (rng.random(400) < 1 / (1 + np.exp(-curved_logits))).astype(int))
    curved_result = assumptions.box_tidwell_test(x_curved, y_curved)
    assert curved_result is not None
    assert curved_result[1] < 0.01


def test_breusch_pagan_uses_matrix_rank_for_collinear_features() -> None:
    rng = np.random.default_rng(SEED)
    x = pd.DataFrame({'a': rng.normal(size = 200)})
    x['dup'] = x['a'] * 2.0
    residuals = pd.Series(rng.normal(size = 200))
    result = assumptions.breusch_pagan_test(residuals, x)
    assert result is not None
    stat, p_value, r2 = result
    assert np.isfinite(stat) and 0.0 <= p_value <= 1.0 and 0.0 <= r2 <= 1.0


def test_audit_enforces_assumptions_on_renamed_models(
    regressed: amos.Dataset) -> None:
    amos.models.OLS(name = 'my_linear_model').apply(regressed)
    assert regressed.model_name == 'my_linear_model'
    assert regressed.model_kind == 'ols'
    amos.audits.AuditAssumptions().apply(regressed)
    table = regressed.tables['audit_assumptions']
    assert not table.empty
    assert 'constant_variance' in set(table['condition'])


def test_experiment_ignores_nan_winner() -> None:
    dataset = amos.Dataset(make_numeric(), label = 'target', seed = SEED)
    amos.splitters.Stratified().apply(dataset)

    def flaky_score(item: amos.Dataset) -> float:
        return math.nan if item.model_kind == 'baseline' else 0.75

    experiment = amos.Experiment(
        name = 'contest',
        criteria = chrisjen.Criteria(contents = flaky_score))
    experiment.populate([[amos.models.Baseline(), amos.models.Logit()]])
    result = experiment.apply(dataset)
    assert result.model_kind == 'logit'


def test_dataset_resample_handles_non_nullable_int_groups() -> None:
    data = pd.DataFrame({
        'x': [1.0, 2.0, 3.0, 4.0],
        'g': np.array([10, 10, 20, 20], dtype = np.int64),
        'y': [0, 1, 0, 1]})
    dataset = amos.Dataset(data, label = 'y', groups = ['g'], seed = SEED)
    dataset.train = dataset.data.index
    dataset.test = pd.Index([])
    x_new = pd.DataFrame({'x': [1.0, 2.0, 3.0, 4.0, 5.0]})
    y_new = pd.Series([0, 1, 0, 1, 1], name = 'y')
    dataset.resample(x_new, y_new, origins = [0, 1, 2, 3, -1])
    assert len(dataset.data) == 5
    assert pd.isna(dataset.data['g'].iloc[-1])


def test_dataset_create_validates_task_and_preserves_existing_task(
    classified: amos.Dataset) -> None:
    with pytest.raises(ValueError, match = 'task'):
        amos.Dataset.create(classified, task = 'invalid')
    result = amos.Dataset.create(classified, task = 'regress')
    assert result.task == 'classify'


def test_model_search_accepts_amos_metric_names(
    regressed: amos.Dataset) -> None:
    amos.models.Ridge().apply(
        regressed,
        search = 'grid',
        alpha = [0.1, 1.0],
        cv = 3,
        scoring = 'rmse')
    assert 'ridge_search' in regressed.tables


def test_winning_settings_pins_single_model_search(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    settings = {
        'general': {'label': 'target', 'seed': SEED},
        'study_project': {'study_workers': 'analyst'},
        'analyst': {
            'steps': 'split, model',
            'split_techniques': 'train_test',
            'model_techniques': 'ridge'},
        'ridge_parameters': {
            'search': 'grid', 'alpha': [0.1, 10.0], 'cv': 3}}
    project = amos.Project.create(settings, item = make_regression())
    pinned = project.winning_settings()
    assert 'search' not in pinned['ridge_parameters']
    assert pinned['ridge_parameters']['alpha'] in {0.1, 10.0}


def test_concordance_index_matches_naive_reference_with_ties_and_nans() -> None:
    times = np.array([1.0, 2.0, 2.0, 3.0, 4.0, np.nan, 5.0])
    scores = np.array([1.0, 2.5, 2.5, 3.2, 4.1, 2.0, 4.8])
    events = np.array([1, 1, 0, 1, 1, 1, 0], dtype = float)
    fast = metrics.concordance_index(times, scores, events)
    valid = np.isfinite(times) & np.isfinite(scores) & np.isfinite(events)
    t, s, e = times[valid], scores[valid], events[valid]
    concordant = comparable = 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        for j in range(len(t)):
            if t[j] > t[i] or (t[j] == t[i] and e[j] == 0):
                comparable += 1.0
                if s[j] > s[i]:
                    concordant += 1.0
                elif s[j] == s[i]:
                    concordant += 0.5
    assert fast == pytest.approx(concordant / comparable)


def test_collinear_drops_leading_zero_column_only() -> None:
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame({
        'zero': np.zeros(50),
        'a': rng.normal(size = 50),
        'b': rng.normal(size = 50)})
    frame['dup'] = frame['a'] * 3.0
    dropped = amos.analyst.models._adapters._collinear(frame)
    assert dropped == ['zero', 'dup']


def test_bambi_custom_formula_does_not_auto_inject_groups() -> None:
    data = pd.DataFrame({
        'x': [1.0, 2.0, 3.0],
        'court': ['a', 'b', 'a'],
        'target': [1.0, 2.0, 3.0]})
    dataset = amos.Dataset(data, label = 'target', groups = ['court'])
    prepared = amos.models.Bambi()._prepare(
        dataset, {'formula': 'target ~ x'})
    assert 'groups' not in prepared


def test_clean_numbers_handles_currency_unicode_minus_and_accounting_parens(
    ) -> None:
    data = pd.DataFrame({
        'amount': ['($1,234.50)', '-$50.25', '−5', '$100']})
    dataset = amos.Dataset(data)
    amos.cleaners.CleanNumbers().apply(dataset, columns = ['amount'])
    np.testing.assert_allclose(
        dataset.data['amount'].to_numpy(dtype = float),
        [-1234.5, -50.25, -5.0, 100.0])


def test_load_file_wraps_txt_as_single_row_dataframe(
    tmp_path: pathlib.Path) -> None:
    path = tmp_path / 'note.txt'
    path.write_text('hello world', encoding = 'utf-8')
    frame = amos.loaders.LoadFile().load(path)
    assert isinstance(frame, pd.DataFrame)
    assert frame.to_dict(orient = 'list') == {'text': ['hello world']}


def test_merger_prefix_without_columns_prefixes_colliding_columns() -> None:
    left = amos.Dataset(pd.DataFrame({'id': [1, 2], 'val': [10, 20]}))
    right = pd.DataFrame({'id': [1, 2], 'val': [100, 200], 'extra': [1, 2]})
    amos.mergers.MergeKeys().apply(
        left, source = right, on = 'id', prefix = 'r_')
    assert 'r_val' in left.data.columns
    assert 'r_extra' in left.data.columns


def test_save_data_rolls_back_history_on_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = amos.Dataset(pd.DataFrame({'a': [1, 2]}))
    before = list(dataset.history)
    saver = amos.savers.SaveData()

    def boom(*args: object, **kwargs: object) -> pathlib.Path:
        raise OSError('disk full')

    monkeypatch.setattr(saver, 'save', boom)
    with pytest.raises(OSError, match = 'disk full'):
        saver.apply(dataset, folder = tmp_path, name = 'out')
    assert dataset.history == before


def test_pca_unstandardized_uses_sample_covariance_ddof_1(
    classified: amos.Dataset) -> None:
    requires('statsmodels')
    amos.evaluators.PCA().apply(classified, standardize = False)
    table = classified.tables['pca']
    expected = np.sort(
        np.linalg.eigvalsh(classified.x_train.cov().to_numpy()))[::-1]
    np.testing.assert_allclose(
        table['eigenvalue'], expected, rtol = 1e-6, atol = 1e-12)


def test_scorecard_nan_ranks_last_and_single_group_skips_fairness(
    fitted: amos.Dataset) -> None:
    assert amos.critic.evaluators._scorecard._worst_first(math.nan) == math.inf
    fitted.data['only_one'] = 'same'
    fitted.groups = ['only_one']
    assert not amos.evaluators.Scorecard._compares_groups(fitted)


def test_regression_table_bootstrap_ci_and_p_value_are_consistent(
    fitted_regression: amos.Dataset) -> None:
    table = amos.evaluators.RegressionTable.create(
        fitted_regression, simulations = 15)
    estimates = table.estimates.loc['linear']
    outside_zero = (estimates['ci_lower'] > 0) | (estimates['ci_upper'] < 0)
    significant = estimates['p_value'] < 0.05
    assert (outside_zero == significant).all()


def test_tigramite_links_normalizes_reversed_contemporaneous_edges() -> None:
    graph = np.full((2, 2, 1), '', dtype = '<U3')
    graph[0, 1, 0] = '<--'
    graph[1, 0, 0] = '-->'
    results = {
        'graph': graph,
        'val_matrix': np.full((2, 2, 1), 0.5),
        'p_matrix': np.full((2, 2, 1), 0.01)}
    links = amos.critic.inferers._tigramite._links(results, ['a', 'b'])
    assert len(links) == 1
    assert links.loc[0, 'cause'] == 'b'
    assert links.loc[0, 'effect'] == 'a'
    assert links.loc[0, 'link'] == '-->'


def test_distribution_fits_handles_huge_discrete_span() -> None:
    requires('matplotlib')
    dataset = amos.Dataset(pd.DataFrame({'x': [0, 1, 2, 10**8]}))
    figure = amos.plots.DistributionFits().make_figure(
        dataset, columns = 'x', families = 'poisson')
    assert figure.axes
