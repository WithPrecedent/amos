# Changelog

All notable changes to this project will be documented in this file.

<!-- insertion marker -->

## Unreleased

### Development

* `uv.lock` is in the newer format of uv 0.13 (revision 5). No package's
  version changed.

## 0.11.3

### New techniques

* `dummy_frequencies` (a describer) tabulates the number and percent of the
  rows in which each dummy is 1, with the number of rows that have a value
  and the number that are missing. It counts every feature of 0s and 1s (or
  booleans) unless "columns" names some, and the percent is of the rows
  with a value. With `visualize`, it draws `dummy_bars` (a new plot): a bar
  for each dummy on a scale from 0 to 100 percent, labeled with its percent
  and count.

### Documentation

* Fixed the documentation build, which stopped on the arguments that the
  docstring of `Clerk` still listed after they moved to
  `nagata.WorkspaceManager`. The documentation of 0.11.2 was not deployed.

## 0.11.2

### Moved upstream

The parts of amos that are about workflows or files, rather than data, are
now in `chrisjen` 0.5.1 and `nagata` 0.2.2, which amos requires.

* `Experiment` is built on `chrisjen.Contest`, which now applies paths at
  once (`n_jobs`), leaves out paths whose techniques raise a
  `chrisjen.SkippedPathError` (`SkippedBranchError` is one), and ranks NaN
  scores last. An `Experiment` keeps only the winner and the newest result
  in memory with `conserve_memory`, as it says. Before, it also held on to
  the previous result.
* `Project.winning_settings` extends `chrisjen.Project.winning_settings`,
  adding the searched parameters, the "pipeline" setting, the
  model-specific techniques, and the feature groups.
* `Pipeline` is a `chrisjen.Preset`, and `pipelines.expand` fills in the
  settings with `chrisjen.presets.expand_presets`.
* `Clerk` is a `nagata.WorkspaceManager`, and `clerks.workspace` uses
  `nagata.find_workspace` with amos's options.
* **Breaking:** removed `utilities.describe_tool`,
  `utilities.preserved_logging`, and `utilities.technique_and_step` (use
  `chrisjen.utilities.describe_tool`, `chrisjen.utilities.preserved_logging`,
  and `chrisjen.workflows.technique_and_step`) and `utilities.safe_filename`
  and `utilities.safe_path` (use `nagata.safe_filename` and
  `nagata.safe_path`). `utilities.import_tool` and
  `utilities.warn_of_misspellings` call their `chrisjen` versions, so the
  warning for a misspelled parameter is now logged by `chrisjen.utilities`.

## 0.11.1

### Security & Safety

* Expressions in `filter_rows`, `derive_columns`, and `load_chunks` cannot use
  private attributes (or "@"). The empty scopes of 0.11.0 did not stop an
  expression from reaching any module through the attributes of a column's
  methods, so a settings file could still run any command.
* **Breaking:** `load_files` no longer loads pickle or joblib files unless
  `allow_unsafe = True`, as `download` does, since a folder may hold files
  that you did not mean to load. Both now treat hdf files in the same way.
* The history leaves out the user name, password, and query of a URL, which can
  hold a token.

### Changes that can change results

* An `experiment` ranks its combinations by their cross-validated score if a
  validator in each scores the criterion, so that the winner is not chosen by
  the test rows that its performance is then measured on.
* A search for parameters after a sampler applies the sampler again to what
  each fold learns from. The folds did not score synthetic rows, but still
  learned from copies of the rows that they scored.
* A missing value of a treatment is an error in the inferers (except
  `difference_in_differences`, where it means never treated), with a message
  that says how many rows lack one. So is a treatment, instrument, or label
  that is not numbers and does not have two values, which was made the last
  value against the rest (except for `potential_outcomes` and causalml's
  inferers, which take several).
* Fitting a model removes the metrics and the evaluators' tables of the model
  before it, which were taken for those of the new one (such as "cv_accuracy"
  in a `regression_table`).
* `time_split` and `time_series_split` use the dataset's `order` by default.
* A search of `cox` compares models by their concordance index, which takes
  account of the rows that were censored, unless "scoring" is set.
* Rows that share an index label are an error when the data is split or a model
  is fitted. They were multiplied.

### Fixes

* `filter_rows` finds values with spaces, apostrophes, or dashes (such as "New
  York" or an unquoted date) after an operator or in a list, as well as alone.
  In a `query` or an expression of `derive_columns`, two words together that
  are not in quotes are an error, rather than one value that no row has.
* A download of a file that has the name of one from another URL is an error
  (unless `file_name` is set), rather than the other file. A hidden file beside
  each download records a hash of its URL.
* A download is resumed only if the file has not changed, and one that had
  arrived whole is finished. Downloads of a file at the same time no longer
  share a partial file, unless they can be resumed.
* On Windows, downloads of one file that finish at once no longer fail with
  "Access is denied": moving a finished download to its name is tried again
  for a moment, since Windows refuses the move while another is under way.
* `logit_sm`, `glm`, and the other classifiers that wrap statsmodels can be
  searched by a scorer of probabilities (such as "roc_auc"), whose scores were
  all missing.
* `keep_columns` keeps the dataset's `order`.
* A parameter that looks like a misspelling of one that a tool accepts is
  logged as a warning.
* A member of a zip archive without an extension can be loaded.
* `html_to_text` is much faster for markup that does not close its tags.

### Documentation

* Added the AMOS logo to the top of the README and removed the
  spelled-out acronym line beneath the banner GIF.

## 0.11.0

### Security & Safety

* **Breaking:** `download` now blocks loading pickle and joblib files by
  default (`allow_unsafe = False`), to prevent arbitrary code execution from
  untrusted remote files. Pass `allow_unsafe = True` to opt in; local
  `save_data` `.joblib` checkpoints continue to load through `load_file` and
  `Dataset.create`.
* Path traversal is now prevented when naming downloaded files, saving data,
  and exporting project artifacts, using new `utilities.safe_filename` and
  `utilities.safe_path` helpers. Downloads also validate redirect URL schemes,
  handle HTTP 416 range responses cleanly, clean up failed archive downloads,
  close internally opened `requests.Session` instances, forward `resume` in
  `download_linked_file`, and resolve `page_links` against the final URL and
  `<base href>`.
* `filter_rows`, `derive_columns`, and `load_chunks` now isolate `pandas`
  `eval` and `query` calls with empty `local_dict` and `global_dict` scopes so
  expressions cannot reference local variables or Python globals.

### Core Engine & Workflows

* `Dataset` now records canonical `model_kind` alongside `model_name`, so
  `audit_assumptions`, `auto_evaluator`, `auto_plot`, and `Experiment`
  recognize renamed models (such as `Logit(name = 'custom_logit')`).
* `Dataset.create` validates `task` and `label` when given an existing
  `Dataset` without clobbering its existing `task`; `infer_task` handles
  all-NaN float columns; `Dataset.resample` promotes non-nullable NumPy
  integer/boolean group and order columns to nullable dtypes when synthetic
  rows introduce missing values; `update_features` protects `label`, `groups`,
  and `order` and prunes stale `kinds`; and `_validate_groups` deduplicates
  group columns.
* `Experiment.apply` ensures `NaN` scores never beat finite scores, handles
  `n_jobs in (None, 1)` cleanly, and fixes `Experiment.tabulate()` for empty
  scores or a metric named `"score"`.
* `Project.create` deep-copies its `idea` before mutating it; `Project.export`
  validates switches and `replication_format` before writing files, exports
  `regression_table` even when `predictions` is `None`, and inspects nested
  nodes for model-specific techniques. `Project.winning_settings()` now also
  pins the best hyperparameters from single-model searches (not only
  experiments), handles `'n_jobs'` and `{worker}_parameters`, preserves
  winning model-specific settings, and recursively converts plain values.
* `Clerk` and `workspace()` resolve `~` and relative paths consistently and
  respect `nagata` format aliases; `Findings` uses `train_rows`/`test_rows`
  and formats non-numeric metrics safely.
* `utilities.gpus()` returns fresh dict copies and checks `cuDeviceGet` first;
  `utilities.import_tool` avoids misattributing internal `ModuleNotFoundError`
  failures to missing extras; `utilities.quote_bare_values` handles prefixed
  string literals, `nan`/`inf`, unknown comparison columns, and non-string
  column names; and `utilities.unwrap_categorical` standardizes safe
  categorical unwrapping across modules.

### Assumptions, Pretests & Audits

* `box_tidwell_test` automatically shifts non-positive continuous features by
  `1 - min(x)` and filters non-finite values so linearity of log-odds is
  checked on centered and negative predictors instead of being skipped.
* `breusch_pagan_test`, `first_stage_test`, `reset_test`, and `little_test`
  use matrix rank for degrees of freedom and handle constant, collinear, or
  non-finite columns safely.
* `brant_test` remaps category codes contiguously and uses PSD
  eigendecomposition; `ParallelTrends` handles binary string treatments;
  `schoenfeld_test` handles all-tied event times; `ProportionalOdds` and
  linearity checks align rows positionally without column-name collisions;
  `IndependentErrors` reports the failing test's statistic and p-value; and
  `_standardized` avoids 1D crashes.
* `Pretest.apply(techniques = [...])` now returns an empty table instead of
  running all pretests when the requested techniques declare no conditions.

### Models, Validators, Metrics & Preprocessing

* New `logit_encode` encoder (`amos.encoders.LogitEncode`) wraps
  `LogitEncoder` from [logit-encode](https://WithPrecedent.github.io/logit-encode),
  which replaces each category with its log odds, coefficient, or marginal
  effect from a logit model of a class label (binary or multiclass). Training
  rows are cross-fitted to limit leakage. `auto_encoder` screens it out
  unless the label is classes. `logit-encode` joins the `encoders` extra.
* `Model.apply(..., scoring = ...)` now accepts `amos` metric names (such as
  `"rmse"`, `"matthews"`, and `"concordance"`) in addition to scikit-learn
  scorer names. Hyperparameter searches exclude `column_parameters`,
  `cat_features`, and `hidden_layer_sizes` from search spaces, squeeze 2D
  `(N, 1)` predictions, shuffle `search_folds` deterministically with
  `item.seed` while excluding `item.synthetic` rows from validation splits,
  restore Optuna verbosity, use nullable `'Int64'` ranks, log GPU fallback
  warnings after CPU fitting succeeds, and record unwrapped parameters for
  `LabelCoded` models.
* `Bambi` no longer auto-injects `item.groups[0]` when a custom `formula` is
  supplied; `Gpboost` declares `'binary_label'` in `needs` and guards empty
  `coordinates = []`.
* Model adapters (`Statsmodel`, `FixedEffects`, `ProportionalHazards`,
  `BayesianMixedModel`, `BayesianAdditiveTrees`, `GaussianProcessBoosting`)
  add `eq = False`, scikit-learn tags, `_estimator_type`, and `score()`, align
  `FixedEffects.coef_` and `ProportionalHazards.predict`, replace unpivoted QR
  in `_collinear` with exact left-to-right Modified Gram-Schmidt on the
  compact block-QR factor, fix `GaussianProcessBoosting` `np.integer` seeds
  and `gp_parameters` merging, fix `BayesianMixedModel` multi-dimensional
  coefficient extraction and intercept/regex handling, and guard
  `BayesianAdditiveTrees` `HalfNormal` NaNs and Poisson `exp` overflow.
* `concordance_index` is rewritten from `O(N^2)` to an exact `O(N log N)`
  Fenwick-tree algorithm handling ties and `NaN` values; `Metric._observed`
  honors `pos_label` overrides, `Metric._prepare` passes binary `labels` for
  single-class folds, and `F1` sets `zero_division = 0`.
* `LeaveOneOut` and `CatBoost` encoders avoid training target leakage during
  `transform`; multiclass target encoders wrap estimators in
  `PolynomialWrapper`; `ColumnWise` handles single-string `columns`, sparse
  matrices, and 1D outputs; `IterativeImpute` and `KnnImpute` select all
  numeric predictors for multivariate imputation; `SimpleImputer`s set
  `keep_empty_features = True` and `ModeImpute` calls `infer_objects()`;
  `Sampler` guards unsplit datasets and uses exact `sample_indices_` for
  `enn_`/`tomek_`; and `GroupSplit` and `Validator` handle missing groups,
  nullable dtypes, `n_jobs in (None, 1)`, 2D predictions, and `Cox` CV.

### Auto, Pipelines, Evaluators, Inferers & Plots

* **Breaking:** `auto.profile()` now treats only ordered categorical labels
  (`pd.CategoricalDtype(ordered = True)`) as ordinal (rather than any integer
  label) and computes row counts, missingness, and class balance on full real
  training rows before subsampling. `AutoImputer`, `AutoSampler`, `_best`,
  `_cross_validate`, `_evaluators`, and `_model_plots` handle `NaN` scores,
  tie-breaking, missing `imblearn`, stripped search parameters, `model_kind`,
  and non-finite values safely.
* **Breaking:** Statistical inference pipelines (`_REFERENCE_LEVEL`) now
  restrict `auto_encode` to `['one_hot', 'count', 'date_parts']`.
  `cox_regression` uses `concordance` for CV and scorecard evaluation, and
  `pipelines.expand()` fixes stage-specific pipeline override precedence.
* `PCA(standardize = False)` now scales unstandardized eigenvalues by
  `rows - 1` (`ddof = 1` sample covariance) and drops non-finite/missing rows
  before checking variance in both `PCA` and `FactorAnalysis`; `Conformal`
  uses `validators._columns`, real training rows, and raises
  `IncompatibleTechniqueError` for classifiers without `predict_proba`;
  `ShapImportance` averages `|SHAP|` across all classes for multiclass models,
  groups `_explain_given` by unique fixed-effect combinations, and tracks the
  fitted model id; `FeatureImportance` drops collinear features consistently
  for aligned `FixedEffects`; `Scorecard` ranks `NaN` last, requires at least
  2 groups for fairness metrics, and catches per-metric `ValueError`; and
  `RegressionTable` aligns bootstrap confidence intervals and p-values via
  normal-theory CIs, resamples with `validators._resampled`, and honors
  explicit `validator` arguments and missing `cv_*` metrics.
* `inferers._numbers` preserves `NaN` and nullable booleans; Tigramite
  `_links` normalizes reversed contemporaneous (`<--`, `<-o`) edges so `cause`
  is always at the tail; `DifferenceInDifferences` guards 2-period `[1, 2]`
  coding and missing unit IDs and returns event-study tables via
  `Inference.tables`; `PotentialOutcomes` vectorizes level coding in `O(N)`
  and handles numeric/string level arguments consistently; and `Dowhy`
  computes bootstrapped uncertainty in a single pass.
* Plots serialize global `matplotlib`/`pyplot` state mutations with a
  re-entrant lock (`_PLOT_LOCK`), validate explicit `source` tables in
  `ImportancePlot`, accept single-string `columns`/`features`, handle integer
  column names and `±inf` values, cap discrete `DistributionFits` grids to
  prevent OOM, guard empty `PairPlot`, switch `'C3'` (yellow in `'bright'`) to
  `'C1'` (red) in `PredictionIntervals` and `SearchPlot`, add a legend to
  `SearchPlot`, set `starts_at_zero = 'y'` on `ScreePlot`, fix
  `PartialDependence` for 2-way pairs and integer dtypes, guard `ActualVsPredicted`
  and `ResidualPlot` against classifiers with seeded subsampling, use real
  training rows in `LearningCurve`/`ValidationCurve`, invalidate cached SHAP
  explanations when the model changes, guard nullable `pd.NA` in
  `ShapGroupDifference`, and skip unnecessary full SHAP computation in
  `ShapPartialDependence` when `feature` is given.

### Wrangling Details

* `CleanNumbers` parses accounting parentheses `($1,234.50)` as negative
  numbers, negative currency `-$1,234.50`, Unicode minus `−5`, and empty
  `decimal`; `CleanBooleans` handles nullable `NA` and custom numeric
  mappings; `CleanDates` falls back to UTC on mixed timezones and protects
  integer years; `RenameColumns` handles swapped/chained renames and updates
  `order`; `LoadFile` returns `.txt` files as a 1-row `DataFrame({'text': ...})`;
  `Merger` prefixes colliding non-key columns when `prefix` is set with
  `columns = None` and preserves 64-bit ints and tz-aware/wide-range dates;
  `SaveData` writes `.joblib` files atomically and rolls back `history` on
  errors; and `GroupRows`, `Coalesce`, `MapValues`, `HtmlToText`, `DropConstant`,
  `DropDuplicates`, `KeepColumns`, and `Shaper` guard edge cases and reserved
  argument names.

### Tooling, CI & Tests

* Removed tracked `,python-version`, added `src/amos/py.typed`, removed
  `fix = true` from Ruff config, added `python_version = "3.11"` to mypy,
  scoped coverage to `amos`, cleaned up `pyproject.toml`, `ci.yml`,
  `dependabot.yml`, `mkdocs.yml`, and `README.md`.
* Fixed `tests/test_main.py` to scan `src/amos` recursively (`.rglob('*.py')`),
  replaced `os.chdir` with `monkeypatch.chdir` across test files, and added
  24 targeted regression tests in `tests/core/test_audit_regressions.py`.
* Docs: regenerated the technique catalog and assumptions page; documented
  `download`'s `allow_unsafe`, `amos` metric names as a model's `scoring`,
  and the inference pipelines' encoders; and moved `Clerk`'s inherited
  `framework` out of its Args so `mkdocs build --strict` passes.
* Tests follow the new behavior: the GPU tests clear the cache of
  `utilities._gpus`, the GPU fallback is only reported once the CPU fit
  works, and the mlxtend parity test uses the seeded, shuffled folds of
  `search_folds`.
* `mypy` passes with NumPy 2.5's type stubs (on Python 3.14), which reject
  `ndarray.max()` and `ndarray.argmax()` without arguments; `np.max` and
  `np.argmax` are used instead.

## 0.10.3

* `gpboost` is a new model, which wraps GPBoost (now in the `boosting`
  extra): gradient boosting whose trees are fitted together with a random
  intercept for each level of "groups" (the dataset's first group by
  default) and, if "coordinates" names columns, a Gaussian process over
  them. It regresses with the "gaussian" likelihood (or another, such as
  "poisson") and classifies two classes with "bernoulli_logit" (or
  "bernoulli_probit"). Rows of groups that it has not seen are predicted
  with their random effects at zero, and the variances of the random
  effects are stored in `tables` as "gpboost_random_effects". The
  `GaussianProcessBoosting` adapter gives GPBoost the scikit-learn
  interface, so `gpboost` can be searched and criticized like any model:
  given only the features (as permutation importance gives it), it
  predicts from its trees alone.
* `gpboost_classification` and `gpboost_regression` are new pipelines,
  which split by group, leave missing values for GPBoost, and search its
  learning rate and tree size.
* `bambi` is a new model, which wraps Bambi (in the new `bayesian` extra,
  on Python 3.12 and later): a Bayesian regression that PyMC samples, by
  default of the label on every feature with a random intercept for each
  level of "groups" (the dataset's first group), or of any "formula" in
  Bambi's syntax. It classifies two classes with the "bernoulli" family and
  regresses with "gaussian" (or another "family"). The posterior mean,
  standard deviation, and 95% credible interval of each coefficient are
  stored in `tables` as "bambi_coefficients", and those of the standard
  deviations of the random effects as "bambi_random_effects". The
  `BayesianMixedModel` adapter gives it the scikit-learn interface, and
  keeps its posterior (not Bambi's model, which cannot be pickled).
* `pymc` is a new model, which fits Bayesian additive regression trees
  (BART) with PyMC and pymc-bart (also in the `bayesian` extra): "m" small
  trees (50 by default) whose posterior is sampled, with the "bernoulli"
  likelihood for two classes and "normal" (or "poisson") for numbers. Its
  importances are the share of its trees' splits on each feature. The
  `BayesianAdditiveTrees` adapter keeps the sampled trees, so the model can
  be pickled, and predicts the mean of every posterior draw.
* `bambi_classification`, `bambi_regression` (both split by group),
  `pymc_classification`, and `pymc_regression` are new pipelines.
* Classifiers are now compared by the Matthews correlation coefficient
  wherever amos chooses how: the scorer of a model's search (which was the
  model's own score, usually accuracy), the pipelines' searches and the
  `classification` pipeline's criterion (which were balanced accuracy),
  `auto_model`'s default metric (balanced accuracy), and the default
  scorer of the model-based selectors, permutation importance, and the
  learning and validation curves (accuracy). A high MCC needs a high
  sensitivity, specificity, precision, and negative predictive value
  (Chicco and Jurman, BioData Mining 16, 4, 2023,
  https://doi.org/10.1186/s13040-023-00322-4). `utilities.default_scorer`
  returns the scorer for a task, and the advanced guide explains the
  choice. The scorecard of a classifier also reports `matthews` by default,
  after `balanced_accuracy`.
* Plots keep their SciencePlots styles ("science, nature" by default) after
  Bambi or PyMC is imported. Importing them imports arviz_plots, which
  reloads matplotlib's library of styles and so dropped SciencePlots'
  styles: amos now registers them again when they are missing.
* The README's scorecard and importance plot are drawn again, with the
  `matthews` column and the drops in MCC that permutation importance now
  measures.

## 0.10.2

* Savers are a new genre of the wrangler (`amos.savers`, with the base
  class `amos.Saver`), which save the dataset at their point in a workflow
  and pass it on unchanged, so that a later run can go on from there.
  `save_data` saves the whole `Dataset` (with its split, fitted tools,
  model, tables, figures, and history) in a joblib file, and its data as a
  table (parquet by default, or any format of the clerk set by
  "table_format", or none). The files go in the clerk's interim folder,
  named for the project and the saver (such as "cancer_save_data"), unless
  "folder" or "file_name" says otherwise. In a branch of an experiment, the
  label of the branch is added to the file name, so every branch is saved,
  in parallel runs too (the branch's label is part of
  `base.WorkflowState`).
* A file that holds a saved `Dataset` can be passed as a project's `item`,
  loaded by a loader (such as `load_file`), or given to `Dataset.create`,
  and the dataset goes on from where it was saved, history and all.

## 0.10.1

* The README's table of techniques lists the pretests (in the analyst) and
  the audits (in the critic), and its list of extras notes that
  `check_stationarity` needs the `statistics` extra.
* `load_chunks` is a new loader, and `amos.loaders.read_chunks` the
  function behind it, for CSV files too large to load at once (such as bulk
  files of court records of many gigabytes, compressed with bzip2). They read
  a block at a time with pyarrow on every core, decompress bzip2 on every
  core with indexed_bzip2 (and gzip, xz, and Zstandard as they read), and
  keep only the chosen `columns` and the rows whose values are in `keep` or
  that match `where`, with options for the file's dialect (such as
  `escape_char`), `block_size`, and progress in the log. A URL is read as it
  arrives or downloaded first.
* `download` can find its file by the words of a link on a web page
  (`link`), check that a downloaded zip archive has a file that matches a
  pattern before saving it (`required_member`), resume a download that
  stopped (`resume`), and take a `session` (anything with a `get` method
  like a `requests.Session`). The tools behind it are public in
  `amos.loaders`: `download_file`, `download_linked_file`, `page_links`,
  `find_links`, and `open_session`.
* **Breaking:** downloads use `requests`, so a failed one raises
  `requests.HTTPError` rather than `urllib.error.HTTPError`.
* `html_to_text` is a new munger, and `amos.mungers.html_to_text` a function,
  that converts HTML or XML to plain text, with the tags and classes whose
  text is left out (`skipped_tags` and `skipped_classes`) and the tags that
  start lines (`block_tags`) as parameters.
* pyarrow, indexed-bzip2, and requests are now required, so the `polars`
  extra installs only Polars.
* The docstrings of the new modules follow pydoclint's rules, so the checks
  of continuous integration pass.
* Continuous integration uploads test coverage to Codecov, for the README's
  coverage badge. The tests draw figures with matplotlib's Agg backend, so
  they do not need Tk, and the guide's example of `load_chunks` gives the
  same output on Windows.

## 0.10.0

* Techniques name what they **assume** about the data in `assumptions` and
  what they **need** from it in `needs` (such as `Linear.assumptions =
  ("linearity", "normal_errors", ...)`). Each name is a subclass of
  `amos.Assumption` or `amos.Need` (in the new `amos.conditions`,
  `amos.assumptions`, and `amos.needs` modules), so a user can add their
  own. Models, imputers, samplers, and inferers have them.
* **Breaking:** `amos.models.ModelTraits` and `Model.traits` are gone. What
  a model assumes and needs are its `assumptions` and `needs`, and the rest
  are attributes of the model: `package`, `complexity`, `min_rows`,
  `max_rows`, and `max_features`. `Model.counts` is the `count_label` need.
* Pretests are a new genre of the analyst (`amos.pretests`), which check
  assumptions and needs before a technique is applied: `check_normality`,
  `check_multicollinearity`, `check_linearity` (RESET, or Box-Tidwell for
  two classes), `check_scales`, `check_dispersion`, `check_features`,
  `check_label`, `check_sample_size`, and `check_assumptions`, which runs
  every pretest that the workflow's techniques need.
* Audits are a new genre of the critic (`amos.audits`), which check a
  fitted model's assumptions from its errors: `audit_residuals` (normal
  errors), `audit_errors` (constant variance, by Breusch-Pagan),
  `audit_independence` (Breusch-Godfrey and Durbin-Watson in the dataset's
  order, and the intraclass correlation within its groups), and
  `audit_assumptions`, which runs every audit that the model needs.
* More pretests test the assumptions of imputers, ordinal models, and
  inferers: `check_missingness` (missing completely at random, by Little's
  test), `check_proportional_odds` (Brant's test), `check_overlap` (the
  propensity scores of a treatment), `check_instrument` (the first-stage F
  statistic of an instrument), `check_parallel_trends` (the trends before a
  treatment), `check_continuity` (a density test at a regression
  discontinuity's cutoff), and `check_stationarity` (the augmented
  Dickey-Fuller and KPSS tests). `audit_proportional_hazards` applies
  Grambsch and Therneau's test to a fitted `cox` model. The pretests of an
  inferer read its parameters (such as its "treatment"), and a pretest step
  passes its own parameters to them. Some of these assumptions can only be
  tested in part (such as the relevance, but not the exclusion, of an
  instrument), and three cannot be tested at all (`unconfoundedness`,
  `causal_sufficiency`, and `missing_at_random`).
* amos runs the pretests of a technique just before it is applied, records
  them in the dataset's "assumptions" table and `history`, and does what the
  new "assumption_violations" setting of the "general" section says when
  one fails: "warn" (the default), "raise" an `amos.AssumptionError`,
  "ignore" it, or "skip" the branch of an experiment. A hard need (such as
  no missing values) always raises, or leaves the branch out.
* An experiment's comparison table has a "violations" column when a branch
  did not meet an assumption, and lists the branches it left out. The
  `Findings` report ends with the assumptions that were not met.
* `auto_evaluator` applies `audit_assumptions` to a regression whose model
  makes assumptions that only its errors can test (such as `linear` and
  `ols`), and the pipelines of least squares and statistical models include
  it. An `AssumptionError` from an evaluator is raised, not left out.
* `auto_model` screens models with the same pretests, so it now also rules
  out models whose label is not linear in the features, and statistical
  models (such as `logit_sm`) with collinear features.
* The "general" section can set an `order`: the column that puts the rows
  in order (such as a date), which is not a feature.
* A new page of the documentation, Assumptions, lists every assumption and
  need (with the tests that decide each, or whether it cannot be tested),
  and those of each technique.

## 0.9.0

* The source follows the stages of a project. `src/amos` has a folder for
  each stage (`wrangler`, `explorer`, `analyst`, `critic`, and `artist`),
  each with a package for each of its steps (such as
  `amos/wrangler/cleaners`), and a `core` folder for what every stage
  shares (`base`, `workers`, `pipelines`, `interface`, `reports`, `clerks`,
  `metrics`, `auto`, `options`, and `utilities`). Each step keeps its base
  class in `_base.py` and its techniques in private modules, grouped by
  theme or by the package they wrap. Every step and core module is still
  imported from `amos` itself (such as `amos.cleaners.CleanBooleans` or
  `amos.base.Dataset`), and techniques are still named by those paths, so
  settings, records, and pickles are unchanged.
* **Breaking:** the `transformers` module is split into a step for each of
  its genres: `amos.imputers`, `amos.scalers`, `amos.encoders`,
  `amos.mixers`, and `amos.reducers` (for example, `amos.scalers.Standard`
  rather than `amos.transformers.Standard`). `amos.transformers` keeps only
  the base class, `Transformer`, and `ColumnWise`. Names in settings (such
  as `standard`) are unchanged.
* The API reference lists the core modules, then the steps of each stage in
  the order of a project. Metrics and choosers are documented in
  `amos.core.metrics` and `amos.core.auto`.
* The tests are in a folder for each stage, like the source, and the tests
  of the transformers are split by step.
* Two of the new private modules no longer end with a blank line, which
  failed the pre-commit check in CI.

* Parsers are a new genre of the wrangler (`amos.Parser`), for techniques
  that find information in the text of a dataset and make columns of it.
  Each kind of search for a regular expression is a parser of its own, which
  settings can name with a `pattern` (or a list of them), the `column` to
  search, the `name` of the column to make, a `value`, and `flags`:
  `parse_flags`, `parse_counts`, `parse_category`, `parse_categories`,
  `parse_match`, `parse_matches`, `parse_split` (into any number of
  columns), `parse_names`, `parse_fields` (a column for each labeled
  section, such as "AUTHORS:"), and `parse_replace`. They are pattern
  parsers (`amos.PatternParser`). A pattern with named groups (such as
  "(?P<year>\d{4})") makes a column for each group in `parse_match` and
  `parse_matches`. For the parsers that write a value, `pattern` can map
  patterns to their values, and `parse_category` takes a `default` for text
  that matches none. `column = "*"` searches every column of text, and
  `separator` sets what separates several values in a cell (also a column
  of rule files).
* `parse_all` (`amos.parsers.ParseAll`) applies a rulebook: an ordered list
  of rules from CSV files (or `dict`s in settings), each of which is one of
  those searches, named by its kind (`flags`, `counts`, `category`,
  `categories`, `match`, `matches`, `split`, `names`, `fields`, or
  `replace`). Each rule searches every row at once, and the columns that a
  rulebook makes are added all at once. A subclass of `ParseAll` that sets
  its `rules` is a named rulebook: a technique of its own (such as
  `parse_federal`) and a name that settings and other rulebooks can use
  (`rules = federal`). CSV files in an older layout of rules are read as
  they are.
* Every pattern parser is a kind of rule, named for its class without
  "Parse" (`ParseInitials` is "initials"), so subclassing `PatternParser` is
  all it takes for rulebooks to name a parser of your own in their "kind"
  column. Its `rule_aliases` give the kind other names.
* **Breaking:** `amos.register_value_map` is gone. A subclass of `MapValues`
  sets the map or function of each column in its `value_maps`, and settings
  name the subclass (such as `map_race_codes`). Without "columns", it maps
  every column of `value_maps` that is in the data.
* The mungers that searched text for patterns (`flag_patterns`,
  `count_patterns`, `map_patterns`, `extract_pattern`, `extract_all`,
  `split_text`, and `replace_text`) are gone: use the parsers instead.
* The regular-expression helpers that mungers and parsers share are in a
  private module, `amos.wrangler._patterns`, and mungers and parsers share the check
  that they keep the rows and every column.
* `parse_numbers`, `parse_dates`, and `parse_booleans` are now cleaners named
  `clean_numbers`, `clean_dates`, and `clean_booleans`
  (`amos.cleaners.CleanNumbers`, `CleanDates`, and `CleanBooleans`). They
  work as before, but settings must use the new names, and the old names and
  classes in `amos.mungers` are gone. Mungers now hold only techniques that
  change or add to the data already in a dataset in other ways.
* `download` also downloads OpenML datasets: a source that is not a URL is
  the name (such as "credit-g") or id (such as 31) of one. The `openml`
  loader (`amos.loaders.Openml`) is gone, so settings must use `download`.
* `load_files` (`amos.loaders.LoadFiles`) loads a batch of files (a folder, a
  pattern of paths, or a list of paths) into one table, reading them at the
  same time in threads. Files of tables add their rows, and files of text
  (such as ".txt" files) add a row each, with the text in a "text" column, so
  a batch of documents can be worked on all at once. Each row names its file
  in a "file" column.
* Loaders read plain-text files in UTF-8 (unless "encoding" names another),
  rather than in the computer's default encoding, which garbled accented
  letters on Windows.
* A cleaner's entry in `history` has "changed", the columns whose values or
  type it changed, when it keeps the rows and changes at least one column.
* The API reference no longer shows the "Contents:" lists of module
  docstrings (a griffe extension, `docs/scripts/hide_contents.py`, removes
  them when the documentation is built). Each module's page starts with its
  path and a table of its classes instead, and each heading and table of
  contents entry is labeled with its kind.
* Clearer docstrings: the summary of each technique says what it does (such
  as "Fits a random forest." or "Plots the label against the model's
  predictions."), genres are described as base classes, and public
  docstrings no longer point to private names. The technique catalog is
  regenerated from the new summaries.
* The examples in the docstrings and the guides use a variety of subjects
  (such as customers, patients, schools, stores, and research papers) rather
  than mostly courts and judges, and the parsers describe the older layout
  of rule files in general terms.

## 0.8.1

* A test that runs for more than 10 minutes now fails (with pytest-timeout,
  a new development dependency) and prints the stack of every thread, and a
  CI test job stops after 30 minutes. Some macOS jobs had deadlocked near the
  end of the tests and held their runner for GitHub's limit of 6 hours.
* CI's macOS jobs make every package load Homebrew's OpenMP, by linking the
  copies that scikit-learn and diptest bring to it. With scikit-learn's copy
  and Homebrew's (which lightgbm and xgboost use) in one test process,
  lightgbm sometimes deadlocked or crashed. The new timeout named the test.
* `amos` requires chrisjen 0.5.0 and bobbie 0.5.0, and calls their public
  helpers (such as `chrisjen.utilities.listify_names` and
  `bobbie.options.file_type`) directly. The wrappers of them in
  `amos.utilities`, which fell back to their private names in earlier
  versions, are gone.
* Fixed the deployment of the documentation and the creation of releases,
  which 0.8.0 broke by giving every job of the CI workflow read-only
  permissions. The workflow is still read-only by default, and only the jobs
  that deploy the documentation and create releases can write.
* A scorecard (and a validator's default metrics) leaves out, with a logged
  warning, any default metric whose optional package is not installed, so
  `Project.export` no longer fails at the scorecard after saving every table
  and figure when fairlearn is missing. A metric named in "metrics" still
  raises an `ImportError` if it cannot be imported.
* A scorecard adds the fairness metrics by default only if the dataset's
  first `groups` column has at most `Scorecard.fairness_limit` (20)
  distinct values, such as race or court. Groups that keep a case's rows
  together (with thousands of values) are no longer compared. Name the
  fairness metrics in "metrics" to compare more groups.

## 0.8.0

* Fixed the defaults that `options` documents as changeable: the test size
  of splitters, the timeout of `download`, the threshold of
  `auto_categorize`, the style and colors of plots, and the data and studies
  folders of a `Clerk` are now read from `options` when they are used, so
  setting `amos.options._DEFAULT_TEST_SIZE` (for example) takes effect.
  Before, each was fixed when `amos` was imported.
* `Project.apply` no longer changes a `Dataset` that it is given: its label,
  task, seed, groups, and switches are filled in on a copy.
* `Dataset.model_name` is the name of the technique that fitted the
  dataset's model. Each model marks its entry in `history` with "role"
  ("model"), which the choosers, the model-specific techniques, and the
  regression table use to find it (each found it its own way before).
* `Dataset` has the public `train_rows`, `test_rows`, and `real_train_rows`
  (the training rows that a sampler did not make up) and `require_label()`,
  in place of the private `_train_rows()`, `_test_rows()`, and
  `_require_label()`.
* **Breaking:** an `Inferer` writes `infer`, which returns an
  `amos.Inference` (the table of estimates, the fitted estimator, and any
  other tables and details to record), and `Inferer.apply` adds it to the
  dataset as an `Evaluator` adds its table. A custom inferer that wrote
  `apply` should write `infer` instead.
* What each model needs from the data and assumes about it is its `traits`
  (an `amos.models.ModelTraits`), which `auto_model` reads, rather than a
  table in `auto`. A model's tasks are the keys of its `tools`.
* Each chooser names the steps that "auto" stands in for it in
  (`step_names`), and "auto" finds the choosers by their `chooses`, so a
  package built on `amos` can add one.
* `Scorecard.metric_names` (a class method) returns the metrics of a
  scorecard, which validators use by default.
* Warnings from `amos` have their own category, `amos.AmosWarning` (a
  `UserWarning`), so they can be filtered apart from those of other
  packages.
* An `Experiment` and a validator take `n_jobs`, which applies that many
  paths (or fits that many folds) at once, each in its own process. It is 1
  by default, as before. `joblib` (which scikit-learn requires) is now a
  dependency of its own.
* The extras named in the message for a missing package, and the packages
  whose versions `Project.export` records, are read from `amos`'s own
  requirements, so they no longer drift from `pyproject.toml` (camina,
  nagata, networkx, optuna-integration, and pyarrow were missing from the
  record). `options._RECORDED_PACKAGES` is gone, and `options._EXTRAS` only
  lists the packages that another package's extra installs.
* `plots`, `evaluators`, `inferers`, and `models` are packages of smaller
  private modules (such as `plots._shap`). Every name is imported from the
  same place as before (such as `amos.plots.RocCurve`).
* `amos` uses the helpers that `chrisjen` and `bobbie` now make public
  (through `amos.utilities`, which falls back to their private names with
  the released versions), rather than their private names.
* Faster: `accepted_parameters` builds a default instance of each class
  once (rather than at each fit), and the bookkeeping of a sampler's rows
  is vectorized. Shared helpers replace copies in several modules, every
  function's docstring has all of its sections, and CI runs the tests in
  parallel with read-only permissions.

## 0.7.2

* Explorers that test the distribution of each column (every column, unless
  "columns" names some), with the usual test of each at a significance
  level of "alpha" (0.05 by default): `is_normal` (Shapiro-Wilk, or
  D'Agostino and Pearson's test beyond 5,000 values), `is_log_normal` (the
  same test of the logarithms), `is_left_skewed` and `is_right_skewed`
  (D'Agostino's test of skew), `is_poisson` and `is_binomial` (chi-square),
  `is_uniform` (chi-square for whole numbers, Kolmogorov-Smirnov
  otherwise), `is_exponential` (Anderson-Darling), `is_student` and
  `is_beta` (Kolmogorov-Smirnov against the fit by maximum likelihood),
  `is_bernoulli` (every value is 0 or 1), and `is_bimodal` (Hartigan's dip
  test, with tied whole numbers spread evenly first). Each makes a table
  with a boolean for each column, which is false for a column that is not
  numeric or boolean or has fewer than 8 values. A binomial distribution's
  number of trials is "trials", or by default the number that makes the
  values most likely.
* `distributions` names the distribution of each column: the one with the
  lowest AIC that passes its test (or "none"), the "closest" one by AIC
  whether or not it passes, and the direction of the "skew". Continuous
  distributions are compared with discrete ones on whole numbers by the
  probability within half of each value, and a bimodal distribution (a
  mixture of two normal distributions) is considered only when the dip test
  finds more than one peak.
* The `distribution_fits` plot draws each numeric column's histogram (or
  bars, for whole numbers) with the counts that a fitted distribution
  expects, which the new explorers draw with `visualize`.
* `describers` has the functions that they use: `fits_distribution`,
  `fit_distribution`, `best_distribution`, and `is_skewed`. Student's t
  distribution is fitted with the gradient of its likelihood, which takes
  about a second for a million values, rather than SciPy's own `fit`.
* The "statistics" extra installs diptest, for `is_bimodal`
  (`distributions` leaves out a bimodal distribution, with a warning, if it
  is not installed). SciPy 1.17 or later is required, for the p-values of
  the Anderson-Darling test.
* A "Pipeline Chart" page in the user guide, after the technique catalog,
  shows the steps of every named pipeline side by side: the techniques of
  each step of the analyst, critic, and artist of the pipelines for studies,
  and the steps, search, validator, and extra plots of the pipeline of each
  model, grouped by the model's family (with buttons that show the
  pipelines of one task). `docs/scripts/pipeline_chart.py` draws it from
  `PIPELINES` when the documentation is built, so it is never out of date.

## 0.7.1

* The statsmodels models need far less memory and time for millions of
  rows. `Statsmodel` makes its features floats in one array (by columns),
  which statsmodels shares rather than copies, instead of copying every row
  as it makes them floats, adds the constant, and leaves out collinear
  features. It finds the collinear features from one QR decomposition made
  a block of rows at a time, instead of a singular value decomposition of
  every row for each feature (the same features, by the same tolerance),
  and the discrete models (such as `logit_sm`, `mnlogit`, and `poisson`)
  no longer check the rank of the features again. A multinomial logit of a
  million rows and 76 features is fitted in about a quarter of the time,
  with about two thirds of the memory. A feature named "const" now raises
  an error in a model with a constant, rather than pandas' error.
* Every model has a named pipeline of its own for each task that it can do,
  such as `random_forest_classification`, `random_forest_regression`,
  `ols_regression`, or `quantile_inference` (`fixest` has the panel
  pipelines). Each prepares the data as its model needs: features are
  scaled only for models that need it (standardized for penalized linear
  models, support vector machines, nearest neighbors, and neural networks,
  and made more normal for naive Bayes), missing values are left for the
  models that handle them, categories are encoded against a reference level
  for models with an intercept and no penalty, rare classes are weighted by
  the models that can weigh them and resampled for the others (but not for
  models for inference), models that overfit without tuning search for
  their best settings, nearest neighbors keep the 20 features most related
  to the label, and a neural network stops early. The critic and artist
  choose among the evaluators and plots that explain the model's family
  best, such as SHAP values for trees, the diagnostics of a model's
  assumptions for models for inference, a learning curve for a neural
  network, and survival curves for a Cox model. The technique catalog lists
  every pipeline with its steps.
* `Pipeline` has `grouped`, for a model that needs the dataset's groups
  (`gee`, `mixedlm`, and `binomial_bayes_mixedglm`), and `required` and
  `shared_with`, for parameters that the settings must give (such as the
  "event" of `cox`, which `survival_curves` is also given). `Pipeline.models`
  returns the models that a pipeline fits or chooses among.
* A model's parameters section (such as "xgboost_parameters") can name the
  "plots", "evaluators", and "inferers" to use when it is the dataset's
  model, such as the winner of a contest. In a project, they replace the
  techniques of those genres (and `auto_plot`, `auto_evaluator`, or an
  `auto` that chooses them) that the workflow applies after the model is
  fitted, so the critic and artist can suit whichever model won. A model
  that names none keeps the workflow's. Each replaced technique records the
  "model" and the techniques it was "replaced_by" in `history`, and the
  settings are not passed to the model as parameters. The new
  `Project.model_specific_techniques` holds them, built by `draft`, and
  `base.using_model_specific_techniques` applies them.
* `mnlogit` takes "reference", the class that its coefficients compare the
  other classes with (the first class, sorted, by default). A class matches
  if it equals "reference" or has the same text, so a reference read from a
  settings file matches a class that is a number. `Statsmodel.levels_` now
  puts the reference first, and its table of coefficients has a row for
  each feature and class other than the reference.

## 0.7.0

* A project whose workflow has an `experiment` or `contest` exports
  "{project}_replication.json" (such as "cancer_replication.json"), the
  settings of only the winning path, so another researcher can replicate the
  winner without trying every combination. The new
  `Project.winning_settings` returns them as an `Idea`, and the new
  `Project.export_replication` saves them alone, with a `folder`,
  `file_name`, and `file_format`. `bobbie` writes the file, in json (the
  default), ini, toml, yaml, or py: set "replication_format" in the "files"
  section, or pass `replication_format` to `export`. Each contest becomes a
  `flow` in which each step keeps only its winning technique, the parameters
  of the techniques that lost are dropped, a searched model gets the values
  its search chose (without "search", "cv", "n_iter", and "scoring"), and
  "pipeline" settings are dropped, since the pipeline is already filled in.
* Requires `bobbie` 0.4.0 or later, which writes settings files. The new
  `settings` extra (part of `all`) installs its writers for toml and yaml
  files. "environment.json" records the version of `bobbie`.
* Every explorer (describer) and critic (evaluator or inferer) takes
  `visualize` (false by default), which draws its table as a figure in the
  style of every plot and stores it in the dataset's `figures` under the
  technique's name, with "figure" in its entry in `history`. The new
  "visualize_explorers" and "visualize_critics" settings of the "general"
  section (and the `Dataset` fields and `Dataset.create` arguments of the
  same names) replace the `visualize` of every technique of their stage when
  they are set: true draws every figure and false draws none. They are not
  set by default, which leaves it to each technique (so nothing is drawn). A
  figure that cannot be drawn logs a warning and records "figure_error"
  rather than losing the table.
* New plots that draw those tables (and can be used by the artist):
  `association_rules_plot`, `bias_variance_plot`, `causal_graph` (tigramite's
  graph of the links of `pcmci`, `pcmci_plus`, and `lpcmci`),
  `classification_report_heatmap`, `distribution_plots`, `estimates_plot`
  (every model of a `regression_table`), `frequency_plots`,
  `loadings_heatmap`, `missing_bars`, `scorecard_plot`, `scree_plot`, and
  `weights_plot`. Each takes a "source" table and makes it if it is missing
  (except `causal_graph`).
* `correlation_heatmap`, `confusion_heatmap`, `fairness_plot`, and
  `prediction_intervals` take a "source" table to draw, `box_plots` takes
  `split = false` to draw one box for each column, and the new
  `Plot.make_figure` returns a plot's figure without adding it to the
  dataset (`Plot.apply` uses it).
* The axes of SHAP plots write numbers in full rather than in scientific
  notation, unless they are a million or more (see the new
  `options._SCIENTIFIC_LIMIT`). Small SHAP values were ticks of whole numbers
  beside a power of 10 (such as "1, 2, 3" and "1e-7"), and are now ticks such
  as "0.0000001", without a power of 10 or a number to add beside the axis.
* `causal_graph` lends its figure to `matplotlib.pyplot` while tigramite
  draws, as the plots of shap, mlxtend, and dtreeviz do, since tigramite
  draws its colorbars with `pyplot.colorbar`, which would otherwise leave an
  empty figure open in pyplot.

## 0.6.4

* A `regression_table` of an experiment with only one branch left (such as
  one that conserves memory, which keeps only the winner's dataset) names its
  column by the branch's model, not by its last step, which was the validator
  when the experiment had one.

## 0.6.3

* A technique that does not suit the model no longer ends the workflow of a
  `Project` or an `Experiment`. It raises the new
  `amos.IncompatibleTechniqueError` (a `ValueError`), so in a workflow the
  technique is skipped: a warning is logged, and its entry in `history` (and
  "history.json") has "skipped" and the "reason". An `Experiment` also lists
  what each path skipped in `Experiment.skipped` and in the
  "skipped_techniques" of its entry in `history`, since the datasets of other
  paths may not be kept. Choosers mark a skipped technique as not chosen. This
  covers `coefficient_plot` and `search_plot` without a table (unless "source"
  names one), `influence_plot`, `qq_plot` of a classifier, `decision_regions`
  of a regression, `shape_functions`, `tree_plot`, the `dtreeviz` plots, the
  curves of a model without probabilities, the plots that need a scikit-learn
  model, `bias_variance`, `explain_weights`, and `feature_importance`. Calling
  `apply` on one of these directly still raises the error, which is a
  `ValueError` even for the plots and `bias_variance` that raised a `TypeError`
  for a model that is not from scikit-learn. Code of your own can skip them in
  the same way with `amos.base.skipping_incompatible_techniques`.
* Validators free each fold's fitted model before fitting the next, which
  lowers the peak memory of cross-validating a large `fixest` model by about
  one fitted model. Validators that pool their folds (such as
  `leave_one_row_out`) free it without forcing a garbage collection, which
  would be slow for so many folds. The scores do not change.

## 0.6.2

* Requires `bobbie` 0.3.3 or later, so an ini list can go on over several
  lines and the rest of a line after a `#` with spaces on both sides is a
  comment.
* The label can be a column that the wrangler makes (such as with
  `derive_columns`). Until then it is pending: `Dataset` keeps its name
  rather than raising a `KeyError`, infers the task once the column is made,
  and raises an error if the label is used before. The new
  `Dataset.has_label` says whether the label is a column yet.
* Added `set_kinds`, a munger that gives each column a kind ("dummy",
  "categorical", or "numerical") in the smallest type that holds it exactly
  (`int8` for dummies, the "category" type, and the smallest integer or
  float type for numbers), and infers the kinds of the columns it is not
  given. A dummy with missing values raises an error, and a classified label
  of booleans becomes a dummy. The kinds are kept in the new `Dataset.kinds`,
  so a dummy is one of the dataset's `booleans`.
* `rename_columns`, `filter_rows`, and `derive_columns` take settings named
  for columns, so they need no mappings in an ini file
  (`state = state_abbreviation`, `state = not in ['GU', 'PR']`, and
  `minor = victim_age < 18`). A condition of `filter_rows` can start with a
  comparison, "not" and a value, or be a value or list.
* Words that are not columns in the conditions of `filter_rows` and the
  expressions of `derive_columns` are values, so text needs no quotes
  (`offender_race == B`). A word that is both a column and a value of the
  column it is compared to raises an error.
* `map_values` without "values" uses the map or function registered for each
  of its columns with the new `amos.register_value_map`.
* `frequencies` takes `columns = all`, which counts the categorical and
  boolean features, including the dummies of `set_kinds`.
* `interactions` takes formulas, such as `race = offender_race *
  victim_race`. Categorical columns make one categorical column of their
  combinations (such as "white_offender_black_victim"), numbers make their
  product, and both make the product for each combination.
* Groups of features can be the parameters of `feature_group` (such as
  `raw = a, b` in "feature_group_parameters"). A step that names
  `feature_group` then names each group in its place, so an experiment
  compares them as branches, and `always_use` in those parameters is kept by
  each group.
* Features listed as `always_use` in the "feature_groups" section of the
  settings are kept by every feature group (including a numbered
  `feature_group` with its own "columns"), so they are in every group's path.
  `always_use` is not a technique of its own, and other selectors are not
  affected.
* Metrics are no longer steps of a workflow. `Metric` is now a
  `chrisjen.Criteria` rather than an `Operation`, so it has no `apply` and is
  stored under "criteria" in the library instead of with the techniques.
  Name a metric as a worker's `criterion`, or in the `metrics` of a
  `scorecard` or validator; listing one among a worker's techniques raises a
  `TypeError` that says so. In Python, call `measure` for a score (it now
  uses the metric's own `parameters`, which a keyword argument overrides).

## 0.6.1

* Added selectors, a new genre of analyst techniques that keep some of the
  features and remove the rest (the new `selectors` module and `Selector`
  class), usually in a step of their own such as "select". `k_best`,
  `select_percentile`, `variance_threshold`, `sequential_selection`, and
  `exhaustive_selection` moved there from the reducers (their names in
  settings are unchanged, but their classes are now in `amos.selectors`, and
  the `Reducer` genre has only `pca_reduce`). New selectors wrap the rest
  of scikit-learn's `feature_selection` module: `select_fpr`, `select_fdr`,
  `select_fwe`, `generic_univariate`, `select_from_model`,
  `recursive_elimination`, `recursive_elimination_cv` (which adds a
  "{name}_search" table of the score of each number of features), and
  `sequential_selection_sk` (which needs no optional package). The
  selectors that fit a model take the name of a model in the library as
  their "estimator" (such as `random_forest`, which is built for the task),
  and a selector that would keep no features raises an error.
* Added feature groups: each group named in a new "feature_groups" section of
  the settings (such as `demographics = age, sex, race`) is a technique that
  keeps only its features, so an experiment can compare groups of features
  that you chose (`select_techniques = demographics, case_facts`). A listed
  column that has been encoded keeps the columns made from it (so "court"
  keeps "court_federal" and "court_state" after `one_hot`). The
  `feature_group` technique does the same with the features passed as its
  "columns".
* The scorecard of a dataset that did not come from an experiment lists its
  selectors as a step, including feature groups that are only in a
  project's own library (a technique that is not in `chrisjen.library` is
  listed under the "genre" in its history entry, if it has one).
* Requires chrisjen 0.4.2, camina 0.2.4, and nagata 0.2.1 or later, and the
  lock file uses the latest chrisjen, camina, nagata, bobbie, bunches,
  holden, miller, and wonka. All of them ship the `py.typed` marker, so the
  `mypy` override that followed their untyped imports is gone.
* The parameters of techniques (`base.GenericDict`) have `str` keys, as
  chrisjen now types them, and the casts of `Loader.build` and
  `Merger.build` are gone, since chrisjen's `build` returns the class it is
  called on.
* The axes of plots start at 0 (or end at 0, for negative numbers), unless
  they show something with no natural zero (the values of the features, the
  label of a regression or the model's predictions of it, or the parameters
  of a model in `search_plot` and `validation_curve`), or are axes of names,
  dates, a logarithmic scale, or a heatmap.
  The new "start_at_zero" parameter of every plot ("x", "y", "xy", or "")
  picks the axes (anything else raises a `ValueError`).
* The panels of a plot that measure the same thing share their ranges: the
  counts of `histograms` and `count_plots`, the scores of `search_plot`, and
  the contributions of `shape_functions`. In a `pair_plot`, each feature has
  one range, on the x axes of its column and the y axes of its row.
* The lock file uses category-encoders 2.11.2, coverage 7.17.0, fairlearn
  0.15.0, great-tables 1.1.0, mapie 1.6.0, markdown-exec 1.12.6,
  mkdocs-coverage 2.0.1, mkdocs-material 9.8.0, pandas 3.1.0, polars
  2.1.0, pre-commit 4.7.0, pyarrow 26.0.0, ruff 0.17.3, statsmodels 0.15.0,
  and uv 0.13.6, and the workflows use astral-sh/setup-uv 10.3.2.

## 0.6.0

* Added `Clerk` (in the new `clerks` module), a `nagata.FileManager` that is
  now the `clerk` of every `Project` and loader. It keeps data and results
  outside a project's code, in the "workspace" that holds the "code"
  folder: data in its "data" folder (or in a subfolder of it named by the
  new "data_subfolder" setting of the "files" section, such as
  "crime/nibrs"), and each run's results in its "studies" folder. The
  workspace is the folder that holds the nearest "code" folder above the
  current folder (or the current folder, if there is none), unless the
  `AMOS_WORKSPACE` environment variable or `options._DEFAULT_ROOT` names
  another. Before, a project kept its files in the current folder, so a
  project that relied on that should set "root_folder", "input_folder", or
  "output_folder" in its "files" section.

## 0.5.2

* Added named pipelines (the new `pipelines` module and `Pipeline` class).
  `pipeline = classification` in the "general" section (or the project's
  section) fills in the settings of the analyst, critic, and artist, so a
  study can be a label, a seed, and a pipeline. The pipelines are
  `classification`, `regression`, and `count_regression`, which compare
  models in an experiment, and `classification_inference`,
  `regression_inference`, `count_inference`, `panel_classification`, and
  `panel_regression`, which fit one model for its coefficients (without
  scaling or resampling, and with each category encoded against a
  reference level). Settings that you write win over the pipeline's, a
  worker's own section can name a pipeline for that worker, the pipeline
  sets "task" if it is not set, and the filled-in settings are in
  `Project.idea` and the exported "settings.json". Add a `Pipeline` to
  `pipelines.PIPELINES` to name your own.
* Added three choosers, which the pipelines use and "auto" now resolves to
  in steps named "impute", "encode", and "evaluate" (and in a worker named
  "critic"): `auto_imputer` fills missing values (with `iterative_impute`
  when many numeric values are missing, `median_impute` otherwise, and
  `mode_impute` for categories); `auto_encoder` encodes each categorical
  feature by its number of levels (`one_hot` for 15 or fewer, `target` for
  more with a label of two classes or a regressed one, `count` for a label
  of more classes, `tfidf` for free text, and `date_parts` for dates); and
  `auto_evaluator` applies the evaluators that suit the task and the model.
* `auto_model` knows the needs of `ols`, `logit_sm`, `probit`, and
  `mnlogit` (such as the number of classes), which it considers when they
  are named in "choices".
* Fixed `smote_tomek` and `smote_enn` marking every training row as
  synthetic, because they remove some of the original rows after adding
  rows. Validators then had no real rows to cross-validate, and choosers
  profiled none. Each row they keep that equals an original row is now
  real.
* Fixed `fixest` predicting missing values (and so a `scorecard` failing
  with "Input contains NaN") for rows whose level of a fixed effect has no
  estimate: a level that was not in the training rows, or one that
  pyfixest dropped (a singleton, or a level separated by having rows of
  only one class). Such a row is now predicted with that fixed effect at
  the average of its estimated levels. The estimates of the levels are in
  the model's `effect_levels_`. A `fixest` model can therefore be
  validated by `group_k_fold` (each held-out group is predicted with the
  average fixed effect), which used to fail with "could not predict".
* Fixed `permutation_importance`, `shap_partial_dependence`, and
  `decision_regions` failing for a model that needs columns besides its
  features, such as the fixed effects and cluster of a `fixest` model.
  `permutation_importance` and `shap_partial_dependence` hold those columns
  at each row's own values (as `shap_importance` does), and
  `decision_regions` holds them at their most common values in the real
  training rows (as it holds the other features at their medians).
  `permutation_importance` also works for models that are not scikit-learn
  estimators, which scikit-learn's scorers rejected.
* Fixed the report of a project saying that an experiment that conserves
  memory chose "the best of 1 paths". It now gives the number of paths
  compared.
* Inferers (such as `dr_learner` and `partially_linear`) now leave out the
  rows that a sampler (such as `random_over` or `smote`) added to the
  training rows, which counted some rows more than once and biased the
  estimates and their standard errors. The data is put back afterwards.

## 0.5.1

* Added a `conserve_memory` setting (from `chrisjen`'s new option for
  comparing workers), for an experiment's section or for every experiment in
  the "general" section. An experiment that conserves memory scores each
  combination as soon as it is tried and keeps only the best whole dataset
  so far, rather than every combination's dataset until the last one is
  done, which ran out of memory with many combinations of a large dataset.
  Its comparison table, scores, and branches are the same, but only the
  winner's branch has its whole `dataset`, so a `regression_table` has only
  the winner's model. `Experiment.outcomes` has the outcome of each
  combination (its label and group columns, predictions, probabilities, and
  metrics). Requires `chrisjen` 0.4.0 or later.

## 0.5.0

* A validator resamples only the model's features when it applies the
  analysis's samplers to each fold, and gives each copied row the other
  columns that the model needs (such as the fixed effects and cluster of a
  `fixest` model) from the row it copies, as a sampler does for the groups.
  Before, `smote` and the other samplers that interpolate numbers failed in
  a validator of a `fixest` model whose fixed effects were text.
* `shap_importance` (and the SHAP plots, which use it) explains a model that
  needs columns besides its features, such as a `fixest` model, by
  explaining each row with those columns held at its own values, so its
  SHAP values are the effects of its features given its fixed effects.
  Before, it failed because the explained rows had no fixed effects.
* `feature_importance` (and `importance_plot`) leaves out the features that
  a model dropped, such as the collinear features that pyfixest drops,
  rather than failing because there were fewer coefficients than features.

## 0.4.1

* `regression_table` takes "sets" of features (such as the dummy variables
  of one category, as "family, partner, stranger; under_12, teen" in
  settings), whose members' average marginal effects are each the change
  from the set's reference (every member 0) to that member alone, rather
  than from moving each dummy on its own, which made rows that cannot
  happen.
* Added techniques that wrap mlxtend, which the new `mlxtend` extra (and
  `all`) installs: `sequential_selection` and `exhaustive_selection`,
  reducers that search for the set of features with which a model (a
  logistic or linear regression, or "estimator") scores best in
  cross-validation, folding by the dataset's first group as a model's search
  does, and store the score of each set as "{name}_search";
  `association_rules`, a describer of which values (of the categorical and
  boolean columns, and of a classified label) tend to appear in the same
  rows; `bias_variance`, an evaluator that splits the model's expected loss
  on the test rows into its bias and variance; and `decision_regions`, a plot
  of the class that a classifier predicts across two features.
* Added dtreeviz's plots of decision trees, which the `explain` extra now
  installs: `tree_leaf_sizes`, `tree_leaf_distributions`, `tree_leaf_purity`,
  `tree_feature_space`, and `tree_prediction_path`. They draw a
  `decision_tree` or one tree of a `random_forest`, `extra_trees`, or
  `adaboost` model (and `tree_leaf_sizes` and `tree_leaf_distributions` one
  tree of an `xgboost` or `lightgbm` model), in the style of the other
  figures. dtreeviz's drawing of a whole tree is not wrapped, since it needs
  Graphviz and makes only SVG files; `tree_plot` draws one.
* `models.search_folds` returns the folds of a hyperparameter search (which
  `Model._folds` now calls), so that other techniques can fold by groups as
  a search does.
* Plots that draw with `matplotlib.pyplot` (shap's, and now mlxtend's and
  dtreeviz's) are lent their figure by `plots._lent`, which also keeps
  `pyplot.show` from opening a window while they draw.
* A model's hyperparameter search ("grid", "random", or "optuna") keeps the
  rows of each group of the dataset's first group column in one fold, as the
  group validators do, when the dataset has groups: with
  `StratifiedGroupKFold` for a classifier and `GroupKFold` for a regression.
  Before, its folds divided the rows at random, so rows of one group (such as
  the votes of the judges of one case) could be on both sides of a fold and
  the search scored a model on rows it had partly seen. A row with a missing
  group is a group of its own.
* Brought in the CI fixes of `snickerdoodle` 0.4.3: GitHub releases are made
  with the GitHub CLI (in place of the deprecated `gh-action-auto-release`
  Action), with the released version's section of CHANGELOG.md as their
  notes, only from `main` and after the tests and linters pass. The test
  matrix now runs every Python version it names, instead of recreating the
  environment with Python 3.11 at `uv run`.

## 0.4.0

* A technique now writes `apply` instead of `implement`, following
  `chrisjen` 0.3.0 (now the oldest version that `amos` accepts), whose nodes
  all do. Calling `apply` works as before: it accepts
  anything that `Dataset.create` accepts, fills in the technique's
  parameters, and records the technique in the dataset's `history`. That
  work moved to `Operation._call_apply`, which `chrisjen` calls around each
  `apply` (but not around a `super().apply` call from a subclass). A
  technique that wrote `implement` must rename it to `apply`.
* Added the `auto` module, which lets a step's techniques be "auto" in the
  settings: `amos` then chooses techniques that suit the data when the
  workflow reaches the step. "auto" works in a step that samples, models, or
  plots (found from the name of the step, or of a worker such as "artist"),
  and `auto_sampler`, `auto_model`, and `auto_plot` can be named in any
  step. `auto_sampler` resamples only imbalanced classes, with a sampler that
  suits their size, overlap, and features. `auto_model` rules out the models
  that cannot use the features or whose assumptions the data does not meet
  (normal errors, collinear features, the dispersion of counts, and so on),
  cross-validates the rest, and fits the simplest model within one standard
  error of the best. `auto_plot` draws the data before a model is fitted,
  and the plots that suit the task and the model after. Each records a table
  of the techniques it considered and why each was or was not chosen, and
  `amos.auto.profile` returns what it found about the data.
* Fixed validators, `conformal`, `explain_weights`, `feature_importance`, and
  the marginal effects of `regression_table` for `lightgbm` models whose
  feature names have spaces. lightgbm replaces the spaces with underscores,
  so the names it reports were not columns of the data: validators failed,
  and the other techniques named features that the data did not have (and
  `regression_table` left them out). `utilities.feature_names` now gives
  back the columns that a model was fitted to.
* `lightgbm` is now quiet, as its default "verbose" of -1 meant it to be.
  The setting never reached lightgbm, which takes it only through
  `**kwargs`, so lightgbm printed a warning for each tree it could not split
  further. A model's `keyword_parameters` now names such parameters.
* Added the `regression_table` evaluator, which reports every model the way
  Stata, R, and statsmodels report regressions: a column for each branch of
  the experiment (or for the final model), each feature's estimate with stars
  and its standard error in parentheses, and the kind of estimates, the
  number of observations, and cross-validated metrics below them. A model
  that reports its coefficients (the statsmodels and pyfixest models) shows
  them. Any other model shows each feature's average marginal effect, with
  standard errors from refitting the model to bootstrap samples of the
  training rows ("simulations", 100 by default). Set "marginal" to true to
  show marginal effects for every model. `RegressionTable.create` makes one
  from a dataset, an applied project, or several datasets, and it is saved
  in the same formats as a scorecard. Word documents, images, and `to_text`
  look like Stata's output of `regress` (a block for each model, with its
  statistics above a table of "Coef." or "dy/dx", "Std. Err.", "t" or "z",
  the p-value, and the 95% confidence interval), and csv, Markdown, LaTeX,
  and HTML put the models side by side. Set "style" to "columns" to put them
  side by side in Word documents and images too. `Project.export` saves each
  regression table in the workflow. The README shows the tables of the best
  `logit` and `xgboost` branches of its study.
* Each `Branch` of an experiment now keeps a weak reference to the whole
  dataset that it made (`Branch.dataset`), so the fitted model of every
  branch can be reached after the experiment. Copies and pickles of a branch
  do not keep it.
* The scorecard's exports are now shared with the regression table. LaTeX
  tables now escape "<" and ">".

* A path to a data file passed as a project's `item`, or to
  `Dataset.create`, is now read with `nagata`'s formats, just as `load_file`
  reads it, so it may be in any format that `nagata` knows (such as json
  lines, fixed-width, HDF, ORC, XML, or SAS) or compressed (such as
  "cases.csv.gz"). A project reads it with its `clerk`. Before, it was read
  with `amos`'s own list of 11 `pandas` readers. A format added to `nagata`
  (a subclass of `nagata.base.FileFormat`) is now read by an item too.
* The error for a file whose format is not known from its name now lists the
  extensions that `nagata` knows.

## 0.3.1

* Added the `use_gpu` setting to the "general" section, which fits the
  models that can use a GPU (`xgboost`, `catboost`, `lightgbm`, and
  `tabpfn`) on an NVIDIA GPU. It is false unless the settings set it to
  true, and it is kept in the new `Dataset.use_gpu`. `amos` finds GPUs by
  asking NVIDIA's driver, so it needs no other package. If there is no GPU,
  or a model cannot be fitted on it, the model warns and is fitted on the
  CPU. `export` records the GPUs in "environment.json".
* DoubleML's and causalml's inferers fit their `outcome_model` and
  `treatment_model` on the GPU too when `use_gpu` is true. Those packages
  fit the models themselves, so each model that can use a GPU is first
  fitted to a few rows on it, and if that fails, it warns and the inferer
  fits that model on the CPU.
* `tabpfn` is now fitted on the CPU unless `use_gpu` is true, as a model or
  as an inferer's model. Before, it used a GPU whenever PyTorch found one.
* Models now record their device in their history's parameters (such as
  xgboost's "device" or catboost's "task_type").

## 0.3.0

* Fixed the `stratified` and `train_test` splitters failing ("only integer
  scalar arrays can be converted to a scalar index") when the index of the
  data was text and pyarrow was installed. `pandas` stores text with
  pyarrow when it is installed, and scikit-learn cannot select rows from an
  index that is stored that way. The splitters now give scikit-learn the
  positions of the rows to divide, as `group_split` already did, and look
  up their index labels afterward. Every split has the same rows as before.
* Added a `CITATION.cff` file and a citation section to the README
* Changed the development status to Beta
* Made the README badges larger

## 0.2.7

* Updated to the `snickerdoodle` 0.4.0 template
* Made `ruff` prefer single quotes
* Made `ruff` ignore boolean default positional arguments (`FBT002`)
* Excluded `uv.lock` from the large file check

## 0.2.6

* Added mergers, a new genre for the wrangler, for data from tables that
  are not organized the same way. A merger matches each row of the data to
  a row of another table (its "source": a data file, which is loaded with
  the project's clerk, or a table) and adds that row's columns.
  `merge_keys` matches the row with the same keys, `merge_nearest` the row
  with the nearest date or number, and `merge_ranges` the row whose range
  has a date or number in it. `merge_summary` adds summaries of every row
  with the same keys. A merger never adds, removes, or reorders rows, and
  records how many rows it matched in the dataset's history. Every merger
  takes "columns", "prefix", and "indicator".
* Added shapers, a new genre for the wrangler, which change what a row is.
  `wide_to_long` stacks columns into rows and `long_to_wide` spreads rows
  into columns, with "stubs" for sets of columns such as "income_2019" and
  "income_2020". `lists_to_rows` makes a row for each item of a list (such
  as each judge of a case), and `group_rows` makes one row for each group
  of rows, with summaries of its columns. A shaper comes before the data is
  split, and takes "label", "task", and "groups" for the reshaped data.
* In Python, the genres are `amos.Merger` (whose subclasses write `match`)
  and `amos.Shaper` (whose subclasses write `shape`), in `amos.mergers` and
  `amos.shapers`. The advanced user guide has new sections on merging and
  reshaping data.
* Fixed `Project.export` failing ("keys must be str, int, float, bool or
  None") when the dataset's history had keys that a json file cannot
  store. A sampler recorded the number of rows of each class by `numpy`
  values when the label was `pandas` booleans that allow missing values
  (the "boolean" type). Samplers now record the classes as plain Python
  values, and `export` saves any other such key as its plain value or its
  `str`, as it already saved values.

## 0.2.5

* Renamed effects to inferers and moved them from the analyst to the
  critic, since they judge what the data can say about causes. In Python,
  `amos.effects` is now `amos.inferers` and `amos.Effect` is now
  `amos.Inferer`, and the genre is "inferer" in the library. The names of
  `partially_linear` and `interactive_regression` in settings are
  unchanged. The inferers of each package are a genre of their own
  (`Doubleml`, `Dowhy`, `Causalml`, and `Tigramite`).
* Added the rest of DoubleML's models: `partially_linear_iv`,
  `partially_logistic`, `partially_linear_panel`, `interactive_iv`,
  `potential_outcomes`, `quantile_effects`, `difference_in_differences`,
  `regression_discontinuity`, and `sample_selection`.
  `difference_in_differences` handles two or more periods, units first
  treated in different periods, panels (with "unit"), and repeated
  cross-sections, and stores the effect by the number of periods since the
  treatment as "{name}_periods". `regression_discontinuity` is sharp or
  fuzzy, as the data show, and needs rdrobust.
* Added DoWhy's estimators: `regression_adjustment`, `glm_adjustment`,
  `doubly_robust`, `propensity_matching`, `propensity_stratification`,
  `propensity_weighting`, `distance_matching`, and `instrumental_variable`,
  with bootstrapped confidence intervals ("simulations") and DoWhy's
  refuters ("refuters"), whose results are stored as "{name}_refutations".
* Added causalml's meta-learners: `s_learner`, `t_learner`, `x_learner`,
  `dr_learner`, and `tmle`, which compare each value of the treatment with
  a "control" and store the effect for each row as "{name}_effects".
  causalml's R-learner, causal forest, and doubly robust learner with an
  instrument are left out, since they do not work in causalml 0.17.
* Added tigramite's causal discovery in time series: `pcmci`, `pcmci_plus`,
  and `lpcmci`, which store the causal links between the variables that
  they find, and `time_series_effect`, which estimates the effect of one
  series on the label at a lag.
* The `causal` extra installs DoubleML, tigramite, rdrobust, and networkx,
  and causalml on Python 3.11 and 3.12 or DoWhy on Python 3.13 and later.
  causalml has no version for Python 3.13 and later, and on Python 3.11 and
  3.12 the versions of DoWhy that work with pandas 3 cannot be installed
  with it. causalml's and DoWhy's inferers explain where they cannot be
  used.
* Every class and function that wraps a tool from another package names the
  tool and its package in a "Wraps:" section of its docstring, with a link to
  its documentation, so the API reference shows which tool each technique
  uses.
* Using causalml no longer changes matplotlib's style (causalml sets it to
  "fivethirtyeight" when its meta-learners are imported).
* The advanced user guide's section on causal inference covers every
  inferer, with a table of which to use for each design of study.

## 0.2.4

* Renamed scikit-learn's logistic regression from `sk_logit` to `logit`
  (`amos.models.Logit`), and statsmodels' logistic regression from `logit`
  to `logit_sm` (`amos.models.LogitSM`), whose table of coefficients is now
  "logit_sm_coefficients". Settings that name `sk_logit` must use `logit`,
  and settings that name `logit` for statsmodels' model must use
  `logit_sm`.
* Added mungers, a new genre for the wrangler. A munger changes what is in
  columns, or makes new columns from them, without adding or removing rows,
  a whole column at a time with the vectorized methods of pandas.
  `auto_categorize`, `convert_types`, and `strip_text` moved to the mungers
  from the cleaners (in Python, they are now in `amos.mungers`; their names
  in settings are unchanged). The new mungers are `flag_patterns`,
  `count_patterns`, `map_patterns`, `extract_pattern`, `extract_all`,
  `split_text`, `replace_text`, `normalize_text`, `parse_numbers`,
  `parse_dates`, `parse_booleans`, `map_values`, `coalesce`,
  `combine_flags`, and `derive_columns`. A munger records the columns that
  it changed and created in the dataset's history.
* Figures share one style. By default, it is SciencePlots' "science" and
  "nature" styles (one column of Nature, 3.3 inches wide, with 7-point
  text) and its "bright" color cycle, which people with color blindness
  can tell apart. Every plot takes "style" (which can be "xkcd"), "colors",
  and "latex" (off unless asked for, although "science" turns LaTeX on).
  The defaults are `options._PLOT_STYLE` and `options._PLOT_COLORS`, and
  SciencePlots is in the `plots` extra.
* A plot's usual size is scaled to the width of its style. The SHAP plots
  and `influence_plot`, whose packages fix the sizes of their text, keep
  their usual sizes, and the style's text is enlarged to match.
* `Project.export` saves figures at 300 dots per inch
  (`options._FIGURE_DPI`).
* `shap_bar` and `shap_waterfall` use the first two colors of the style's
  cycle, `shap_waterfall` writes each value beside its arrow, and both no
  longer fail with styles that show minor ticks. The plots that
  scikit-learn and statsmodels draw (`actual_vs_predicted`,
  `residual_plot`, `qq_plot`, and `partial_dependence`) use the colors of
  the style's cycle, and axes of categories and heatmaps have no minor
  ticks.
* The README's study adds xgboost and draws a confusion heatmap and a SHAP
  waterfall. The advanced user guide has new sections on munging data and
  the styles of figures.

## 0.2.3

* Renamed scikit-learn's logistic regression from `logit` to `sk_logit`, and
  the scikit-learn PCA reducer from `pca` to `pca_reduce`, so that `logit`
  and `pca` are the statsmodels techniques below. Settings that name `logit`
  or `pca` must use the new names to keep their old behavior.
* Replaced lifelines with statsmodels for the survival tools (`cox`,
  `kaplan_meier`, `concordance`, and `survival_curves`), so the `survival`
  extra installs statsmodels. amos now requires pandas 3.
* Added loaders, a new genre for the wrangler: `load_file`, `download`, and
  `openml` load data through the project's clerk (its `nagata.FileManager`).
  Files are found, and downloads are saved, in the clerk's input folder, and
  a project with a loader needs no `item`. Loaders read every row and read
  text as UTF-8.
* Added validators, a new genre for the analyst: `k_fold`,
  `stratified_k_fold`, `group_k_fold`, `stratified_group_k_fold`,
  `repeated_k_fold`, `repeated_stratified_k_fold`, `shuffle_split`,
  `stratified_shuffle_split`, `group_shuffle_split`, `leave_one_group_out`,
  `leave_one_row_out`, and `time_series_split`. After the model, a validator
  refits copies of it on folds of the training rows and scores each fold
  with the critic's metrics. Their means are stored in `metrics` as
  "cv_{metric}", so scorecards and an experiment's comparison show them.
* Datasets record the training rows that a sampler made up (`synthetic`).
  Validators never score them, and apply the samplers again in each fold.
* Added models from statsmodels, each with a table of coefficients: `logit`,
  `probit`, `mnlogit`, `ordinal_regression`, `wls`, `quantile_regression`,
  `robust_regression`, `mixedlm`, `gee`, `binomial_bayes_mixedglm`,
  `poisson`, `negative_binomial`, `generalized_poisson`, and
  `zero_inflated_poisson`. `mixedlm`, `gee`, and `binomial_bayes_mixedglm`
  use the dataset's first group unless "groups" names a column.
* The statsmodels models that cannot estimate a feature that is a
  combination of others (collinear) leave it out, the same way on every
  computer: the model's `dropped_` lists it, and its row in the table of
  coefficients is empty.
* A `glm` or `gee` of a family that regresses refuses a classified label,
  and the models of counts explain how to regress a label of few whole
  numbers. Effects can use the statsmodels models as learners.
* Added `pca` and `factor_analysis` to the critic: statsmodels' analyses of
  the features that the model learned from.
* `influence_plot` now draws a `glm`.
* The README's table of stages lists every technique, divided into the steps
  of each stage, with a link to each one's API documentation. The advanced
  user guide has new sections on loading data and cross-validation.

## 0.2.2

* Added eleven plots from shap to the artist: `shap_bar`, `shap_beeswarm`,
  `shap_violin`, `shap_heatmap`, `shap_decision`, `shap_embedding`,
  `shap_waterfall`, `shap_force`, `shap_scatter` (a dependence plot),
  `shap_partial_dependence`, and `shap_group_difference`. They draw the SHAP
  values that `shap_importance` found (or find them), for the class chosen
  with "category" (by default, the last class). shap draws with
  `matplotlib.pyplot`, so these plots lend it their figure while it draws,
  without opening a window, and leave pyplot as it was. The random numbers
  that shap uses to jitter dots and to bootstrap are seeded with the
  dataset's seed, so the figures are reproducible.
* Added plots from the other packages:
  * scikit-learn: `calibration_curve`, `det_curve`, `partial_dependence`,
    `learning_curve`, `validation_curve`, and `tree_plot`.
  * seaborn: `box_plots`, `count_plots`, `pair_plot`, `label_plot`, and
    `missing_heatmap`, split or colored by the label's classes (or by a
    group, or by "by").
  * statsmodels: `qq_plot` and `influence_plot`.
  * InterpretML: `shape_functions`, the shape functions of an
    `explainable_boosting` model.
  * Plots of the tables made with other packages: `coefficient_plot` (of
    the coefficients of `ols`, `glm`, `fixest`, or `cox`, or of an effect from
    DoubleML), `fairness_plot` (fairlearn), `prediction_intervals` (MAPIE),
    and `search_plot` (of any search, including Optuna's).
* `survival_curves` can add a table of the number of rows at risk
  (`at_risk`).
* A plot can have its own usual size (`Plot.size`), which "width" and
  "height" still change, and a plot whose tool makes its own figure (as
  shap's force plot does) can return that figure from `draw`.
* Moved the technique catalog out of the advanced user guide into its own
  page of the user guide, "Technique Catalog". Its tables are written from
  the techniques' docstrings by `docs/scripts/technique_catalog.py`, and a
  test checks that they are up to date.

## 0.2.1

* Replaced the `scorecard` technique of the critic stage with `Scorecard`,
  which compares every branch of an analysis: one row for each combination of
  techniques that the most recent `experiment` tried, ranked by its criterion,
  with the technique used at each step and every standard metric for the
  task, computed from each branch's own predictions. It still stores the final
  model's scores in the dataset's `metrics`. Its table now has one row for
  each branch (instead of one row for each metric).
* A scorecard can be saved as a csv file (`to_csv`), a Markdown table
  (`to_markdown`), a Word document (`to_word`), or an image (`to_image`), or
  in all four formats at once (`export`). `Scorecard.create` makes one from a
  dataset or an applied project, and `Project.scorecard` returns the
  project's scorecard. `Project.export` saves it in every format.
* An `experiment` now keeps a `Branch` (the technique used at each step, the
  score, and the predictions) for every combination in the winning dataset's
  `branches`.
* Added the `word` extra, which installs python-docx for Word documents.
* Added the scorecard of the README's breast cancer study to the README.
* Added `groups` to `Dataset` (and a "groups" setting in the "general"
  section): columns that identify groups of people or places, which stay in
  the data but are not features. Cleaners and samplers keep them (synthetic
  rows have none), and `group_split` uses the first group by default.
* Added support for 13 more packages, for 139 techniques in ten genres:
  * fairlearn: six fairness metrics (`demographic_parity`, `equalized_odds`,
    and `equal_opportunity`, with a "_ratio" version of each) in the new
    `GroupMetric` genre, and the `fairness` evaluator, which compares the
    model across groups. The `scorecard` adds `demographic_parity` and
    `equalized_odds` for every branch when a dataset has groups and a label
    with two classes.
  * MAPIE: the `conformal` evaluator, which makes prediction intervals (or
    sets of classes) with a known rate of coverage.
  * eli5: the `explain_weights` evaluator.
  * InterpretML: the `explainable_boosting` model, whose term importances
    `feature_importance` reports.
  * CatBoost: the `catboost` model, which uses categorical columns directly.
  * TabPFN: the `tabpfn` model (in its own `tabpfn` extra, which is not part
    of `all` because it needs PyTorch).
  * pyfixest: the `fixest` model, a regression (or logit) with fixed effects
    and clustered standard errors, whose coefficients are stored in a table.
  * lifelines: the `cox` model, the `concordance` metric, the `kaplan_meier`
    describer, and the `survival_curves` plot.
  * DoubleML: the new `Effect` genre, with `partially_linear` and
    `interactive_regression`, which estimate the causal effect of a
    treatment with double machine learning.
  * skrub: the `date_parts`, `gap`, `min_hash`, and `tfidf` encoders.
  * Optuna: `search = "optuna"` for any model.
  * Polars: `Dataset.create` accepts Polars data frames (lazy or not).
  * great_tables: scorecards as HTML tables (`to_html`). Scorecards can also
    be saved as LaTeX tables (`to_latex`), and `export` saves both.
* Added the `causal`, `fairness`, `polars`, `survival`, `tables`, `tuning`,
  `uncertainty`, and `tabpfn` extras, and added packages to the `boosting`,
  `encoders`, `explain`, and `statistics` extras.
* Added `Dataset.dates`, the names of the date and time columns.
* Code that calls pyfixest no longer changes the level or handlers of the root
  logger.
* Added recipes for fairness and for fixed effects, and sections of the
  advanced user guide on groups and fairness, uncertainty, causal effects,
  and survival analysis.
* Left private classes, methods, and functions out of the API documentation.

## 0.2.0

* Rebuilt `amos` as **A**utomated **M**odeling for **O**pen **S**cholarship: a
  package for reproducible data science in academic research, built on
  `chrisjen` 0.2.0. A study is described in a settings file (or a `dict`),
  which `chrisjen` turns into a workflow of workers, steps, and techniques.
* Added `Dataset`, the item that flows through an `amos` workflow. It keeps
  the data in one `pandas.DataFrame` with the label, the training and test
  rows, the fitted model, its predictions and probabilities, metrics, tables,
  figures, fitted tools, and a `history` of every technique applied.
* Added `Operation`, the base class of every `amos` technique, and 116
  techniques in nine genres, each stored in the `chrisjen` library under its
  snake case name: cleaners (10), describers (6), splitters (4), transformers
  (imputers, scalers, encoders, mixers, and reducers: 37), samplers (9),
  models (19), metrics (17), evaluators (6), and plots (8). They wrap
  scikit-learn, category_encoders, imbalanced-learn, xgboost, lightgbm,
  statsmodels, shap, matplotlib, and seaborn. Optional packages are imported
  only when they are used, and are installed with extras (such as
  `amos[all]`).
* Transformers and samplers learn from the training rows only, keep named
  columns, can be limited to some `columns`, and are given the label when
  they are fitted. Models do both tasks where they can, search for the best
  hyperparameters when asked, and (with `ols` and `glm`) report coefficients
  with standard errors, p-values, and confidence intervals. Every metric is
  also a `chrisjen.Criteria`, so it can be an experiment's criterion.
* Added the `Experiment` design, which tries every combination of
  techniques, keeps the best, and adds a table comparing every combination.
* Added `amos.Project`, which makes data into a `Dataset`, reads "label",
  "task", and "seed" from the "general" section of the settings, applies the
  workflow to a copy of the data, passes the seed to every tool that takes a
  `random_state`, and exports the report, settings, environment, history,
  predictions, tables, and figures.
* Added the `Findings` report.
* Added an ROC curve and an importance plot from the README's breast cancer
  study to the README, with `docs/scripts/readme_figures.py` to draw them
  again.
* Added tests that compare `amos` with each package that it wraps, using the
  same data, parameters, and seed.
* Removed the general-purpose containers, converters, factories, and
  registries of 0.1.x. They now live in `bunches`, `camina`, `holden`, and
  `wonka`.
* Moved to the `snickerdoodle` template, based on `uv` and `hatchling`, with
  ruff, mypy, pre-commit, mkdocs, and GitHub Actions. The README and
  documentation examples are run by the unit tests.

## 0.1.10

* The last release of the earlier, general-purpose `amos`, a toolkit of
  containers and converters for Python projects.
