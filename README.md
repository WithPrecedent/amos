<p align="center">
<img src="https://raw.githubusercontent.com/WithPrecedent/amos/main/docs/img/logo.webp" alt="AMOS: Automated Modeling for Open Scholarship" width="250"/>
</p>

# amos

| | |
| --- | --- |
| Version | [![PyPI Latest Release](https://img.shields.io/pypi/v/amos.svg?style=plastic&color=cornflowerblue&label=PyPI&logo=PyPI&logoColor=yellow)](https://pypi.org/project/amos/) [![GitHub Latest Release](https://img.shields.io/github/v/tag/WithPrecedent/amos?style=plastic&color=forestgreen&label=GitHub&logo=github)](https://github.com/WithPrecedent/amos/releases) |
| Status | [![Build Status](https://img.shields.io/github/actions/workflow/status/WithPrecedent/amos/ci.yml?branch=main&style=plastic&color=cadetblue&label=Tests&logo=pytest)](https://github.com/WithPrecedent/amos/actions/workflows/ci.yml?query=branch%3Amain) [![Code Coverage](https://img.shields.io/codecov/c/github/WithPrecedent/amos?style=plastic&color=cadetblue&label=Coverage&logo=codecov)](https://app.codecov.io/gh/WithPrecedent/amos) [![Development Status](https://img.shields.io/badge/Development-Active-seagreen?style=plastic&logo=git)](https://www.repostatus.org/#active) [![Project Stability](https://img.shields.io/pypi/status/amos?style=plastic&logo=pypi&label=Stability&logoColor=yellow)](https://pypi.org/project/amos/) |
| Documentation | [![Hosted By](https://img.shields.io/badge/Hosted_by-Github_Pages-blue?style=plastic&color=forestgreen&logo=github)](https://WithPrecedent.github.io/amos) |
| Tools | [![Documentation](https://img.shields.io/badge/MkDocs-magenta?style=plastic&color=deepskyblue&logo=markdown&labelColor=gray)](https://squidfunk.github.io/mkdocs-material/) [![Linter](https://img.shields.io/endpoint?style=plastic&url=https://raw.githubusercontent.com/charliermarsh/Ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/Ruff) [![Dependency Manager](https://img.shields.io/badge/uv-mediumpurple?style=plastic&logo=uv&labelColor=gray)](https://docs.astral.sh/uv/) [![Pre-commit](https://img.shields.io/badge/pre--commit-darkolivegreen?style=plastic&logo=pre-commit&logoColor=white&labelColor=gray)](https://github.com/WithPrecedent/amos/blob/main/.pre-commit-config.yaml) [![CI](https://img.shields.io/badge/GitHub_Actions-forestgreen?style=plastic&logo=githubactions&labelColor=gray&logoColor=white)](https://github.com/features/actions) [![Repository Template](https://img.shields.io/badge/snickerdoodle-bisque?style=plastic&logo=cookiecutter&labelColor=gray)](https://www.github.com/WithPrecedent/snickerdoodle) [![Dependency Maintainer](https://img.shields.io/badge/dependabot-forestgreen?style=plastic&logo=dependabot&logoColor=white&labelColor=gray)](https://github.com/dependabot) |
| Compatibility | [![Compatible Python Versions](https://img.shields.io/pypi/pyversions/amos?style=plastic&color=cornflowerblue&label=Python&logo=python&logoColor=yellow)](https://pypi.python.org/pypi/amos/) [![Linux](https://img.shields.io/badge/Linux-lightseagreen?style=plastic&logo=linux&labelColor=gray&logoColor=white)](https://www.linux.org/) [![MacOS](https://img.shields.io/badge/MacOS-antiquewhite?style=plastic&logo=apple&labelColor=gray)](https://www.apple.com/macos/)  [![Windows](https://img.shields.io/badge/Windows-blue?style=plastic)](https://www.microsoft.com/en-us/windows?r=1) |
| Stats | [![PyPI Download Rate (per month)](https://img.shields.io/pypi/dm/amos?style=plastic&color=cornflowerblue&label=Downloads%20💾&logo=pypi&logoColor=yellow)](https://pypi.org/project/amos) [![GitHub Stars](https://img.shields.io/github/stars/WithPrecedent/amos?style=plastic&color=forestgreen&label=Stars%20⭐&logo=github)](https://github.com/WithPrecedent/amos/stargazers) [![GitHub Contributors](https://img.shields.io/github/contributors/WithPrecedent/amos?style=plastic&color=forestgreen&label=Contributors%20🙋&logo=github)](https://github.com/WithPrecedent/amos/graphs/contributors) [![GitHub Issues](https://img.shields.io/github/issues/WithPrecedent/amos?style=plastic&color=forestgreen&label=Issues%20📘&logo=github)](https://github.com/WithPrecedent/amos/issues) [![GitHub Forks](https://img.shields.io/github/forks/WithPrecedent/amos?style=plastic&color=forestgreen&label=Forks%20🍴&logo=github)](https://github.com/WithPrecedent/amos/forks) |
| | |


## What is amos?

<p align="center">
<img src="https://media.giphy.com/media/rSi5EIResK2kW2B1NB/giphy.gif" height="300"/>
</p>

Like the Rocinante's
mechanic in *The Expanse*, `amos` makes the dirty jobs of a data science
project (cleaning, describing, munging, preprocessing, modeling, evaluating,
and visualizing) easier.

You describe a study in a plain settings file (or a Python `dict`). `amos`
builds the workflow with [`chrisjen`](https://github.com/WithPrecedent/chrisjen),
runs it on your data, compares every combination of the methods you list, and
records everything needed to reproduce the result.

## Why use amos?

<p align="center">
<img src="https://media.giphy.com/media/AvsNp0GaQ8GkOPZ5hy/giphy.gif" height="300"/>
</p>

### Accessible

`amos` is accessible to researchers at all levels. It uses one vocabulary for every stage of a
project. A project is made of **workers** (its stages), which use
**techniques** (the actual methods), sometimes organized in **steps**. The
settings file only names things, so it doubles as a readable description of
your methods:

<table>
<thead>
<tr><th>Stage</th><th>Steps</th><th>Techniques</th></tr>
</thead>
<tbody>
<tr><td rowspan="7" valign="middle">wrangler</td><td>Loaders</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/loaders/#amos.loaders.Download"><code>download</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/loaders/#amos.loaders.LoadChunks"><code>load_chunks</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/loaders/#amos.loaders.LoadFile"><code>load_file</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/loaders/#amos.loaders.LoadFiles"><code>load_files</code></a></td></tr>
<tr><td>Parsers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseAll"><code>parse_all</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseCategories"><code>parse_categories</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseCategory"><code>parse_category</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseCounts"><code>parse_counts</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseFields"><code>parse_fields</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseFlags"><code>parse_flags</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseMatch"><code>parse_match</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseMatches"><code>parse_matches</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseNames"><code>parse_names</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseReplace"><code>parse_replace</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/parsers/#amos.parsers.ParseSplit"><code>parse_split</code></a></td></tr>
<tr><td>Cleaners</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.CleanBooleans"><code>clean_booleans</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.CleanDates"><code>clean_dates</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.CleanNumbers"><code>clean_numbers</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.DropColumns"><code>drop_columns</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.DropConstant"><code>drop_constant</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.DropDuplicates"><code>drop_duplicates</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.DropMissing"><code>drop_missing</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.FilterRows"><code>filter_rows</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.KeepColumns"><code>keep_columns</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/cleaners/#amos.cleaners.RenameColumns"><code>rename_columns</code></a></td></tr>
<tr><td>Mungers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.AutoCategorize"><code>auto_categorize</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.Coalesce"><code>coalesce</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.CombineFlags"><code>combine_flags</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.ConvertTypes"><code>convert_types</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.DeriveColumns"><code>derive_columns</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.HtmlToText"><code>html_to_text</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.MapValues"><code>map_values</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.NormalizeText"><code>normalize_text</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.SetKinds"><code>set_kinds</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mungers/#amos.mungers.StripText"><code>strip_text</code></a></td></tr>
<tr><td>Mergers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/mergers/#amos.mergers.MergeKeys"><code>merge_keys</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mergers/#amos.mergers.MergeNearest"><code>merge_nearest</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mergers/#amos.mergers.MergeRanges"><code>merge_ranges</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mergers/#amos.mergers.MergeSummary"><code>merge_summary</code></a></td></tr>
<tr><td>Shapers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/shapers/#amos.shapers.GroupRows"><code>group_rows</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/shapers/#amos.shapers.ListsToRows"><code>lists_to_rows</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/shapers/#amos.shapers.LongToWide"><code>long_to_wide</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/shapers/#amos.shapers.WideToLong"><code>wide_to_long</code></a></td></tr>
<tr><td>Savers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/savers/#amos.savers.SaveData"><code>save_data</code></a></td></tr>
<tr><td>explorer</td><td>Describers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.AssociationRules"><code>association_rules</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.Correlations"><code>correlations</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.Describe"><code>describe</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.Distributions"><code>distributions</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.DummyFrequencies"><code>dummy_frequencies</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.Frequencies"><code>frequencies</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsBernoulli"><code>is_bernoulli</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsBeta"><code>is_beta</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsBimodal"><code>is_bimodal</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsBinomial"><code>is_binomial</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsExponential"><code>is_exponential</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsLeftSkewed"><code>is_left_skewed</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsLogNormal"><code>is_log_normal</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsNormal"><code>is_normal</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsPoisson"><code>is_poisson</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsRightSkewed"><code>is_right_skewed</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsStudent"><code>is_student</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.IsUniform"><code>is_uniform</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.KaplanMeier"><code>kaplan_meier</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.LabelBalance"><code>label_balance</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.MissingValues"><code>missing_values</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/describers/#amos.describers.Summarize"><code>summarize</code></a></td></tr>
<tr><td rowspan="11" valign="middle">analyst</td><td>Splitters</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/splitters/#amos.splitters.GroupSplit"><code>group_split</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/splitters/#amos.splitters.Stratified"><code>stratified</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/splitters/#amos.splitters.TimeSplit"><code>time_split</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/splitters/#amos.splitters.TrainTest"><code>train_test</code></a></td></tr>
<tr><td>Imputers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/imputers/#amos.imputers.IterativeImpute"><code>iterative_impute</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/imputers/#amos.imputers.KnnImpute"><code>knn_impute</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/imputers/#amos.imputers.MeanImpute"><code>mean_impute</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/imputers/#amos.imputers.MedianImpute"><code>median_impute</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/imputers/#amos.imputers.ModeImpute"><code>mode_impute</code></a></td></tr>
<tr><td>Scalers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.Binarize"><code>binarize</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.Bins"><code>bins</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.Gauss"><code>gauss</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.MaxAbs"><code>max_abs</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.MinMax"><code>min_max</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.Normalize"><code>normalize</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.Quantile"><code>quantile</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.Robust"><code>robust</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/scalers/#amos.scalers.Standard"><code>standard</code></a></td></tr>
<tr><td>Encoders</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.BackwardDifference"><code>backward_difference</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.BaseN"><code>base_n</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.Binary"><code>binary</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.CatBoost"><code>cat_boost</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.Count"><code>count</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.DateParts"><code>date_parts</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.Gap"><code>gap</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.Hashing"><code>hashing</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.Helmert"><code>helmert</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.JamesStein"><code>james_stein</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.LeaveOneOut"><code>leave_one_out</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.LogitEncode"><code>logit_encode</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.MEstimate"><code>m_estimate</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.MinHash"><code>min_hash</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.OneHot"><code>one_hot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.Ordinal"><code>ordinal</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.PolynomialCoding"><code>polynomial_coding</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.SumCoding"><code>sum_coding</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.Target"><code>target</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.Tfidf"><code>tfidf</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/encoders/#amos.encoders.WeightOfEvidence"><code>weight_of_evidence</code></a></td></tr>
<tr><td>Mixers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/mixers/#amos.mixers.Interactions"><code>interactions</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mixers/#amos.mixers.Polynomial"><code>polynomial</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/mixers/#amos.mixers.Splines"><code>splines</code></a></td></tr>
<tr><td>Selectors</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.ExhaustiveSelection"><code>exhaustive_selection</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.FeatureGroup"><code>feature_group</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.GenericUnivariate"><code>generic_univariate</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.KBest"><code>k_best</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.RecursiveElimination"><code>recursive_elimination</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.RecursiveEliminationCV"><code>recursive_elimination_cv</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.SelectFdr"><code>select_fdr</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.SelectFpr"><code>select_fpr</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.SelectFromModel"><code>select_from_model</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.SelectFwe"><code>select_fwe</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.SelectPercentile"><code>select_percentile</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.SequentialSelection"><code>sequential_selection</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.SequentialSelectionSK"><code>sequential_selection_sk</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/selectors/#amos.selectors.VarianceThreshold"><code>variance_threshold</code></a></td></tr>
<tr><td>Reducers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/reducers/#amos.reducers.PCAReduce"><code>pca_reduce</code></a></td></tr>
<tr><td>Samplers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.Adasyn"><code>adasyn</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.BorderlineSmote"><code>borderline_smote</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.NearMiss"><code>near_miss</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.RandomOver"><code>random_over</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.RandomUnder"><code>random_under</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.Smote"><code>smote</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.SmoteEnn"><code>smote_enn</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.SmoteTomek"><code>smote_tomek</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/samplers/#amos.samplers.TomekLinks"><code>tomek_links</code></a></td></tr>
<tr><td>Pretests</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckAssumptions"><code>check_assumptions</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckContinuity"><code>check_continuity</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckDispersion"><code>check_dispersion</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckFeatures"><code>check_features</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckInstrument"><code>check_instrument</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckLabel"><code>check_label</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckLinearity"><code>check_linearity</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckMissingness"><code>check_missingness</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckMulticollinearity"><code>check_multicollinearity</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckNormality"><code>check_normality</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckOverlap"><code>check_overlap</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckParallelTrends"><code>check_parallel_trends</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckProportionalOdds"><code>check_proportional_odds</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckSampleSize"><code>check_sample_size</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckScales"><code>check_scales</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/pretests/#amos.pretests.CheckStationarity"><code>check_stationarity</code></a></td></tr>
<tr><td>Models</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Adaboost"><code>adaboost</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Bambi"><code>bambi</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Baseline"><code>baseline</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.BinomialBayesMixedglm"><code>binomial_bayes_mixedglm</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Catboost"><code>catboost</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Cox"><code>cox</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.DecisionTree"><code>decision_tree</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.ElasticNet"><code>elastic_net</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.ExplainableBoosting"><code>explainable_boosting</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.ExtraTrees"><code>extra_trees</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Fixest"><code>fixest</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.GEE"><code>gee</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.GeneralizedPoisson"><code>generalized_poisson</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.GLM"><code>glm</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Gpboost"><code>gpboost</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.GradientBoosting"><code>gradient_boosting</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.KNN"><code>knn</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Lasso"><code>lasso</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Lightgbm"><code>lightgbm</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Linear"><code>linear</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Logit"><code>logit</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.LogitSM"><code>logit_sm</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Mixedlm"><code>mixedlm</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Mnlogit"><code>mnlogit</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.NaiveBayes"><code>naive_bayes</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.NegativeBinomial"><code>negative_binomial</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.NeuralNetwork"><code>neural_network</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.OLS"><code>ols</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.OrdinalRegression"><code>ordinal_regression</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Poisson"><code>poisson</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Probit"><code>probit</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Pymc"><code>pymc</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.QuantileRegression"><code>quantile_regression</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.RandomForest"><code>random_forest</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Ridge"><code>ridge</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.RobustRegression"><code>robust_regression</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.SVM"><code>svm</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Tabpfn"><code>tabpfn</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.WLS"><code>wls</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.Xgboost"><code>xgboost</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/models/#amos.models.ZeroInflatedPoisson"><code>zero_inflated_poisson</code></a></td></tr>
<tr><td>Validators</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.GroupKFold"><code>group_k_fold</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.GroupShuffleSplit"><code>group_shuffle_split</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.KFold"><code>k_fold</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.LeaveOneGroupOut"><code>leave_one_group_out</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.LeaveOneRowOut"><code>leave_one_row_out</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.RepeatedKFold"><code>repeated_k_fold</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.RepeatedStratifiedKFold"><code>repeated_stratified_k_fold</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.ShuffleSplit"><code>shuffle_split</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.StratifiedGroupKFold"><code>stratified_group_k_fold</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.StratifiedKFold"><code>stratified_k_fold</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.StratifiedShuffleSplit"><code>stratified_shuffle_split</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/validators/#amos.validators.TimeSeriesSplit"><code>time_series_split</code></a></td></tr>
<tr><td rowspan="3" valign="middle">critic</td><td>Evaluators</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.BiasVariance"><code>bias_variance</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.ClassificationReport"><code>classification_report</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.Conformal"><code>conformal</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.Confusion"><code>confusion</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.ExplainWeights"><code>explain_weights</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.FactorAnalysis"><code>factor_analysis</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.Fairness"><code>fairness</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.FeatureImportance"><code>feature_importance</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.PCA"><code>pca</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.PermutationImportance"><code>permutation_importance</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.RegressionTable"><code>regression_table</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.Scorecard"><code>scorecard</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/evaluators/#amos.evaluators.ShapImportance"><code>shap_importance</code></a></td></tr>
<tr><td>Audits</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/audits/#amos.audits.AuditAssumptions"><code>audit_assumptions</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/audits/#amos.audits.AuditErrors"><code>audit_errors</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/audits/#amos.audits.AuditIndependence"><code>audit_independence</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/audits/#amos.audits.AuditProportionalHazards"><code>audit_proportional_hazards</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/audits/#amos.audits.AuditResiduals"><code>audit_residuals</code></a></td></tr>
<tr><td>Inferers</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.DifferenceInDifferences"><code>difference_in_differences</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.DistanceMatching"><code>distance_matching</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.DoublyRobust"><code>doubly_robust</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.DRLearner"><code>dr_learner</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.GLMAdjustment"><code>glm_adjustment</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.InstrumentalVariable"><code>instrumental_variable</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.InteractiveIV"><code>interactive_iv</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.InteractiveRegression"><code>interactive_regression</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.LPCMCI"><code>lpcmci</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PartiallyLinear"><code>partially_linear</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PartiallyLinearIV"><code>partially_linear_iv</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PartiallyLinearPanel"><code>partially_linear_panel</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PartiallyLogistic"><code>partially_logistic</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PCMCI"><code>pcmci</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PCMCIPlus"><code>pcmci_plus</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PotentialOutcomes"><code>potential_outcomes</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PropensityMatching"><code>propensity_matching</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PropensityStratification"><code>propensity_stratification</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.PropensityWeighting"><code>propensity_weighting</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.QuantileEffects"><code>quantile_effects</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.RegressionAdjustment"><code>regression_adjustment</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.RegressionDiscontinuity"><code>regression_discontinuity</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.SLearner"><code>s_learner</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.SampleSelection"><code>sample_selection</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.TLearner"><code>t_learner</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.TimeSeriesEffect"><code>time_series_effect</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.TMLE"><code>tmle</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/inferers/#amos.inferers.XLearner"><code>x_learner</code></a></td></tr>
<tr><td>artist</td><td>Plots</td><td><a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ActualVsPredicted"><code>actual_vs_predicted</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.AssociationRulesPlot"><code>association_rules_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.BiasVariancePlot"><code>bias_variance_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.BoxPlots"><code>box_plots</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.CalibrationCurve"><code>calibration_curve</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.CausalGraph"><code>causal_graph</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ClassificationReportHeatmap"><code>classification_report_heatmap</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.CoefficientPlot"><code>coefficient_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ConfusionHeatmap"><code>confusion_heatmap</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.CorrelationHeatmap"><code>correlation_heatmap</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.CountPlots"><code>count_plots</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.DecisionRegions"><code>decision_regions</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.DetCurve"><code>det_curve</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.DistributionFits"><code>distribution_fits</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.DistributionPlots"><code>distribution_plots</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.DummyBars"><code>dummy_bars</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.EstimatesPlot"><code>estimates_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.FairnessPlot"><code>fairness_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.FrequencyPlots"><code>frequency_plots</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.Histograms"><code>histograms</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ImportancePlot"><code>importance_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.InfluencePlot"><code>influence_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.LabelPlot"><code>label_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.LearningCurve"><code>learning_curve</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.LoadingsHeatmap"><code>loadings_heatmap</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.MissingBars"><code>missing_bars</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.MissingHeatmap"><code>missing_heatmap</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.PairPlot"><code>pair_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.PartialDependence"><code>partial_dependence</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.PrecisionRecallCurve"><code>precision_recall_curve</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.PredictionIntervals"><code>prediction_intervals</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.QqPlot"><code>qq_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ResidualPlot"><code>residual_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.RocCurve"><code>roc_curve</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ScorecardPlot"><code>scorecard_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ScreePlot"><code>scree_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.SearchPlot"><code>search_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapBar"><code>shap_bar</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapBeeswarm"><code>shap_beeswarm</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapDecision"><code>shap_decision</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapEmbedding"><code>shap_embedding</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapForce"><code>shap_force</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapGroupDifference"><code>shap_group_difference</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapHeatmap"><code>shap_heatmap</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapPartialDependence"><code>shap_partial_dependence</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapScatter"><code>shap_scatter</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapViolin"><code>shap_violin</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapWaterfall"><code>shap_waterfall</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ShapeFunctions"><code>shape_functions</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.SurvivalCurves"><code>survival_curves</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.TreeFeatureSpace"><code>tree_feature_space</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.TreeLeafDistributions"><code>tree_leaf_distributions</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.TreeLeafPurity"><code>tree_leaf_purity</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.TreeLeafSizes"><code>tree_leaf_sizes</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.TreePlot"><code>tree_plot</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.TreePredictionPath"><code>tree_prediction_path</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.ValidationCurve"><code>validation_curve</code></a>, <a href="https://WithPrecedent.github.io/amos/reference/amos/plots/#amos.plots.WeightsPlot"><code>weights_plot</code></a></td></tr>
</tbody>
</table>

Metrics, such as `roc_auc` and `rmse`, are not steps. Techniques use them: a
worker's `criterion` picks the best combination of techniques with one, and
the `scorecard` and validators report them (see the
[catalog](https://WithPrecedent.github.io/amos/catalog/#metrics)).

The stages are only a convention: any technique can be used in any worker, and
you can name your workers whatever you like. And, any step can include `none`, which tests
whether a technique changes the result versus doing nothing at all.

You do not even have to name the techniques. A [named
pipeline](https://WithPrecedent.github.io/amos/idea/#pipeline), such as
`pipeline = classification` or `pipeline = regression_inference`, fills in
the analyst, critic, and artist for a kind of study, and adapts to your data
as it runs: it fills missing values, encodes categories with many levels
differently from those with few, balances rare classes, and chooses the
models, evaluators, and figures that suit the data, recording why. Every
model also has a pipeline of its own for each task (such as
`pipeline = xgboost_classification` or `pipeline = ols_regression`), which
prepares the data as that model needs (scaling only the models that need it,
for example) and draws the figures that explain it best. Any setting you
write yourself wins.

### Reproducible

Open scholarship means that others can check your work. `amos` helps by:

* Passing one seed to every tool that takes a `random_state`, so a project yields the same result every time.
* Applying a project to a copy of your data, so running it twice gives the same answer and your data is never changed.
* Keeping a history of every technique that was applied, with the exact tool and parameters it used.
* Isolating training and testing data. Every scaler, encoder, imputer, and sampler is fitted to the training rows and then applied to the test rows, so nothing leaks from the test set.
* All settings and parameters can be implemented through a single settings file that will produce the same results on any computer.

### Flexible

`amos` wraps the major Python data science packages behind one interface, so you can compare their methods side by side without learning each package's quirks:

| Package | What `amos` uses it for |
| --- | --- |
| [scikit-learn](https://scikit-learn.org) | Splitting, imputing, scaling, feature selection, models, cross-validation, metrics, and permutation importance. |
| [category_encoders](https://contrib.scikit-learn.org/category_encoders/), [logit-encode](https://WithPrecedent.github.io/logit-encode), and [skrub](https://skrub-data.org) | Target, weight of evidence, logit, and a dozen other data encoders. |
| [imbalanced-learn](https://imbalanced-learn.org) | SMOTE and other ways to balance the classes of the training rows. |
| [xgboost](https://xgboost.readthedocs.io), [lightgbm](https://lightgbm.readthedocs.io), and [catboost](https://catboost.ai) | Gradient boosting. |
| [GPBoost](https://gpboost.readthedocs.io) | Gradient boosting with random effects for groups (and Gaussian processes). |
| [Bambi](https://bambinos.github.io/bambi/) and [PyMC](https://www.pymc.io) | Bayesian regressions with random effects for groups, and Bayesian additive regression trees. |
| [InterpretML](https://interpret.ml) | Explainable boosting machines: accurate models whose every effect can be shown. |
| [TabPFN](https://github.com/PriorLabs/TabPFN) | A pretrained model that is most accurate on small data. |
| [Optuna](https://optuna.org) | Hyperparameter searches that learn from each try. |
| [statsmodels](https://www.statsmodels.org) and [pyfixest](https://py-econometrics.github.io/pyfixest/) | Regressions with standard errors, p-values, and confidence intervals: least squares, generalized linear, quantile, robust, mixed, and GEE models; models of counts, of two or more classes, and of ordered classes; fixed effects and clustered standard errors; and principal component and factor analysis of the features. Survival analysis: Kaplan-Meier curves and Cox regression of the time until an event. |
| [DoubleML](https://docs.doubleml.org), [DoWhy](https://www.pywhy.org/dowhy), [causalml](https://causalml.readthedocs.io), and [tigramite](https://jakobrunge.github.io/tigramite/) | Causal inference: the effects of a treatment, estimated with double machine learning, regression, matching, weighting, instruments, regression discontinuities, and meta-learners, and causal discovery in time series. |
| [fairlearn](https://fairlearn.org) | Fairness metrics that compare a model across groups. |
| [MAPIE](https://mapie.readthedocs.io) | Conformal prediction: intervals and sets with a known rate of coverage. |
| [shap](https://shap.readthedocs.io) and [eli5](https://eli5.readthedocs.io) | Explaining models with SHAP values (and shap's plots of them) and weights. |
| [dtreeviz](https://github.com/parrt/dtreeviz) | Plots of decision trees: the rows in each leaf, the splits across features, and the path of one row. |
| [mlxtend](https://rasbt.github.io/mlxtend/) | Sequential and exhaustive searches for the best features, association rules, the bias-variance decomposition, and plots of decision regions. |
| [matplotlib](https://matplotlib.org), [seaborn](https://seaborn.pydata.org), and [SciencePlots](https://github.com/garrettj403/SciencePlots) | Figures and other visualizations, in the style of a scientific journal (Nature's, by default) and with colors that people with color blindness can tell apart. |
| [great_tables](https://posit-dev.github.io/great-tables/) and [python-docx](https://python-docx.readthedocs.io) | Scorecards as HTML tables and Word documents. |


### Robust and Transparent

A result that depends on one arbitrary choice of preprocessing or model is
fragile. The `experiment` design tries **every combination** of the techniques
you list for each step and reports how each one did, so readers can see that
your conclusions are robust (or not). The critic's `scorecard` puts every
combination side by side, on every metric, in a table (as
csv, Markdown, LaTeX, HTML, Word, or an image).

Name the columns that identify groups as `groups`, and `amos` keeps them out of the model's
features while it uses them to check fairness across groups, to add fixed
effects and cluster standard errors, and to keep each group in one set when
it splits the data.

### Extensible

Every technique is a small Python class that is added to a library as soon as
it is defined, so it can be named in settings right away. To wrap a tool that
`amos` does not include, name its import path:

```python
import amos

transformer = amos.Transformer(
    name = "yeo_johnson", contents = "sklearn.preprocessing.PowerTransformer")
print(transformer.name)
# yeo_johnson
```

You can use any naming convention you like, but, by default, `amos` uses snakecase
of a class name as the default key for accessing it from the stored technique library.

## Getting started

### Requirements

`amos` requires Python 3.11 or later. It runs on Linux, macOS, and Windows. It
is built on [`chrisjen`](https://github.com/WithPrecedent/chrisjen), `numpy`,
`pandas`, and `scikit-learn`, which are installed automatically, with
`pyarrow` and `indexed_bzip2` (which read huge CSV files on every core) and
`requests` (which downloads files).

On a computer with an NVIDIA GPU, set `use_gpu = true` in the "general"
section of the settings, and the `xgboost`, `catboost`, `lightgbm`, and
`tabpfn` models are fitted on the GPU (and on the CPU if there is none). It
is false by default. See [fitting models on a
GPU](https://WithPrecedent.github.io/amos/advanced/#fitting-models-on-a-gpu).

### Installation

To install `amos`, use `pip`:

```sh
pip install amos
```

The other packages that `amos` wraps are optional. A technique imports its
package only when it is used, and tells you which extra to install if the
package is missing. Install them all (except TabPFN) with `pip install
amos[all]`, or choose:

| Extra | Installs | For |
| --- | --- | --- |
| `bayesian` | Bambi, PyMC, pymc-bart (on Python 3.12 and later) | The Bayesian models `bambi` and `pymc`. |
| `boosting` | xgboost, lightgbm, catboost, GPBoost | Gradient boosting models. |
| `causal` | DoubleML (with rdrobust), tigramite, causalml (on Python 3.11 and 3.12), DoWhy (on Python 3.13 and later) | Inferers for causal inference, such as `partially_linear`, `regression_discontinuity`, `propensity_matching`, `x_learner`, and `pcmci`. |
| `encoders` | category_encoders, logit-encode, skrub | Target and logit encoders, and encoders for text and dates. |
| `explain` | shap, eli5, InterpretML, dtreeviz | `shap_importance`, the SHAP plots (such as `shap_beeswarm`), `explain_weights`, `explainable_boosting`, and dtreeviz's plots of trees (such as `tree_leaf_sizes`). |
| `fairness` | fairlearn | Fairness metrics and the `fairness` table. |
| `mlxtend` | mlxtend | `sequential_selection`, `exhaustive_selection`, `association_rules`, `bias_variance`, and `decision_regions`. |
| `plots` | matplotlib, seaborn, SciencePlots | The artist's figures, and scorecards and regression tables as images. |
| `polars` | Polars | Reading Polars data frames. |
| `sampling` | imbalanced-learn | Samplers such as `smote`. |
| `settings` | tomli-w, PyYAML | Saving the settings of the winning paths of an experiment as a TOML or YAML file. |
| `statistics` | statsmodels, pyfixest | `ols`, `glm`, `logit_sm`, `fixest`, and the other models with inference (such as `poisson`, `probit`, and `mixedlm`), and `check_stationarity`. |
| `survival` | statsmodels | `cox`, `kaplan_meier`, `survival_curves`, and `concordance`. |
| `tables` | great_tables | Scorecards and regression tables as HTML tables. |
| `tuning` | Optuna | `search = "optuna"` for any model. |
| `uncertainty` | MAPIE | `conformal` intervals and sets. |
| `word` | python-docx | Scorecards and regression tables as Word documents. |
| `tabpfn` | TabPFN | The `tabpfn` model. It needs PyTorch, which is large, so it is not part of `all`. |

### Usage

<p align="center">
<img src="https://media.giphy.com/media/3ornk6qNeKHAevVcRi/giphy.gif" height="300"/>
</p>

#### Describe your study

Most users describe a study in a settings file. This is a study of the
Wisconsin breast cancer data that uses every stage, as an ini file:

<!-- file: cancer.ini -->
```ini
[general]
seed = 43
label = target

[cancer_project]
cancer_workers = wrangler, explorer, analyst, critic, artist

[wrangler]
techniques = drop_duplicates, drop_constant

[explorer]
techniques = summarize, missing_values, label_balance

[analyst]
design = experiment
criterion = roc_auc
steps = split, scale, sample, model
split_techniques = stratified
scale_techniques = standard, min_max
sample_techniques = none, smote
model_techniques = logit, random_forest, xgboost

[critic]
techniques = scorecard, confusion, permutation_importance

[artist]
techniques = roc_curve, importance_plot, confusion_heatmap, shap_waterfall

[random_forest_parameters]
n_estimators = 100

[roc_curve_parameters]
title = How well the best model separates the classes

[importance_plot_parameters]
title = The ten features that matter most
limit = 10

[confusion_heatmap_parameters]
title = The test rows by their actual and predicted classes

[shap_waterfall_parameters]
title = How each feature moved the prediction for one tumor
limit = 30
height = 10
```

The "general" section names the label (the column that models predict) and
the seed. The project section lists the workers. In the "analyst", each
`{step}_techniques` setting lists alternatives, and the `experiment` design
tries every combination: 2 scalers, 2 samplers, and 3 models (scikit-learn's
logistic regression, a random forest, and xgboost's gradient boosting) make
12 combinations. Parameters for any technique go in a `{technique}_parameters`
section. The explorers and critics make tables; add `visualize_explorers =
true` or `visualize_critics = true` to the "general" section and each also
draws its table as a figure in the style of the artist's plots (see [figures
of explorers and
critics](https://WithPrecedent.github.io/amos/advanced/#figures-of-explorers-and-critics)).
The study uses optional packages (imbalanced-learn for `smote`,
xgboost, shap for `shap_waterfall`, and matplotlib, seaborn, and SciencePlots
for the figures), which `pip install amos[all]` installs.

This is the workflow that `amos` builds from those settings. The workers run
in order, and the analyst tries every path through its steps:

```mermaid
flowchart TB
    data[("breast cancer<br/>data")] --> wrangler

    subgraph wrangler ["wrangler"]
        direction LR
        drop_duplicates --> drop_constant
    end

    subgraph explorer ["explorer"]
        direction LR
        summarize --> missing_values --> label_balance
    end

    subgraph analyst ["analyst: 12 combinations"]
        direction LR
        subgraph split ["split"]
            stratified
        end
        subgraph scale ["scale"]
            standard
            min_max
        end
        subgraph sample ["sample"]
            none
            smote
        end
        subgraph model ["model"]
            logit
            random_forest
            xgboost
        end
        split --> scale --> sample --> model
    end

    subgraph critic ["critic"]
        direction LR
        scorecard --> confusion --> permutation_importance
    end

    subgraph artist ["artist"]
        direction LR
        roc_curve --> importance_plot --> confusion_heatmap --> shap_waterfall
    end

    wrangler --> explorer --> analyst
    analyst -- "the combination with<br/>the best roc_auc" --> critic
    critic --> artist
```

<p align="center">
<img src="https://media.giphy.com/media/lIz5wEPUomv6bvok31/giphy.gif" height="300"/>
</p>

#### Run it

Pass the settings and the data (a `pandas.DataFrame`, a path to a data file
in any format that [nagata](https://github.com/WithPrecedent/nagata) reads,
such as csv, Excel, parquet, Stata, SAS, or SPSS, or a scikit-learn dataset)
to `Project.create`:

```python
import sklearn.datasets

import amos

cancer = sklearn.datasets.load_breast_cancer(as_frame = True)
project = amos.Project.create("cancer.ini", item = cancer, id = "first_run")
result = project.result
print(result.metrics["roc_auc"] > 0.95)
# True
print(sorted(result.figures))
# ['confusion_heatmap', 'importance_plot', 'roc_curve', 'shap_waterfall']
```

The `artist` drew four figures, titled by their `{technique}_parameters`
sections. The ROC curve shows how well the best combination tells the two
kinds of tumors apart on the test rows it never learned from, and the
confusion heatmap counts the test rows that it classified rightly and
wrongly. The importance plot shows how much its score drops when each feature
is shuffled, which works for any model, and the SHAP waterfall shows how every
feature (after scaling) moved its prediction for one tumor:

<p align="center">
<img src="https://raw.githubusercontent.com/WithPrecedent/amos/main/docs/img/roc_curve.png" alt="The ROC curve of the best model, with an area under the curve of 0.98" height="320"/>
<img src="https://raw.githubusercontent.com/WithPrecedent/amos/main/docs/img/confusion_heatmap.png" alt="The test rows by their actual and predicted classes: 138 of the 143 are classified correctly" height="320"/>
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/WithPrecedent/amos/main/docs/img/importance_plot.png" alt="The ten features whose shuffling lowers the model's score the most" height="320"/>
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/WithPrecedent/amos/main/docs/img/shap_waterfall.png" alt="How each of the 30 features moved the best model's prediction for one tumor, from the largest change to the smallest" height="640"/>
</p>

The result includes a `Dataset`, the fitted `model`, its `predictions`,
`metrics`, `tables`, `figures`, and the `history` of every technique.

The settings can also say where the data comes from. A loader in the
wrangler (`load_file`, `load_files`, `load_chunks`, or `download`) loads a
data file, a batch of files, or the chosen rows and columns of a CSV file too
large to load at once, or downloads a file or an OpenML dataset first, with
the project's file manager, and then the project needs no `item`. See [loading
data](https://WithPrecedent.github.io/amos/advanced/#loading-data).

#### Compare every branch

The critic's `scorecard` compares every branch of the analysis: each
combination of techniques that the experiment tried, ranked by the criterion,
with every standard metric for the task computed from that branch's own
predictions on the test rows. It can be saved as a csv file, a Markdown table,
a Word document, or an image:

```python
scorecard = project.scorecard
print(len(scorecard.table), list(scorecard.table.columns[:5]))
# 12 ['rank', 'split', 'scale', 'sample', 'model']
scorecard.to_csv("scorecard.csv")
scorecard.to_markdown("scorecard.md")
scorecard.to_word("scorecard.docx")
scorecard.to_image("scorecard.png")
```

This is the scorecard of the study, saved as an image. The best branch is
shaded:

<p align="center">
<img src="https://raw.githubusercontent.com/WithPrecedent/amos/main/docs/img/scorecard.png" alt="A table of the twelve branches of the study, ranked by ROC AUC, with the scaler, sampler, and model of each and seven metrics" width="100%"/>
</p>

#### Report the estimates

A `regression_table` reports models the way Stata reports a regression: for
each model, the number of observations and its fit statistics, then each
feature's estimate, standard error, test statistic, p-value, and 95%
confidence interval. Most machine learning models have no coefficients with
standard errors, so `amos` reports each feature's *average marginal effect*
(Stata's "dy/dx") instead: the average change in the prediction (here, the
predicted probability of a benign tumor) for a one-unit increase in the
feature. Its standard error comes from refitting the model to 100 bootstrap
samples of the training rows. The fit statistics are cross-validated, since a
flexible model can fit the rows that it learned from almost perfectly. Models
that report their own coefficients and standard errors, such as `ols` and
`logit_sm`, show those instead.

Every branch of the experiment is fitted and kept in memory, so the best
logistic regression and the best boosted trees can each be reported, and
saved as a Word document or an image:

```python
branches = sorted(result.branches, key = lambda branch: branch.score, reverse = True)
tables = {}
for model in ("logit", "xgboost"):
    dataset = next(b.dataset for b in branches if b.steps["model"] == model)
    tables[model] = amos.evaluators.RegressionTable.create(
        {model: dataset}, title = f"The best {model} branch")
    tables[model].to_word(f"regression_{model}.docx")
    tables[model].to_image(f"regression_{model}.png")
print(tables["logit"].to_text().splitlines()[0].split())
# ['logit', 'Number', 'of', 'obs', '=', '426']
print(tables["logit"].estimates.loc[("logit", "mean radius"), "estimate"].round(3))
# -0.012
```

These are the two images. `to_text` prints the same table, and one table
can hold several models: as a block for each in Word documents and images,
or side by side, with stars, in csv, Markdown, LaTeX, and HTML.

<p align="center">
<img src="https://raw.githubusercontent.com/WithPrecedent/amos/main/docs/img/regression_logit.png" alt="A Stata-style regression table of the best logistic regression: the average marginal effect of each of the 30 features on the probability of a benign tumor, with bootstrapped standard errors, z statistics, p-values, and 95% intervals, below its cross-validated accuracy, ROC AUC, and log loss" width="49%"/>
<img src="https://raw.githubusercontent.com/WithPrecedent/amos/main/docs/img/regression_xgboost.png" alt="A Stata-style regression table of the best xgboost model, in the same form as the logistic regression's" width="49%"/>
</p>

The best `logit` branch scaled the features with `standard` and the best
`xgboost` branch with `min_max` and `smote`. So one unit is a standard
deviation of the feature for `logit` and the feature's whole range for
`xgboost`. Read the signs, p-values, and fit statistics across the tables,
not the sizes of the estimates. Both models find that larger, more irregular
cells make a tumor less likely to be benign. The logistic regression is
confident about most features. The trees spread their effect over a few
correlated "worst" features, so each one's effect is uncertain on its own,
and a feature that no tree splits on has an effect of exactly 0.

#### Export the results

`export` saves everything needed to report and reproduce the results in a
folder named for the run. The project's `clerk` (an `amos.Clerk`) keeps data
and results outside your code, in the "data" and "studies" folders beside
the "code" folder that holds it.

There is much more to `amos`, including hyperparameter searches, statistical
inference with `statsmodels`, every technique and its parameters, and how to
write your own. See the [documentation](https://WithPrecedent.github.io/amos),
especially the [tutorial](https://WithPrecedent.github.io/amos/tutorial/), the
[advanced user guide](https://WithPrecedent.github.io/amos/advanced/), the
[technique catalog](https://WithPrecedent.github.io/amos/catalog/), and the
[recipes](https://WithPrecedent.github.io/amos/recipes/).

## Contributing

Contributors are always welcome. Feel free to grab an
[issue](https://www.github.com/WithPrecedent/amos/issues) to work on or make a
suggested improvement. If you wish to contribute, please read the
[Contribution
Guide](https://www.github.com/WithPrecedent/amos/blob/main/CONTRIBUTING.md) and
[Code of
Conduct](https://www.github.com/WithPrecedent/amos/blob/main/CODE_OF_CONDUCT.md).

## Similar Projects

<p align="center">
<img src="https://media.giphy.com/media/l44QEvSn731HrwyGY/giphy.gif" height="300"/>
</p>

* [scikit-learn](https://scikit-learn.org): its `Pipeline` and
  `GridSearchCV` combine preprocessing and models and search over
  hyperparameters. `amos` uses scikit-learn throughout, and adds named
  columns, supervised encoders, samplers, comparisons of whole combinations
  of methods, and settings files.
* [PyCaret](https://pycaret.org): a low-code library that compares many
  models with a few function calls. It automates more choices for you, while
  `amos` asks you to list your methods so that they can be reported.
* [Kedro](https://kedro.org): a framework for reproducible data pipelines,
  with more structure for large, long-running projects.
* [MLflow](https://mlflow.org) and [DVC](https://dvc.org): track experiments,
  data, and models over time. They work well alongside `amos`.

## Citation

If you use `amos` in your research, please cite it. GitHub's "Cite this
repository" button reads the same information from
[`CITATION.cff`](https://www.github.com/WithPrecedent/amos/blob/main/CITATION.cff).

```bibtex
@software{yung_amos,
  author  = {Yung, Corey Rayburn},
  title   = {amos: Automated Modeling for Open Scholarship},
  version = {0.11.2},
  year    = {2026},
  url     = {https://github.com/WithPrecedent/amos},
  license = {Apache-2.0}
}
```

## License

Use of this repository is authorized under the [Apache Software License
2.0](https://www.github.com/WithPrecedent/amos/blob/main/LICENSE).
