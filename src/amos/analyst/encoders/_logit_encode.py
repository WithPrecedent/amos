"""Encoders from logit-encode.

Contents:
    LogitEncode: encoders.

"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

from ._base import Encoder

""" Encoders """


@dataclasses.dataclass
class LogitEncode(Encoder):
    """Replaces each category with a value from a logit model of the label.

    The value is the category's log odds (the default), its coefficient (the
    log odds ratio against a reference category), or its marginal effect.
    Pass `encoding` ("log_odds", "coefficient", or "marginal_effect") and
    `model` ("joint" or "univariate") as parameters to choose others. The
    label must be classes. A label of more than two classes makes a column
    for each class but the most common, which the others are compared with.
    Each training row is encoded by a model fitted to the other folds of the
    training rows, which limits leakage.

    Wraps:
        [`logit_encode.LogitEncoder`](https://WithPrecedent.github.io/logit-encode)
        from logit-encode.

    """

    uses_target_on_train: ClassVar[bool] = True

    contents: str = 'logit_encode.LogitEncoder'
