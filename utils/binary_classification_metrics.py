"""
Binary {0, 1} classification metrics.

``sklearn.metrics.f1_score(..., average=None, labels=[0, 1])`` assigns **0** to a class with **no
support in y_true**, which drags down macro averages and misreports "undefined" as zero. These
helpers use **NaN** for a class when it does not appear in ``y_true``, and define macro F1 as the
mean of per-class F1 **only over classes present in y_true**.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics import f1_score

ArrayLike = Union[Sequence[int], np.ndarray]


def _as_int_arr(y: ArrayLike) -> np.ndarray:
    return np.asarray(y, dtype=int).ravel()


def binary_f1_per_class_or_nan(y_true: ArrayLike, y_pred: ArrayLike) -> Tuple[float, float]:
    """
    F1 for class 0 and class 1. Returns **NaN** for a class if that class does not appear in
    ``y_true``.

    Sklearn's ``f1_score(..., average=None, labels=[0, 1])`` assigns **0** to a label with no
    support in ``y_true`` (e.g. only class-1 bags yields ``[0., f1_1]``). We never surface that
    placeholder: we only call sklearn for classes that actually appear.
    """
    y = _as_int_arr(y_true)
    p = _as_int_arr(y_pred)
    if y.size == 0:
        return float("nan"), float("nan")
    has0 = bool(np.any(y == 0))
    has1 = bool(np.any(y == 1))
    if not has0 and not has1:
        return float("nan"), float("nan")
    if has0 and has1:
        f1_arr = f1_score(y, p, average=None, labels=[0, 1], zero_division=0)
        return float(f1_arr[0]), float(f1_arr[1])
    if has0:
        f0 = float(
            f1_score(y, p, average="binary", pos_label=0, zero_division=0)
        )
        return f0, float("nan")
    f1c = float(f1_score(y, p, average="binary", pos_label=1, zero_division=0))
    return float("nan"), f1c


def binary_f1_macro_robust(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """
    Macro F1: unweighted mean of per-class F1 **only for classes that appear in** ``y_true``.
    If ``y_true`` is empty, returns NaN. If only one class is present, equals that class's F1.
    """
    y = _as_int_arr(y_true)
    p = _as_int_arr(y_pred)
    if y.size == 0:
        return float("nan")
    classes = sorted(set(y.tolist()))
    parts: List[float] = []
    for c in classes:
        parts.append(
            float(
                f1_score(
                    y,
                    p,
                    labels=[c],
                    pos_label=c,
                    average="binary",
                    zero_division=0,
                )
            )
        )
    return float(np.mean(parts))


def multiclass_f1_per_class_or_nan(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    labels: Sequence[int],
) -> List[float]:
    """One F1 per entry in ``labels``; NaN if that label is absent from ``y_true``."""
    y = _as_int_arr(y_true)
    p = _as_int_arr(y_pred)
    if y.size == 0:
        return [float("nan")] * len(labels)
    y_set = set(y.tolist())
    out: List[float] = []
    for lab in labels:
        if lab not in y_set:
            out.append(float("nan"))
        else:
            out.append(
                float(
                    f1_score(
                        y,
                        p,
                        labels=[lab],
                        pos_label=lab,
                        average="binary",
                        zero_division=0,
                    )
                )
            )
    return out


def multiclass_f1_macro_robust(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> float:
    """Macro F1 averaged only over classes that appear in ``y_true``."""
    y = _as_int_arr(y_true)
    p = _as_int_arr(y_pred)
    if y.size == 0:
        return float("nan")
    classes = sorted(set(y.tolist()))
    parts: List[float] = []
    for c in classes:
        parts.append(
            float(
                f1_score(
                    y,
                    p,
                    labels=[c],
                    pos_label=c,
                    average="binary",
                    zero_division=0,
                )
            )
        )
    return float(np.mean(parts))
