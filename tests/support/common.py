# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numeric helpers shared by the test suite (tolerances and checks)."""

from __future__ import annotations

import numpy as np

# Tolerance per dtype. Float sums are not bitwise deterministic across runs,
# and float16 sums are compared loosely.
TOLERANCES = {
    np.dtype(np.float16): {"rtol": 5e-2, "atol": 5e-2},
    np.dtype(np.float32): {"rtol": 1e-5, "atol": 1e-6},
    np.dtype(np.float64): {"rtol": 1e-12, "atol": 1e-12},
}


def _as_float64(x) -> np.ndarray:
    """numpy/torch/jax/cupy array -> host float64 numpy (tests only)."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().double().numpy()
    elif hasattr(x, "get") and not isinstance(x, np.ndarray):
        x = x.get()
    return np.asarray(x, dtype=np.float64)


def count_violations(err, bound) -> int:
    """Entries NOT within bound. `~(err <= bound)` counts NaN errors, which
    `(err > bound).sum()` silently passes."""
    return int((~(err <= bound)).sum())


def assert_close_nan_aware(actual, expected, *, atol=0.0, rtol=0.0, max_violations=0, msg=""):
    """|actual - expected| <= atol + rtol * |expected| elementwise, NaN-aware.

    Output must be finite wherever the reference is finite; non-finite
    reference entries must be matched exactly (inf == inf, NaN with NaN).
    """
    a = _as_float64(actual)
    e = _as_float64(expected)
    assert a.shape == e.shape, f"{msg} shape {a.shape} != {e.shape}"
    finite = np.isfinite(e)
    n_nonfinite = int((~np.isfinite(a[finite])).sum())
    assert n_nonfinite == 0, f"{msg} {n_nonfinite} non-finite outputs where the reference is finite"
    with np.errstate(invalid="ignore"):
        err = np.abs(a - e)
    ok_nonfinite = ~finite & ((a == e) | (np.isnan(a) & np.isnan(e)))
    err = np.where(ok_nonfinite, 0.0, err)
    bad = count_violations(err, atol + rtol * np.abs(np.where(finite, e, 0.0)))
    assert bad <= max_violations, (
        f"{msg} {bad} of {err.size} entries outside atol={atol} rtol={rtol} "
        f"(max err {np.nanmax(err) if err.size else 0.0})"
    )


# Attention-family precision classes: max |actual - ref| / max |ref| against
# an fp64 reference at unit-scale inputs. "ieee"/"tf32x3" are fp32-class,
# "tf32" is TF32-class (~1e-3 worst case), bf16/f16 are the 16-bit classes.
PRECISION_TOL = {
    "ieee": 2e-5,
    "tf32x3": 2e-5,
    "tf32": 5e-3,
    "bf16": 3e-2,
    "f16": 5e-3,
}


def rel_max_err(actual, expected) -> float:
    """max |actual - expected| / max |expected|, NaN-aware (NaN -> inf)."""
    a = _as_float64(actual)
    e = _as_float64(expected)
    assert a.shape == e.shape, f"shape {a.shape} != {e.shape}"
    if a.size == 0:
        return 0.0
    err = np.abs(a - e)
    if not np.isfinite(err).all():
        return float("inf")
    return float(err.max() / max(np.abs(e).max(), 1e-30))


def assert_precision_class(actual, expected, precision: str, *, msg: str = "") -> None:
    """Assert `actual` is within the `precision` class of an fp64 reference."""
    err = rel_max_err(actual, expected)
    tol = PRECISION_TOL[precision]
    assert err <= tol, f"{msg} rel err {err:.3e} > {precision} tolerance {tol:.1e}"
