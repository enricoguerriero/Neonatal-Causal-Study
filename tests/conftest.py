"""Test configuration.

The suite splits in two. Most tests are self-contained: the identification and
transportability tests run on graphs with known answers, and the estimator tests
run on synthetic data with a computable ground truth. Those always run.

A minority assert the exact scale of the clinical dataset --- 139 episodes,
123,630 valid seconds, 74 bradycardic at baseline, and so on. Those numbers are
the point: spec design principle is that a material discrepancy is a
panel-construction bug, so the assertions are exact rather than tolerant. They
can only pass against the real recordings, which are not distributed with this
repository, so they are skipped automatically when the dataset is absent.

Run only the dataset-independent tests explicitly with::

    pytest -m "not clinical_data"
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "clinical_data: requires the Haydom recordings, which are not in this repo",
    )


def clinical_data_available() -> bool:
    """True only if the configured episode directory holds real workbooks."""
    from utils import REPO_ROOT, load_config

    try:
        cfg = load_config()
    except Exception:
        return False
    # The synthetic profile omits expected_scale entirely, which is itself the
    # signal that there is no reference dataset to check against.
    expected = cfg.get("expected_scale") or {}
    if "n_episodes" not in expected:
        return False
    d = REPO_ROOT / cfg["data"]["episode_dir"]
    if not d.is_dir():
        return False
    n = len(list(d.glob(cfg["data"]["file_glob"])))
    return n == int(expected["n_episodes"])


requires_clinical_data = pytest.mark.skipif(
    not clinical_data_available(),
    reason="clinical recordings not present; see README (data availability)",
)
