"""Shared infrastructure: config loading, hashing, seeding, logging.

Every number the pipeline uses comes from ``config/analysis.yaml`` and every
artifact it writes carries the hash of that config. Those two properties are
what make a result reproducible rather than merely repeatable.
"""

from __future__ import annotations

import hashlib
import json
import os
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "analysis.yaml"


@dataclass(frozen=True)
class Config:
    """A loaded config plus the hash of its canonical form."""

    data: dict[str, Any]
    hash: str
    source: Path

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def path(self, key: str) -> Path:
        """Resolve one of the ``paths:`` entries against the repo root."""
        return REPO_ROOT / self.data["paths"][key]


def _canonical(obj: Any) -> str:
    """Deterministic JSON rendering, insensitive to key order and YAML style."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(obj: Any) -> str:
    """Short SHA-256 of the canonicalised config. Stamped on every artifact."""
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()[:12]


def load_config(path: str | Path | None = None) -> Config:
    """Load the analysis config.

    ``ANALYSIS_CONFIG`` overrides the default, so the synthetic-data profile can
    be selected without editing the committed config:

        ANALYSIS_CONFIG=config/analysis.synthetic.yaml python src/panel.py
    """
    if path is None:
        env = os.environ.get("ANALYSIS_CONFIG")
        path = (REPO_ROOT / env) if env else None
    source = Path(path) if path is not None else DEFAULT_CONFIG
    with open(source, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return Config(data=data, hash=config_hash(data), source=source)


def rng_for(cfg: Config, name: str) -> np.random.Generator:
    """A generator for the analysis called ``name``.

    Derived deterministically from the master seed and the name, so that adding
    or reordering analyses never perturbs the streams of the existing ones.
    """
    digest = hashlib.sha256(f"{cfg['seed']}:{name}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def ensure_dirs(cfg: Config) -> None:
    for key in ("outputs", "tables", "figures", "logs"):
        cfg.path(key).mkdir(parents=True, exist_ok=True)


def get_logger(cfg: Config, name: str) -> logging.Logger:
    """Logger writing to both stdout and ``outputs/logs/<name>.log``.

    The first line of every run records the config hash, so a log file can
    always be traced back to the parameters that produced it.
    """
    ensure_dirs(cfg)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    file_handler = logging.FileHandler(cfg.path("logs") / f"{name}.log", mode="w")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.propagate = False
    logger.info("config=%s hash=%s", cfg.source.name, cfg.hash)
    return logger


def stamp(cfg: Config, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Provenance block to attach to a table or figure."""
    meta = {"config_hash": cfg.hash, "config_source": cfg.source.name, "seed": cfg["seed"]}
    if extra:
        meta.update(extra)
    return meta


def write_table(cfg: Config, df, name: str, index: bool = False) -> Path:
    """Write a table to ``outputs/tables`` with the config hash in a sidecar.

    The hash goes in a companion ``.meta.json`` rather than a CSV comment so the
    CSV stays machine-readable, while no artifact is ever anonymous.
    """
    ensure_dirs(cfg)
    out = cfg.path("tables") / f"{name}.csv"
    df.to_csv(out, index=index)
    with open(out.with_suffix(".meta.json"), "w", encoding="utf-8") as fh:
        json.dump(stamp(cfg, {"table": name, "rows": int(len(df))}), fh, indent=2)
    return out
