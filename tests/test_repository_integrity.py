"""Offline integrity checks for published portfolio artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "ds" / "notebooks"
METRICS = ROOT / "ds" / "reports" / "metrics.json"
MARKDOWN_LINK = re.compile(r'\]\(([^)\s]+)\)|\bsrc="([^"]+)"')


def _reject_nonfinite(value):
    raise ValueError(f"Non-standard JSON constant: {value}")


def test_recorded_metrics_are_strict_json():
    metrics = json.loads(METRICS.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    assert isinstance(metrics, dict)
    assert metrics, "No research metrics recorded"
    assert all(isinstance(value, dict) and value for value in metrics.values())


def test_notebooks_have_reviewable_python_sources():
    sources = {path.stem for path in NOTEBOOKS.glob("*.py")}
    notebooks = {path.stem for path in NOTEBOOKS.glob("*.ipynb")}
    assert sources, "No notebook source scripts found"
    assert sources == notebooks


@pytest.mark.parametrize("relative", ["README.md", "ds/README.md", "ds/model_card.md", "docs/architecture.md"])
def test_relative_documentation_links_resolve(relative):
    path = ROOT / relative
    missing = []
    for match in MARKDOWN_LINK.finditer(path.read_text(encoding="utf-8")):
        target = urlsplit(match.group(1) or match.group(2))
        if target.scheme or target.netloc or not target.path:
            continue
        destination = path.parent / unquote(target.path)
        if not destination.exists():
            missing.append(target.path)
    assert not missing, f"{relative}: unresolved paths {missing}"
