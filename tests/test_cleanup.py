"""Tests for the destructive "Clean up disk" path (hnt.cleanup).

First-party coverage hole found during onboarding: `cleanup_runs` was
wired to the UI (main_window "Clean up disk") with zero tests — exactly
where path-guard regressions hurt most. These pin the contract: run
dirs go, protected outputs stay, dry run touches nothing.
"""
from __future__ import annotations

from pathlib import Path

from hnt.cleanup import cleanup_runs
from hnt.paths import Paths


def _paths(tmp_path: Path) -> Paths:
    return Paths(repo=tmp_path, data=tmp_path / "data")


def _fill_dir(p: Path, name: str, size: int) -> Path:
    d = p / name
    d.mkdir(parents=True)
    (d / "weights.bin").write_bytes(b"x" * size)
    return d


def test_dry_run_reports_without_deleting(tmp_path: Path):
    paths = _paths(tmp_path)
    run = _fill_dir(tmp_path / "experiments", "exp1", 100)
    report = cleanup_runs(paths, dry_run=True)

    assert report.removed == [str(run)]
    assert report.freed_bytes == 100
    assert run.is_dir()  # dry run touches nothing


def test_cleanup_deletes_experiments_and_runs_but_not_outputs(tmp_path: Path):
    paths = _paths(tmp_path)
    exp = _fill_dir(tmp_path / "experiments", "exp1", 100)
    run_meta = _fill_dir(paths.runs, "2026-01-01_train", 50)
    outputs = tmp_path / "outputs"
    outputs.mkdir()

    report = cleanup_runs(paths, protected_outputs=[outputs], dry_run=False)

    assert not exp.exists()
    assert not run_meta.exists()
    assert outputs.is_dir()
    assert report.freed_bytes == 150
    assert report.removed == [str(exp), str(run_meta)]


def test_protected_output_shadows_overlapping_run_dir(tmp_path: Path):
    paths = _paths(tmp_path)
    # A user pointed their final-model folder at a path INSIDE a run dir:
    # that run dir (and anything under it) must survive.
    run = _fill_dir(tmp_path / "experiments", "exp1", 100)
    outputs = run / "final"
    outputs.mkdir()

    report = cleanup_runs(paths, protected_outputs=[outputs], dry_run=False)

    assert run.is_dir()
    assert report.kept == [str(run)]


def test_missing_dirs_give_empty_report(tmp_path: Path):
    report = cleanup_runs(_paths(tmp_path), dry_run=False)

    assert report.removed == []
    assert report.kept == []
    assert report.freed_bytes == 0
