"""Characterization tests for the download lane (was a zero-coverage module).

Pins `hnt/downloader.py` offline: Lucid path layout, the
`huggingface://` URL split in `resolve_pretrain`, and the log/side-effect
contract of `download_lucid` — no network, hub calls monkeypatched.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hnt.downloader import LUCID_REPO, download_lucid, lucid_home, lucid_hr_dir, resolve_pretrain
from hnt.manifest import Pretrain


def test_lucid_home_layout(tmp_path: Path):
    home = lucid_home(tmp_path)
    assert home == tmp_path / "datasets" / "lucid"


def test_lucid_hr_dir_falls_back_to_root(tmp_path: Path):
    assert lucid_hr_dir(tmp_path) == tmp_path  # no hr/ yet → train from root
    (tmp_path / "hr").mkdir()
    assert lucid_hr_dir(tmp_path) == tmp_path / "hr"


def test_resolve_pretrain_none_and_local_passthrough(tmp_path: Path):
    assert resolve_pretrain(None, tmp_path) is None
    assert resolve_pretrain(Pretrain("/local/weights.pt"), tmp_path) == "/local/weights.pt"


def test_resolve_pretrain_bad_url_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="bad huggingface://"):
        resolve_pretrain(Pretrain("huggingface://only-two-parts"), tmp_path)


def test_resolve_pretrain_splits_repo_and_file(tmp_path: Path, monkeypatch):
    import huggingface_hub

    captured: dict = {}

    def fake(repo_id, filename, local_dir):
        captured.update(repo_id=repo_id, filename=filename, local_dir=local_dir)
        return str(Path(local_dir) / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    out = resolve_pretrain(
        Pretrain("huggingface://Phips/models/heart_2x.safetensors"), tmp_path)

    assert captured["repo_id"] == "Phips/models"
    assert captured["filename"] == "heart_2x.safetensors"
    assert captured["local_dir"] == str(tmp_path)
    assert out == str(tmp_path / "heart_2x.safetensors")


def test_resolve_pretrain_repo_ids_with_slashes(tmp_path: Path, monkeypatch):
    import huggingface_hub

    captured: dict = {}

    def fake(repo_id, filename, local_dir):
        captured.update(repo_id=repo_id, filename=filename)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    resolve_pretrain(Pretrain("huggingface://org/sub/repo/file.bin"), tmp_path)

    assert captured["repo_id"] == "org/sub"
    assert captured["filename"] == "repo/file.bin"


def test_download_lucid_creates_dest_logs_and_returns(tmp_path: Path, monkeypatch):
    import huggingface_hub

    seen: dict = {}

    def fake_snapshot(repo_id, repo_type, local_dir):
        seen.update(repo_id=repo_id, repo_type=repo_type, local_dir=local_dir)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    dest = tmp_path / "lucid"
    logs: list[str] = []
    out = download_lucid(dest, on_log=logs.append)

    assert seen["repo_id"] == LUCID_REPO
    assert seen["repo_type"] == "dataset"
    assert seen["local_dir"] == str(dest)
    assert dest.is_dir()
    assert any("Downloading Lucid" in m for m in logs)
    assert logs[-1] == "Lucid ready."
    assert out == Path(str(dest))
