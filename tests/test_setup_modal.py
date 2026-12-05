"""Training dependency gate modal."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QApplication

from hnt.paths import Paths


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_setup_modal_starts_install_and_reports(qapp, monkeypatch, tmp_path: Path):
    from hnt.ui.setup_modal import SetupModal

    modal = SetupModal(Paths(repo=tmp_path, data=tmp_path / "data"))
    assert modal.back.text() == "Back"
    assert modal.install.text() == "Install & test dependencies"

    class FakeWorker(QThread):
        line = Signal(str)
        done = Signal(bool, str)

        def __init__(self, paths):
            super().__init__()
            self.paths = paths

        def run(self) -> None:
            self.line.emit("fake install")
            self.done.emit(True, "")

    monkeypatch.setattr("hnt.ui.setup_modal.SetupWorker", FakeWorker)
    modal.install.click()
    # Drain events until the queued done signal lands (bounded): the
    # worker emits from its thread, so the slot runs on the main event
    # loop — a single processEvents() races it.
    for _ in range(100):
        QApplication.processEvents()
        if "fake install" in modal.log.toPlainText():
            break
        modal.worker.wait(20)
    assert modal.worker is not None
    assert "fake install" in modal.log.toPlainText()
    assert modal.install.isEnabled()
    modal.close()


def test_worker_rejects_a_bare_path(qapp, tmp_path: Path):
    """The GUI-setup crash class: bootstrap() reads paths.venv — it needs Paths."""
    from hnt.ui.setup_modal import SetupWorker

    with pytest.raises(TypeError):
        SetupWorker(tmp_path)


def test_modal_feeds_its_full_paths_to_the_worker(qapp, monkeypatch, tmp_path: Path):
    from hnt.paths import Paths
    from hnt.ui.setup_modal import SetupModal

    captured: dict = {}

    class SpyWorker(QThread):
        line = Signal(str)
        done = Signal(bool, str)

        def __init__(self, paths):
            super().__init__()
            captured["paths"] = paths

        def run(self) -> None:
            self.done.emit(True, "")

    monkeypatch.setattr("hnt.ui.setup_modal.SetupWorker", SpyWorker)
    paths = Paths(repo=tmp_path, data=tmp_path / "data")
    modal = SetupModal(paths)
    modal._install()
    assert captured["paths"] is paths
    assert modal.worker is not None
    modal.worker.wait(100)
