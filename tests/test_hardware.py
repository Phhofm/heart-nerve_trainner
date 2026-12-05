"""First-party coverage for hnt.hardware.

Two surfaces: the pure decision logic (VRAM / bf16 heuristics, quiet()
flags — onboarding coverage) and the nvidia-smi CSV parsing (added after
the GPU-telemetry regression showed this module can silently blank the
hardware tiles). No real GPU touched.
"""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

from hnt.hardware import GPU, Hardware, _nvidia_smi_query, quiet, summary


def _hw(*caps: float | None) -> Hardware:
    gpus = [GPU(name=f"gpu{i}", vram_gb=24.0, compute_cap=c)
            for i, c in enumerate(caps)]
    return Hardware(os="linux", os_version="x", python="3.13", cpu="x",
                    ram_gb=32.0, gpus=gpus)


def _patch_smi(monkeypatch, which_result, smi):
    import hnt.hardware as hw

    monkeypatch.setattr(hw, "shutil", SimpleNamespace(which=lambda _: which_result))
    monkeypatch.setattr(hw, "_smi", smi)


def test_best_vram_gb_empty_gpus_is_zero():
    assert _hw().best_vram_gb == 0.0
    assert _hw(8.9).best_vram_gb == 24.0


def test_supports_bf16_defaults_true_without_capability():
    assert _hw().supports_bf16 is True


def test_supports_bf16_pre_ampere_is_false():
    assert _hw(7.5).supports_bf16 is False
    # any Ampere+ card satisfies the heuristic (max over caps)
    assert _hw(8.6, 7.5).supports_bf16 is True


def test_supports_bf16_ampere_and_newer_is_true():
    assert _hw(8.9).supports_bf16 is True
    assert _hw(7.5, 8.6).supports_bf16 is True  # any Ampere+ card


def test_quiet_is_empty_on_posix(monkeypatch):
    monkeypatch.setattr("hnt.hardware.os.name", "posix")
    assert quiet() == {}


def test_quiet_carries_no_window_flag_on_windows(monkeypatch):
    monkeypatch.setattr("hnt.hardware.os.name", "nt")
    flags = quiet()
    assert "creationflags" in flags
    assert flags["creationflags"] == getattr(
        subprocess, "CREATE_NO_WINDOW", flags["creationflags"]
    )


def test_missing_nvidia_smi_gives_no_gpus(monkeypatch):
    _patch_smi(monkeypatch, None, lambda exe, fields: "")
    assert _nvidia_smi_query() == []


def test_csv_parse_mib_to_gib_with_compute_cap(monkeypatch):
    _patch_smi(
        monkeypatch, "/usr/bin/nvidia-smi",
        lambda exe, fields: "NVIDIA GeForce RTX 3060, 12288, 560.35.03, 8.6",
    )
    (g,) = _nvidia_smi_query()
    assert g.name == "NVIDIA GeForce RTX 3060"
    assert g.vram_gb == 12.0
    assert g.driver == "560.35.03"
    assert g.compute_cap == 8.6


def test_older_driver_fallback_drops_compute_cap(monkeypatch):
    calls: list[str] = []

    def smi(exe, fields):
        calls.append(fields)
        if "compute_cap" in fields:
            raise subprocess.SubprocessError("unsupported field")
        return "GT 1030, 2048, 470.57"

    _patch_smi(monkeypatch, "/usr/bin/nvidia-smi", smi)
    (g,) = _nvidia_smi_query()
    assert len(calls) == 2
    assert g.compute_cap is None
    assert g.vram_gb == 2.0


def test_both_smi_variants_failing_gives_no_gpus(monkeypatch):
    def smi(exe, fields):
        raise subprocess.SubprocessError("driver wedged")

    _patch_smi(monkeypatch, "/usr/bin/nvidia-smi", smi)
    assert _nvidia_smi_query() == []


def test_malformed_lines_skipped_bad_vram_zeroed(monkeypatch):
    out = "GPU A, 4096, 550.10, 8.6\nbroken-line\nGPU B, notanumber, 550.11, 7.5"
    _patch_smi(monkeypatch, "/usr/bin/nvidia-smi", lambda exe, fields: out)
    gpus = _nvidia_smi_query()
    assert [g.name for g in gpus] == ["GPU A", "GPU B"]
    assert gpus[0].vram_gb == 4.0
    assert gpus[1].vram_gb == 0.0
    assert gpus[1].compute_cap == 7.5


def test_multiple_gpus_kept_in_order(monkeypatch):
    out = "GPU A, 8192, 550.10, 8.6\nGPU B, 24564, 550.10, 9.0"
    _patch_smi(monkeypatch, "/usr/bin/nvidia-smi", lambda exe, fields: out)
    assert [g.vram_gb for g in _nvidia_smi_query()] == [8.0, 24.0]


def test_summary_lists_gpus_or_none():
    hw = Hardware(os="linux", os_version="x", python="3.13", cpu="x", ram_gb=32.0,
                  gpus=[GPU("RTX 3060", 12.0, driver="560.35.03")])
    text = summary(hw)
    assert "OS: linux x" in text
    assert "GPU: RTX 3060 (12.0 GB, driver 560.35.03)" in text
    assert "GPU: none" in summary(_hw())
