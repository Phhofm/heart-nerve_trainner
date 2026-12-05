"""Characterization tests for the headless CLI parser (`hnt/cli.build_parser`).

The `_cmd_*` handlers are exercised indirectly elsewhere; these pin the
parser wiring itself — dispatch targets, defaults (including the T-NERVE
video defaults the GUI relies on), and the error paths.
"""
from __future__ import annotations

import pytest

from hnt import cli

MINIMAL_ARGS: dict[str, list[str]] = {
    "detect": [],
    "selftest": [],
    "catalog": [],
    "help-text": [],
    "config": ["--hr", "h", "--out", "o"],
    "check-dataset": ["--hr", "h"],
    "export": ["--run", "r", "--out", "o"],
    "infer": ["--model", "m.safetensors", "--input", "in.png", "--out", "o"],
    "video": ["--model", "m.safetensors", "--input", "in.mp4", "--out", "o"],
}


@pytest.mark.parametrize("cmd", sorted(MINIMAL_ARGS))
def test_every_subcommand_parses_and_dispatches(cmd):
    ns = cli.build_parser().parse_args([cmd, *MINIMAL_ARGS[cmd]])
    assert ns.cmd == cmd
    assert callable(ns.fn)


def test_config_defaults():
    ns = cli.build_parser().parse_args(["config", "--hr", "h", "--out", "o"])
    assert ns.model == "NERVE"
    assert ns.scale == 2
    assert ns.profile == "FIDELITY"
    assert ns.data_mode == "OTF"
    assert ns.iters == 100_000
    assert ns.vram == 8.0
    assert ns.val_tile == 256
    assert ns.name == "hnt_run"


def test_check_dataset_defaults_to_otf_scale_4():
    ns = cli.build_parser().parse_args(["check-dataset", "--hr", "h"])
    assert ns.scale == 4
    assert ns.lr == ""  # empty = OTF mode


def test_video_tnerve_defaults():
    ns = cli.build_parser().parse_args(
        ["video", "--model", "m.safetensors", "--input", "in.mp4", "--out", "o"])
    assert ns.arch == "NERVE"
    assert ns.clip_size == 13
    assert ns.dim == 64
    assert ns.n_blocks == 24
    assert ns.blend == "off"
    assert ns.codec == "libx264" and ns.crf == 18


def test_infer_arch_choices_include_tnerve_family():
    p = cli.build_parser()
    ns = p.parse_args(["infer", "--model", "m", "--input", "i", "--out", "o",
                       "--arch", "dnerve"])
    assert ns.arch == "dnerve"
    ns = p.parse_args(["video", "--model", "m", "--input", "i", "--out", "o",
                       "--arch", "tnerve"])
    assert ns.arch == "tnerve"


def test_missing_subcommand_exits(capsys):
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args([])
    assert e.value.code == 2


def test_missing_required_args_exit(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["export"])  # --run/--out required
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["infer", "--out", "o"])  # --model/--input required


def test_version_flag_prints_and_exits_zero(capsys):
    from hnt import __version__

    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == __version__
