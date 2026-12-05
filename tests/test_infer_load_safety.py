"""load_model() must not execute pickle payloads from user-pointed .pth files.

hnt/infer.py loaded .pth checkpoints with weights_only=False — arbitrary
code execution from a crafted checkpoint. Safetensors is the shipped
format; .pth stays readable only as a plain tensor state dict.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("traiNNer")

_executed: list[str] = []


def _poison_state(_tag: str):
    _executed.append("pickle payload ran")
    return {"params": {"stem.weight": torch.zeros(64, 3, 5, 5)}}


class _Poison:
    def __reduce__(self):
        return _poison_state, ("payload",)


def _tiny_nerve_state_dict():
    from traiNNer.archs import build_network

    return {
        k: v.detach().cpu()
        for k, v in build_network({"type": "nerve", "scale": 2}).state_dict().items()
    }


def test_plain_pth_state_dict_still_loads(tmp_path):
    from hnt.infer import load_model

    expected = _tiny_nerve_state_dict()
    p = tmp_path / "plain.pth"
    torch.save(expected, str(p))
    net = load_model(p, arch="nerve", scale=2, device="cpu")
    assert set(net.state_dict()) == set(expected)


def test_pickle_payload_pth_rejected(tmp_path):
    from hnt.infer import load_model

    _executed.clear()
    p = tmp_path / "crafted.pth"
    torch.save({"params": _Poison()}, str(p))
    with pytest.raises(Exception, match=r"(?i)weights_only|unpickl"):
        load_model(p, arch="nerve", scale=2, device="cpu")
    assert _executed == []
