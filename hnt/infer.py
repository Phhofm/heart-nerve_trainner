"""Inference for trained / downloaded HEART & NERVE models.

PyTorch path (loads ``.safetensors`` / ``.pth`` into the arch, runs image or whole
folders, writes outputs suffixed with the model name). Tiled for big images.
ONNX / TensorRT / ncnn runners are a later addition.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class InferResult:
    outputs: list[Path]
    errors: list[str]


def load_model(path: str | Path, arch: str = "NERVE", scale: int = 2, device: str = "cuda"):
    """Build the arch and load weights (handles params_ema/params wrappers)."""
    import torch
    from traiNNer.archs import build_network

    arch = arch.lower()
    net = build_network({"type": arch, "scale": int(scale)}).eval().to(device)
    p = Path(path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        sd = load_file(str(p))
    else:
        sd = torch.load(str(p), map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if isinstance(sd, dict) and key in sd:
            sd = sd[key]
            break
    net.load_state_dict(sd, strict=True)
    return net


def _to_tensor(img: np.ndarray, device: str):
    import torch

    t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return t.to(device)


def dino_feats(dino, t):
    """Feature-grid extraction hook (kept import-light in infer_paths)."""
    from .dnerve_infer import extract_features

    return extract_features(dino, t)


def _to_uint8(t) -> np.ndarray:
    a = t.detach().clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return (a * 255.0).round().astype(np.uint8)


def _run_full(net, img: np.ndarray, scale: int, device: str) -> np.ndarray:
    import torch

    t = _to_tensor(img, device)
    with torch.no_grad():
        out = net(t)
    return _to_uint8(out)


def _choose_tile(h: int, w: int, requested: int) -> int:
    """Resolve the tiling request: -1 = whole image, 0 = safe auto, >0 = explicit."""
    if requested < 0:
        return 0
    if requested > 0:
        return requested
    # Auto: whole image for modest inputs, tiled for big ones (avoids OOM).
    return 0 if h * w <= 1_200_000 and max(h, w) <= 1280 else 512


def _run_tiled(net, img: np.ndarray, scale: int, device: str, tile: int,
               overlap: int) -> np.ndarray:
    """Simple tiled inference with linear overlap blending (seam-reduced)."""
    import torch

    h, w, c = img.shape
    out = np.zeros((h * scale, w * scale, c), dtype=np.float32)
    weight = np.zeros((h * scale, w * scale, 1), dtype=np.float32)
    step = max(1, tile - overlap)
    ys = list(range(0, max(1, h - overlap), step))
    xs = list(range(0, max(1, w - overlap), step))
    for y in ys:
        for x in xs:
            y2, x2 = min(h, y + tile), min(w, x + tile)
            patch = img[y:y2, x:x2]
            with torch.no_grad():
                o = _to_uint8(net(_to_tensor(patch, device)))
            ry, rx = y * scale, x * scale
            hh, ww = o.shape[0], o.shape[1]
            out[ry : ry + hh, rx : rx + ww] += o.astype(np.float32)
            weight[ry : ry + hh, rx : rx + ww] += 1.0
    return (out / np.clip(weight, 1, None)).round().astype(np.uint8)


def _load_image(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def _save_image(arr: np.ndarray, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _destination_for(
    roots: list[Path],
    src: Path,
    out_dir: Path,
    suffix: str,
) -> Path:
    """Resolve an output path that preserves useful folder structure."""
    rel: Path | None = None
    for root in roots:
        if src.is_relative_to(root):
            rel = src.relative_to(root)
            break
    if rel is None:
        rel = Path(src.name)
    return out_dir / rel.parent / f"{src.stem}_{suffix}.png"


def match_input_for_output(output: str | Path,
                           inputs: Sequence[str | Path]) -> Path | None:
    """Find the input image an output was made from, by filename stem.

    Outputs are named ``{stem}_{suffix}.png``; inputs are files and/or folders.
    Falls back to None when nothing matches (the caller picks a sane default).
    """
    out_stem = Path(output).stem.lower()
    for item in inputs:
        p = Path(item)
        if p.is_file():
            cands = [p] if p.suffix.lower() in IMG_EXTS else []
        elif p.is_dir():
            cands = [f for f in sorted(p.rglob("*")) if f.suffix.lower() in IMG_EXTS]
        else:
            cands = []
        for c in cands:
            if c.stem.lower() == out_stem or out_stem.startswith(c.stem.lower() + "_"):
                return c
    return None


def _make_runner(model_path: str | Path, arch: str, scale: int, device: str,
                 overlap: int) -> tuple[Callable[[int, int, int], int],
                                        Callable[[np.ndarray, int], np.ndarray]]:
    """Build (pick_tile, run_one) for the chosen arch.

    ``dnerve`` runs restoration at input resolution on the frozen DINOv2
    substrate (scale forced to 1, OOM falls back to /14-friendly tiles);
    every other arch loads through :func:`load_model`.
    """
    if arch.lower() == "dnerve":
        import torch

        from .dnerve_infer import load_dnerve, run_dnerve
        from .paths import get_paths

        decoder, dino = load_dnerve(str(model_path), get_paths(), device)

        def net(t):
            return decoder(dino_feats(dino, t), t)

        scale = 1

        def pick_tile(h: int, w: int, requested: int) -> int:
            if requested < 0:
                return 0
            if requested > 0:
                return requested
            # DINOv2 attention handles a few megapixels whole-frame.
            return 0 if h * w <= 2_500_000 and max(h, w) <= 2048 else 448

        def run_one(img: np.ndarray, tile_px: int) -> np.ndarray:
            if tile_px:
                return _run_tiled(net, img, scale, device, tile_px, overlap)
            try:
                return run_dnerve(decoder, dino, img, device)
            except torch.cuda.OutOfMemoryError:
                # Huge frames: fall back to /14-friendly tiles seamlessly.
                torch.cuda.empty_cache()
                return _run_tiled(net, img, scale, device, 448, overlap)
    else:
        net = load_model(model_path, arch, scale, device)

        def pick_tile(h: int, w: int, requested: int) -> int:
            return _choose_tile(h, w, requested)

        def run_one(img: np.ndarray, tile_px: int) -> np.ndarray:
            return (_run_tiled(net, img, scale, device, tile_px, overlap)
                    if tile_px else _run_full(net, img, scale, device))
    return pick_tile, run_one


def _collect_files(inputs: list[str | Path]) -> tuple[list[Path], list[Path]]:
    """Expand files and/or folders into (roots, ordered image files)."""
    files: list[Path] = []
    roots: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            roots.append(p)
            files += [f for f in sorted(p.rglob("*")) if f.suffix.lower() in IMG_EXTS]
        elif p.suffix.lower() in IMG_EXTS:
            roots.append(p)
            files.append(p)
    return roots, files


def infer_paths(
    model_path: str | Path,
    inputs: list[str | Path],
    out_dir: str | Path,
    arch: str = "NERVE",
    scale: int = 2,
    device: str = "cuda",
    tile: int = 0,
    overlap: int = 16,
    suffix: str | None = None,
    skip_existing: bool = False,
    colorfix: bool = False,
    on_progress: Callable[[int, int, Path], None] | None = None,
) -> InferResult:
    """Run inference on files and/or folders; outputs go to ``out_dir``.

    ``on_progress(done, total, path)`` fires after each file is processed
    (including files skipped by ``skip_existing``).
    """
    pick_tile, run_one = _make_runner(model_path, arch, scale, device, overlap)

    model_stem = Path(model_path).stem
    suffix = suffix or model_stem
    out_dir = Path(out_dir)
    outputs: list[Path] = []
    errors: list[str] = []

    roots, files = _collect_files(inputs)

    for done, f in enumerate(files, 1):
        try:
            dst = _destination_for(roots, f, out_dir, suffix)
            if not (skip_existing and dst.exists()):
                img = _load_image(f)
                tile_px = pick_tile(img.shape[0], img.shape[1], tile)
                res = run_one(img, tile_px)
                if colorfix:
                    res = _color_matched(res, img)
                _save_image(res, dst)
                outputs.append(dst)
        except Exception as e:
            errors.append(f"{f.name}: {e}")
        if on_progress:
            on_progress(done, len(files), f)
    return InferResult(outputs, errors)


def _color_matched(res: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Wavelet color match against the input (resized if the model upscales)."""
    from PIL import Image

    from .colorfix import wavelet_color_match

    if res.shape[:2] != img.shape[:2]:
        img = np.asarray(Image.fromarray(img).resize(
            (res.shape[1], res.shape[0]), Image.BILINEAR))
    return wavelet_color_match(res, img)
