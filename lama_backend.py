"""LaMa Cleaner (Large Mask Inpainting) backend with automatic first-run model download.

Uses the TorchScript `big-lama.pt` weights (~196 MB) directly via PyTorch + OpenCV + NumPy,
avoiding heavy external dependencies (`iopaint` / FastAPI / diffusers) that could conflict
with Forge Neo's environment.
"""

from __future__ import annotations

from contextlib import nullcontext
import gc
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

import mask_ops

LOG_PREFIX = "[SAM3 Mask Studio]"
LAMA_MODEL_FILENAME = "big-lama.pt"
LAMA_MODEL_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
)

_LOCK = threading.RLock()
_STATE: dict[str, Any] = {
    "model": None,
    "device": None,
    "model_path": None,
}


def _log(msg: str) -> None:
    print(f"{LOG_PREFIX} {msg}", flush=True)


def get_models_dir() -> Path:
    """Return the canonical `models/lama` directory path inside Forge Neo."""
    try:
        from modules import paths_internal

        base = Path(paths_internal.models_path)
    except Exception:
        base = Path(__file__).resolve().parents[2] / "models"
    return base / "lama"


def resolve_model_path() -> Path:
    """Return the target local path for `big-lama.pt` (honoring `LAMA_MODEL_PATH` if set)."""
    env_path = os.environ.get("LAMA_MODEL_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return get_models_dir() / LAMA_MODEL_FILENAME


def is_model_downloaded() -> bool:
    p = resolve_model_path()
    return p.is_file() and p.stat().st_size > 1_000_000


def is_loaded() -> bool:
    return _STATE["model"] is not None


def ensure_model_downloaded() -> Path:
    """Download `big-lama.pt` automatically on first use if it does not exist locally."""
    target = resolve_model_path()
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".pt.tmp")
    _log(f"Downloading LaMa model ({LAMA_MODEL_FILENAME}) from {LAMA_MODEL_URL} -> {target} ...")
    try:
        req = urllib.request.Request(
            LAMA_MODEL_URL,
            headers={"User-Agent": "Forge-Neo-SAM3-Mask-Studio/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        tmp_path.replace(target)
        _log(f"LaMa model download complete: {target}")
        return target
    except Exception as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        raise RuntimeError(f"Failed to download LaMa model: {exc}") from exc


def load_model() -> tuple[bool, str]:
    """Load `big-lama.pt` TorchScript model (auto-downloading on first use)."""
    with _LOCK:
        if is_loaded():
            return True, "LaMa already loaded"

        try:
            import torch
        except Exception as exc:
            return False, f"PyTorch is not available: {exc}"

        try:
            model_path = ensure_model_downloaded()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _log(f"Loading LaMa model on {device}: {model_path.name} ...")
            model = torch.jit.load(str(model_path), map_location=device)
            model.float()
            model.eval()
            _STATE["model"] = model
            _STATE["device"] = device
            _STATE["model_path"] = str(model_path)
            _log(f"LaMa model loaded on {device}.")
            return True, f"LaMa loaded ({device})"
        except Exception as exc:
            return False, f"Failed to load LaMa model: {exc}"


def unload_model() -> tuple[bool, str]:
    """Unload LaMa model and free CUDA cache."""
    with _LOCK:
        _STATE["model"] = None
        _STATE["device"] = None
        _STATE["model_path"] = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        _log("Unloaded LaMa model.")
        return True, "LaMa unloaded"


def _pad_to_multiple(arr: np.ndarray, multiple: int = 8) -> tuple[np.ndarray, int, int]:
    h, w = arr.shape[:2]
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return arr, h, w
    padded = cv2.copyMakeBorder(arr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    return padded, h, w


def inpaint(
    image: Image.Image,
    mask: np.ndarray,
    *,
    pad_px: int = 128,
    dilate_px: int = 4,
    feather_px: int = 4,
    max_crop_dim: int = 1536,
    auto_unload: bool = False,
) -> Image.Image:
    """Erase/inpaint the masked region of `image` using LaMa with crop-and-paste blending."""
    import torch

    rgb = image.convert("RGB")
    w, h = rgb.size
    bm = mask_ops.ensure_binary_mask(mask, shape=(h, w))
    if not bm.any():
        return rgb

    if int(dilate_px) > 0:
        bm_proc = mask_ops.apply_grow_shrink(bm, int(dilate_px))
    else:
        bm_proc = bm

    ys, xs = np.nonzero(bm_proc > 0)
    if len(xs) == 0 or len(ys) == 0:
        return rgb

    margin = max(32, int(pad_px))
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(w, int(xs.max()) + 1 + margin)
    y1 = min(h, int(ys.max()) + 1 + margin)

    rgb_arr = np.asarray(rgb, dtype=np.uint8)
    crop_img = rgb_arr[y0:y1, x0:x1]
    crop_mask = bm_proc[y0:y1, x0:x1]
    orig_ch, orig_cw = crop_img.shape[:2]

    # Downscale oversized crops for VRAM safety, then upscale back cleanly
    scale = 1.0
    max_side = max(orig_ch, orig_cw)
    if max_side > max_crop_dim:
        scale = float(max_crop_dim) / float(max_side)
        new_w = max(8, int(round(orig_cw * scale)))
        new_h = max(8, int(round(orig_ch * scale)))
        proc_img = cv2.resize(crop_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        proc_mask = cv2.resize(crop_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    else:
        proc_img = crop_img
        proc_mask = crop_mask

    padded_img, ph, pw = _pad_to_multiple(proc_img, 8)
    padded_mask, _, _ = _pad_to_multiple(proc_mask, 8)

    with _LOCK:
        ok, err = load_model()
        if not ok:
            raise RuntimeError(err)

        model = _STATE["model"]
        device = _STATE["device"] or "cpu"

        img_t = (
            torch.from_numpy(padded_img.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
        )
        mask_t = (
            torch.from_numpy((padded_mask > 127).astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
        )

        # LaMa's FourierUnit (torch.fft.rfftn) does not support BFloat16/Float16 autocast.
        no_autocast = (
            torch.autocast(device_type="cuda", enabled=False)
            if str(device).startswith("cuda")
            else nullcontext()
        )
        with torch.inference_mode(), no_autocast:
            out_t = model(img_t, mask_t)
            out_np = (
                out_t[0]
                .permute(1, 2, 0)
                .clamp(0.0, 1.0)
                .mul(255.0)
                .byte()
                .cpu()
                .numpy()
            )

    out_crop = out_np[:ph, :pw]
    if scale < 1.0:
        out_crop = cv2.resize(out_crop, (orig_cw, orig_ch), interpolation=cv2.INTER_LINEAR)

    # Softly blend the inpainted region back into the original crop so non-masked pixels stay untouched
    blend_mask = crop_mask
    if int(feather_px) > 0:
        blend_mask = mask_ops.apply_feather(crop_mask, int(feather_px))
    alpha = blend_mask.astype(np.float32)[..., None] / 255.0
    composited_crop = np.clip(
        out_crop.astype(np.float32) * alpha + crop_img.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)

    result_arr = rgb_arr.copy()
    result_arr[y0:y1, x0:x1] = composited_crop

    if auto_unload:
        unload_model()

    return Image.fromarray(result_arr, mode="RGB")
