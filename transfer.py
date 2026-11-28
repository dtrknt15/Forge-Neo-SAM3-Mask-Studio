"""Inpaint upload transfer and masked RGBA PNG export (spec §5.5 & §5.6)."""

from __future__ import annotations

import base64
import io
import json
import re
import tempfile
import time
import zipfile
from itertools import count
from pathlib import Path

import numpy as np
from PIL import Image

import mask_ops
from i18n_helper import t

_COUNTER = count()


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _timestamped_filename(prefix: str = "sam3_mask_studio") -> str:
    now = time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    ms = int(now * 1000) % 1000
    seq = next(_COUNTER) % 1000
    return f"{prefix}_{stamp}_{ms:03d}_{seq:03d}.png"


def build_inpaint_pair(
    original_image: Image.Image,
    final_mask: np.ndarray,
) -> tuple[Image.Image, Image.Image]:
    """Build `(init_rgb, mask_rgba)` for Forge Neo's `img_inpaint_base` and `img_inpaint_mask`.

    `mask_rgba` carries the binary uint8 (0/255) mask across R, G, B and alpha so
    both Forge Neo's luminance reader and alpha-aware readers interpret white (255)
    as the inpaint region accurately.
    """
    rgb = original_image.convert("RGB")
    w, h = rgb.size
    gm = mask_ops.ensure_grayscale_mask(final_mask, shape=(h, w))
    mask_l = Image.fromarray(gm, mode="L")
    alpha_full = Image.new("L", (w, h), 255)
    mask_rgba = Image.merge("RGBA", (mask_l, mask_l, mask_l, alpha_full))
    return rgb, mask_rgba


def build_inpaint_transfer_payload(
    original_image: Image.Image,
    final_mask: np.ndarray,
) -> tuple[Image.Image, Image.Image, str, str]:
    """Prepare `(init_rgb, mask_rgba, payload_json, status_message)` for Inpaint upload transfer."""
    init_rgb, mask_rgba = build_inpaint_pair(original_image, final_mask)
    payload = json.dumps(
        {
            "image": _pil_to_b64_png(init_rgb),
            "mask": _pil_to_b64_png(mask_rgba),
        }
    )
    w, h = init_rgb.size
    msg = t("status.sent_to_inpaint", width=w, height=h)
    return init_rgb, mask_rgba, payload, msg


def build_img2img_transfer_payload(
    image: Image.Image,
) -> tuple[Image.Image, str, str]:
    """Prepare `(init_rgb, payload_json, status_message)` for standard `img2img` transfer."""
    init_rgb = image.convert("RGB")
    payload = json.dumps({"image": _pil_to_b64_png(init_rgb)})
    w, h = init_rgb.size
    msg = t("status.sent_to_img2img", width=w, height=h)
    return init_rgb, payload, msg


def render_masked_png(
    original_image: Image.Image,
    final_mask: np.ndarray,
    *,
    crop_to_mask: bool = False,
    white_background: bool = False,
    mask_only: bool = False,
) -> Image.Image:
    """Create a masked RGBA PNG (or B&W mask PNG) from `original_image` and `final_mask` (spec §5.6).

    - `mask_only=True`: grayscale mask (`0..255`) exported as RGB PNG.
    - `white_background=False` (default): transparent background (alpha = `final_mask`).
    - `white_background=True`: blends masked foreground onto opaque white `(255, 255, 255, 255)`.
    - `crop_to_mask=True`: crops output to the bounding box of `final_mask > 0`.
    """
    rgba = original_image.convert("RGBA")
    w, h = rgba.size
    gm = mask_ops.ensure_grayscale_mask(final_mask, shape=(h, w))

    if mask_only:
        out_img = Image.fromarray(gm, mode="L").convert("RGB")
    elif white_background:
        rgb_arr = np.asarray(rgba.convert("RGB"), dtype=np.float32)
        alpha_f = gm.astype(np.float32)[..., None] / 255.0
        blended = np.clip(rgb_arr * alpha_f + 255.0 * (1.0 - alpha_f), 0, 255).astype(np.uint8)
        out_img = Image.fromarray(blended, mode="RGB").convert("RGBA")
    else:
        r, g, b, _ = rgba.split()
        alpha = Image.fromarray(gm, mode="L")
        out_img = Image.merge("RGBA", (r, g, b, alpha))

    if crop_to_mask and gm.any():
        ys, xs = np.nonzero(gm > 0)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        out_img = out_img.crop((x0, y0, x1, y1))

    return out_img


def export_masked_png(
    original_image: Image.Image,
    final_mask: np.ndarray,
    *,
    crop_to_mask: bool = False,
    white_background: bool = False,
    mask_only: bool = False,
    save_dir: str | Path | None = None,
) -> tuple[Path, str, str]:
    """Save masked PNG (or B&W mask PNG) to disk and return `(saved_path, download_payload_json, status_msg)`."""
    out_img = render_masked_png(
        original_image,
        final_mask,
        crop_to_mask=crop_to_mask,
        white_background=white_background,
        mask_only=mask_only,
    )
    directory = Path(save_dir) if save_dir else Path(tempfile.gettempdir()) / "sam3_mask_studio"
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "sam3_mask_bw" if mask_only else "sam3_masked"
    out_path = directory / _timestamped_filename(prefix)
    out_img.save(out_path, format="PNG")

    payload = json.dumps(
        {
            "image": _pil_to_b64_png(out_img),
            "filename": out_path.name,
        }
    )
    msg = t("status.png_exported", path=str(out_path), width=out_img.width, height=out_img.height)
    return out_path, payload, msg


def _safe_layer_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", (name or "").strip()).strip("_")
    return cleaned[:48] or "layer"


def export_layers_zip(
    original_image: Image.Image,
    final_mask: np.ndarray,
    *,
    pos_prompt_masks: dict[str, np.ndarray] | None = None,
    neg_prompt_masks: dict[str, np.ndarray] | None = None,
    save_dir: str | Path | None = None,
) -> tuple[Path, str, str]:
    """Export final mask, RGBA cutout, and per-prompt mask layers into a ZIP archive."""
    directory = Path(save_dir) if save_dir else Path(tempfile.gettempdir()) / "sam3_mask_studio"
    directory.mkdir(parents=True, exist_ok=True)
    zip_name = _timestamped_filename("sam3_layers").replace(".png", ".zip")
    zip_path = directory / zip_name

    buf = io.BytesIO()
    layer_count = 0
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        final_bw = render_masked_png(original_image, final_mask, mask_only=True)
        final_rgba = render_masked_png(original_image, final_mask, mask_only=False)
        for fname, img in (("final_mask.png", final_bw), ("final_cutout_rgba.png", final_rgba)):
            ibuf = io.BytesIO()
            img.save(ibuf, format="PNG")
            zf.writestr(fname, ibuf.getvalue())
            layer_count += 1

        for prefix, pdict in (("pos", pos_prompt_masks or {}), ("neg", neg_prompt_masks or {})):
            for idx, (prompt_key, pmask) in enumerate(pdict.items(), start=1):
                safe = _safe_layer_name(prompt_key)
                mask_img = render_masked_png(original_image, pmask, mask_only=True)
                cut_img = render_masked_png(original_image, pmask, mask_only=False)
                for suffix, img in (("mask.png", mask_img), ("cutout.png", cut_img)):
                    ibuf = io.BytesIO()
                    img.save(ibuf, format="PNG")
                    zf.writestr(f"{prefix}_{idx:02d}_{safe}_{suffix}", ibuf.getvalue())
                layer_count += 1

    zip_bytes = buf.getvalue()
    zip_path.write_bytes(zip_bytes)
    payload = json.dumps(
        {
            "image": base64.b64encode(zip_bytes).decode("ascii"),
            "mime": "application/zip",
            "filename": zip_path.name,
        }
    )
    msg = t("status.layers_zip_exported", path=str(zip_path), count=layer_count)
    return zip_path, payload, msg
