"""Image preprocessing and prediction helpers aligned with the MNIST format."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image
from scipy import ndimage


def _otsu_threshold(gray: np.ndarray) -> float:
    """Compute Otsu's optimal global threshold for a uint8-scaled array [0, 255]."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0.0, 256.0))
    total = gray.size
    if total == 0:
        return 127.0

    bins = np.arange(256, dtype=np.float64)
    sum_total = float(np.dot(bins, hist))

    weight_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_thresh = 127.0

    for t in range(256):
        weight_bg += float(hist[t])
        if weight_bg == 0.0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0.0:
            break
        sum_bg += float(t * hist[t])
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thresh = float(t)

    return best_thresh


def _to_grayscale_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a PIL image or numpy array into a 2D float32 grayscale array [0, 255]."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr_max = float(arr.max()) if arr.size else 1.0
            if arr_max <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            pil_img = Image.fromarray(arr, mode="L")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            pil_img = Image.fromarray(arr, mode="RGBA")
        elif arr.ndim == 3 and arr.shape[2] == 3:
            pil_img = Image.fromarray(arr, mode="RGB")
        else:
            pil_img = Image.fromarray(arr[..., 0], mode="L")
    else:
        pil_img = image

    # Handle images with alpha channel by compositing onto a contrasting background.
    if pil_img.mode in ("RGBA", "LA") or (
        pil_img.mode == "P" and "transparency" in pil_img.info
    ):
        rgba = pil_img.convert("RGBA")
        data = np.asarray(rgba, dtype=np.float32)
        alpha = data[..., 3]
        opaque_mask = alpha > 20
        if not np.any(opaque_mask):
            return np.zeros((rgba.height, rgba.width), dtype=np.float32)

        opaque_luma = (
            0.299 * data[..., 0] + 0.587 * data[..., 1] + 0.114 * data[..., 2]
        )[opaque_mask]
        # Light ink -> black backdrop; dark ink -> white backdrop.
        bg_color = (0, 0, 0, 255) if float(np.median(opaque_luma)) > 127.0 else (255, 255, 255, 255)
        bg = Image.new("RGBA", rgba.size, bg_color)
        pil_img = Image.alpha_composite(bg, rgba).convert("L")
    else:
        pil_img = pil_img.convert("L")

    return np.asarray(pil_img, dtype=np.float32)


def _border_pixels(arr: np.ndarray, width: int = 3) -> np.ndarray:
    """Return border pixels from the top, bottom, left, and right edges."""
    h, w = arr.shape
    b = max(1, min(width, h // 4, w // 4))
    strips = [
        arr[:b, :].ravel(),
        arr[-b:, :].ravel(),
        arr[:, :b].ravel(),
        arr[:, -b:].ravel(),
    ]
    return np.concatenate(strips)


def _flatten_uneven_background(gray: np.ndarray, light_background: bool) -> np.ndarray:
    """Suppress uneven paper lighting/shadows while preserving dark/light strokes."""
    border = _border_pixels(gray, width=max(2, min(gray.shape) // 40))
    if float(np.std(border)) <= 12.0:
        return gray

    # Estimate smooth illumination field and divide it out.
    sigma = max(12.0, min(gray.shape) / 8.0)
    bg_estimate = ndimage.gaussian_filter(gray, sigma=sigma)
    bg_estimate = np.maximum(bg_estimate, 1.0)
    if light_background:
        # Brighten shadowed paper toward 255 while keeping dark ink dark.
        normalized = np.clip((gray / bg_estimate) * 255.0, 0.0, 255.0)
    else:
        # Subtract glowing uneven dark background while keeping bright ink bright.
        normalized = np.clip(gray - bg_estimate * 0.85, 0.0, 255.0)
    return normalized


def _remove_small_components(mask: np.ndarray) -> np.ndarray:
    """Filter out tiny dust specks while preserving detached parts of a digit."""
    labeled, num_features = ndimage.label(mask)
    if num_features <= 1:
        return mask

    sizes = ndimage.sum(mask, labeled, index=np.arange(1, num_features + 1))
    max_size = float(np.max(sizes))
    if max_size <= 0:
        return mask

    min_keep = max(4.0, 0.015 * max_size)
    keep_labels = np.where(sizes >= min_keep)[0] + 1
    return np.isin(labeled, keep_labels)


def preprocess_digit_image(
    image: Image.Image | np.ndarray,
    invert_mode: str = "auto",
) -> np.ndarray | None:
    """Convert any drawn or uploaded digit image into a normalized 28x28 MNIST array.

    Returns a float32 array of shape (28, 28) with values in [0.0, 1.0] where the
    digit is bright on a dark background and centered by its center of mass.
    Returns None if no visible digit is found.
    """
    gray = _to_grayscale_array(image)
    if gray.size == 0 or gray.shape[0] < 2 or gray.shape[1] < 2:
        return None

    # Ignore completely flat/blank images quickly.
    dynamic_range = float(gray.max() - gray.min())
    if dynamic_range < 15.0:
        return None

    border = _border_pixels(gray, width=max(2, min(gray.shape) // 30))
    border_median = float(np.median(border))

    if invert_mode == "invert":
        light_bg = True
    elif invert_mode == "keep":
        light_bg = False
    else:
        light_bg = border_median > 127.0

    gray = _flatten_uneven_background(gray, light_background=light_bg)

    if light_bg:
        fg = 255.0 - gray
    else:
        fg = gray.copy()

    # Re-check after background flattening.
    fg_max = float(fg.max())
    if fg_max < 20.0:
        return None

    # Stretch contrast gently for faint pencil/pen uploads.
    if fg_max < 200.0:
        fg = fg * (255.0 / fg_max)

    otsu = _otsu_threshold(fg)
    # Keep soft anti-aliased stroke edges while clearing background noise.
    noise_floor = max(18.0, min(otsu * 0.55, 110.0))
    mask = fg > max(noise_floor, otsu * 0.72)

    if not np.any(mask):
        mask = fg > noise_floor
    if not np.any(mask):
        return None

    mask = _remove_small_components(mask)
    if not np.any(mask):
        return None

    # Keep intensity only where foreground survives noise filtering.
    # Allow a 1px halo around surviving components to preserve soft edges.
    halo = ndimage.binary_dilation(mask, iterations=1)
    cleaned = np.where(halo, np.clip(fg - noise_floor * 0.4, 0.0, 255.0), 0.0)
    if cleaned.max() <= 0:
        return None

    # Crop tightly to the digit bounding box.
    rows = np.any(cleaned > 0, axis=1)
    cols = np.any(cleaned > 0, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = cleaned[rmin : rmax + 1, cmin : cmax + 1]

    # Thicken razor-thin strokes (common in high-res pen/photo uploads) so they
    # do not disappear when downscaled to fit inside 20x20 pixels.
    h, w = cropped.shape
    max_dim = max(h, w)
    if max_dim > 60:
        active_ratio = float(np.mean(cropped > (0.25 * float(cropped.max()))))
        target_dilation = max(1, int(round(max_dim / 55.0)))
        if active_ratio < 0.14:
            # Thin stroke relative to bounding box: dilate more strongly.
            cropped = ndimage.grey_dilation(cropped, size=(target_dilation * 2 + 1, target_dilation * 2 + 1))
        elif max_dim > 160 and active_ratio < 0.22:
            cropped = ndimage.grey_dilation(cropped, size=(target_dilation + 1, target_dilation + 1))

    # Resize preserving aspect ratio so the longest side is 20 pixels (MNIST standard).
    crop_max = float(cropped.max())
    if crop_max <= 0:
        return None
    cropped_u8 = np.clip((cropped / crop_max) * 255.0, 0, 255).astype(np.uint8)
    pil_crop = Image.fromarray(cropped_u8, mode="L")

    if h >= w:
        new_h = 20
        new_w = max(1, int(round(w * 20.0 / h)))
    else:
        new_w = 20
        new_h = max(1, int(round(h * 20.0 / w)))

    resized = np.asarray(
        pil_crop.resize((new_w, new_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )

    # Place resized digit on a 28x28 canvas, then align by center of mass.
    canvas = np.zeros((28, 28), dtype=np.float32)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    total_mass = float(canvas.sum())
    if total_mass > 0:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = float(np.clip(13.5 - cy, -4.0, 4.0))
        shift_x = float(np.clip(13.5 - cx, -4.0, 4.0))
        canvas = ndimage.shift(
            canvas,
            shift=(shift_y, shift_x),
            order=1,
            mode="constant",
            cval=0.0,
        )

    # Normalize to [0.0, 1.0] float32 matching MNIST training scale.
    max_val = float(canvas.max())
    if max_val <= 0:
        return None
    canvas = np.clip(canvas / max_val, 0.0, 1.0).astype(np.float32)
    return canvas


def predict_digit(
    model,
    processed_28x28: np.ndarray,
    allowed_digits: Iterable[int] | None = None,
) -> tuple[int, float, dict[int, float]]:
    """Run prediction on a normalized 28x28 digit array.

    Returns (predicted_digit, confidence, probabilities_by_digit).
    When ``allowed_digits`` is provided (for example ``range(1, 10)``), probabilities
    outside that set are masked to 0 and the remaining probabilities are re-normalized.
    """
    features = processed_28x28.reshape(1, -1).astype(np.float32)
    raw_probs = model.predict_proba(features)[0]
    classes = [int(c) for c in model.classes_]

    if allowed_digits is not None:
        allowed_set = {int(d) for d in allowed_digits}
        filtered = {
            cls: float(prob)
            for cls, prob in zip(classes, raw_probs)
            if cls in allowed_set
        }
        total = sum(filtered.values())
        if total > 0:
            probs = {cls: val / total for cls, val in filtered.items()}
        else:
            uniform = 1.0 / len(filtered)
            probs = {cls: uniform for cls in filtered}
    else:
        probs = {cls: float(prob) for cls, prob in zip(classes, raw_probs)}

    predicted = max(probs, key=probs.get)
    confidence = probs[predicted]
    return predicted, confidence, probs
