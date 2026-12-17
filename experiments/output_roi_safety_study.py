#!/usr/bin/env python3
"""Check when output culling and source-texture cropping need different bounds."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as study

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 960, 540
TIME, NOISE_SCALE = 1.2, 28.0
STRENGTHS = (8.0, 18.0, 32.0)
TILE_SIZES = (8, 16, 32, 64)


def get_inputs():
    background = np.asarray(Image.open(ROOT / "assets/sample-road-background.png").convert("RGBA"), dtype=np.uint8)
    heat = np.asarray(Image.open(ROOT / "assets/sample-road-heat-mask.png").convert("L"), dtype=np.float32) / 255.0
    depth = np.asarray(Image.open(ROOT / "assets/sample-road-depth.png").convert("L"), dtype=np.float32) / 255.0
    depth_scale = 1.0 - 0.65 * (1.0 - (0.34 + 0.66 * depth))
    gx, gy = np.empty_like(heat), np.empty_like(heat)
    gx[:, 1:-1] = (heat[:, 2:] - heat[:, :-2]) * 0.5
    gx[:, 0], gx[:, -1] = (heat[:, 1] - heat[:, 0]) * 0.5, (heat[:, -1] - heat[:, -2]) * 0.5
    gy[1:-1] = (heat[2:] - heat[:-2]) * 0.5
    gy[0], gy[-1] = (heat[1] - heat[0]) * 0.5, (heat[-1] - heat[-2]) * 0.5
    return background, heat, depth_scale, gx, gy


def support(heat, gx, gy):
    return (heat > 0.0) | (gx != 0.0) | (gy != 0.0)


def bounds(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def tile_coverage(active, tile_size):
    h, w = active.shape
    rows, cols = (h + tile_size - 1) // tile_size, (w + tile_size - 1) // tile_size
    padded = np.zeros((rows * tile_size, cols * tile_size), dtype=bool)
    padded[:h, :w] = active
    tile_map = padded.reshape(rows, tile_size, cols, tile_size).transpose(0, 2, 1, 3).any(axis=(2, 3))
    full = np.repeat(np.repeat(tile_map, tile_size, axis=0), tile_size, axis=1)[:h, :w]
    return full


def displacements(heat, depth_scale, gx, gy, strength, noise_scale=NOISE_SCALE, time=TIME):
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    mask = heat * depth_scale
    nx, ny = study.noise_field(xx, yy, heat, mask, noise_scale, time)
    grad_x, grad_y = gx * depth_scale, gy * depth_scale
    length = np.hypot(grad_x, grad_y)
    amp = np.clip(length * 36.0, 0.0, 1.0)
    lens_x = np.divide(grad_x, length, out=np.zeros_like(grad_x), where=length > 1e-8) * amp
    lens_y = np.divide(grad_y, length, out=np.zeros_like(grad_y), where=length > 1e-8) * amp
    dx = strength * (0.5 * nx + 0.5 * lens_x)
    dy = strength * (0.5 * ny + 0.5 * lens_y)
    return dx, dy


def linear_sample_crop(crop, global_x, global_y, dx, dy, origin_x, origin_y, image_w, image_h):
    # Match the full-image sampler: clamp globally, then map into the cropped SRV.
    sx = np.clip(global_x + dx, 0.0, image_w - 1.0) - origin_x
    sy = np.clip(global_y + dy, 0.0, image_h - 1.0) - origin_y
    sx = np.clip(sx, 0.0, crop.shape[1] - 1.0)
    sy = np.clip(sy, 0.0, crop.shape[0] - 1.0)
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, crop.shape[1] - 1), np.minimum(y0 + 1, crop.shape[0] - 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    src = crop[..., :3]
    srgb = np.arange(256, dtype=np.float32) / 255.0
    to_linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    linear = np.arange(4097, dtype=np.float32) / 4096.0
    encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    to_srgb = np.floor(np.clip(encoded, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    top = to_linear[src[y0, x0]] * (1.0 - fx) + to_linear[src[y0, x1]] * fx
    bottom = to_linear[src[y1, x0]] * (1.0 - fx) + to_linear[src[y1, x1]] * fx
    values = top * (1.0 - fy) + bottom * fy
    return to_srgb[np.floor(np.clip(values, 0.0, 1.0) * 4096.0 + 0.5).astype(np.int32)]


def main():
    background, heat, depth_scale, gx, gy = get_inputs()
    active = support(heat, gx, gy)
    exact_bounds = bounds(active)
    rows = []
    candidates = {}
    references = {}
    parity = {}
    ref_check = np.asarray(Image.open(ROOT / "assets/heat-haze-fixed-frame.png").convert("RGB"), dtype=np.uint8)
    for strength in STRENGTHS:
        dx, dy = displacements(heat, depth_scale, gx, gy, strength)
        full = study.image_sample_linear(background, dx, dy)
        references[strength] = full
        if strength == STRENGTHS[0]:
            reference_delta = np.abs(full.astype(np.int16) - ref_check.astype(np.int16))
            parity = {"changedPixels": int(np.any(reference_delta != 0, axis=2).sum()),
                      "maxRgbDifference": int(reference_delta.max())}
        for size in TILE_SIZES:
            coverage = tile_coverage(active, size)
            output_bounds = bounds(coverage)
            expansion = int(np.ceil(strength)) + 1  # componentwise displacement bound plus bilinear footprint
            sx0 = max(0, output_bounds[0] - expansion)
            sy0 = max(0, output_bounds[1] - expansion)
            sx1 = min(WIDTH, output_bounds[2] + expansion)
            sy1 = min(HEIGHT, output_bounds[3] + expansion)
            cropped_source = background[sy0:sy1, sx0:sx1]
            candidate = background[..., :3].copy()
            yy, xx = np.mgrid[output_bounds[1]:output_bounds[3], output_bounds[0]:output_bounds[2]].astype(np.float32)
            local = coverage[output_bounds[1]:output_bounds[3], output_bounds[0]:output_bounds[2]]
            sampled = linear_sample_crop(
                cropped_source, xx, yy,
                dx[output_bounds[1]:output_bounds[3], output_bounds[0]:output_bounds[2]],
                dy[output_bounds[1]:output_bounds[3], output_bounds[0]:output_bounds[2]],
                sx0, sy0, WIDTH, HEIGHT)
            patch = candidate[output_bounds[1]:output_bounds[3], output_bounds[0]:output_bounds[2]]
            patch[local] = sampled[local]
            diff = np.abs(full.astype(np.int16) - candidate.astype(np.int16))
            rows.append({
                "strengthPixels": strength,
                "tileSize": size,
                "activeTilePixels": int(coverage.sum()),
                "activeTileCoveragePercent": float(coverage.mean() * 100.0),
                "outputBoundsXYXY": output_bounds,
                "outputBoundsPercent": float((output_bounds[2] - output_bounds[0]) * (output_bounds[3] - output_bounds[1]) / (WIDTH * HEIGHT) * 100.0),
                "sourceCropExpansionPixels": expansion,
                "sourceCropBoundsXYXY": [sx0, sy0, sx1, sy1],
                "sourceCropPercent": float((sx1 - sx0) * (sy1 - sy0) / (WIDTH * HEIGHT) * 100.0),
                "changedPixelsVsFullRender": int(np.any(diff != 0, axis=2).sum()),
                "maxRgbDifference": int(diff.max()),
            })
            candidates[(strength, size)] = candidate

    report = {
        "study": "output-roi-and-source-crop-safety",
        "resolution": {"width": WIDTH, "height": HEIGHT},
        "parameters": {"timeSeconds": TIME, "strengthValuesPixels": list(STRENGTHS), "noiseScalePixels": NOISE_SCALE,
                       "depthWeight": 0.65, "lensMix": 0.5},
        "effectSupport": "nonzero heat OR nonzero central-difference gradient",
        "effectSupportBoundsXYXY": exact_bounds,
        "effectSupportPixels": int(active.sum()),
        "sourceDisplacementComponentBoundPixels": "at most strengthPixels by construction (noise and lens components are clamped to [-1,1])",
        "fullRenderParityWithBrowserPngAtStrength8": parity,
        "tileVariants": rows,
        "conclusion": "Output dispatch ROI bounds effect support; source texture crop bounds must be dilated by the componentwise displacement bound plus filter footprint. No output-ROI dilation is needed when sampling the full source texture.",
        "limits": ["CPU image simulation, one input scene and one fixed frame.",
                   "The compared tile ROI is a conservative bounding rectangle around active tile coverage.",
                   "No GPU dispatch, timing, or native high-resolution source measured."],
    }
    (ROOT / "assets/output-roi-safety-study.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Compact visual: active support, tiled ROI render, and absolute difference.
    size = 16
    visual_strength = 32.0
    candidate = candidates[(visual_strength, size)]
    full = references[visual_strength]
    diff = np.max(np.abs(full.astype(np.int16) - candidate.astype(np.int16)), axis=2)
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), constrained_layout=True)
    source = Image.fromarray(background[..., :3]).convert("RGB")
    draw = ImageDraw.Draw(source)
    bx0, by0, bx1, by1 = exact_bounds
    tile = next(r for r in rows if r["tileSize"] == size and r["strengthPixels"] == visual_strength)
    sx0, sy0, sx1, sy1 = tile["sourceCropBoundsXYXY"]
    draw.rectangle((bx0, by0, bx1 - 1, by1 - 1), outline=(40, 120, 255), width=2)
    draw.rectangle((sx0, sy0, sx1 - 1, sy1 - 1), outline=(30, 220, 90), width=2)
    axes[0].imshow(source)
    axes[0].set_title("Output support (blue) / source crop (green)")
    axes[1].imshow(candidates[(8.0, size)])
    axes[1].set_title("8px strength · ROI render")
    axes[2].imshow(candidates[(18.0, size)])
    axes[2].set_title("18px strength · ROI render")
    axes[3].imshow(candidate)
    axes[3].set_title("32px strength · ROI render")
    axes[4].imshow(diff, cmap="magma", vmin=0, vmax=max(1, int(diff.max())))
    axes[4].set_title(f"32px absolute diff; max={diff.max()}")
    for ax in axes:
        ax.axis("off")
    fig.savefig(ROOT / "assets/output-roi-safety-study.png", dpi=150)
    print(json.dumps({"supportBounds": exact_bounds, "parity": report["fullRenderParityWithBrowserPngAtStrength8"],
                      "variants": rows}, indent=2))


if __name__ == "__main__":
    main()
