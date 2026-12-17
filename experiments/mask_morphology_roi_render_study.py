#!/usr/bin/env python3
"""Render full-screen and support-tiled variants for six heat-mask shapes."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mask_morphology_tile_study as morph
import noise_resolution_quality_sweep as render
import output_roi_safety_study as roi

ROOT = Path(__file__).resolve().parents[1]
TILE_SIZE = 16
STRENGTHS = (8.0, 18.0)
SCALE, TIME = 28.0, 1.2


def gradient(mask):
    field = mask.astype(np.float32) / 255.0
    gx, gy = np.zeros_like(field), np.zeros_like(field)
    gx[:, 1:-1] = (field[:, 2:] - field[:, :-2]) * 0.5
    gx[:, 0] = (field[:, 1] - field[:, 0]) * 0.5
    gx[:, -1] = (field[:, -1] - field[:, -2]) * 0.5
    gy[1:-1] = (field[2:] - field[:-2]) * 0.5
    gy[0] = (field[1] - field[0]) * 0.5
    gy[-1] = (field[-1] - field[-2]) * 0.5
    return gx, gy


def render_roi(background, full_dx, full_dy, coverage):
    bounds = roi.bounds(coverage)
    x0, y0, x1, y1 = bounds
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    sampled = roi.linear_sample_crop(
        background, xx, yy, full_dx[y0:y1, x0:x1], full_dy[y0:y1, x0:x1],
        0, 0, background.shape[1], background.shape[0])
    out = background[..., :3].copy()
    patch = out[y0:y1, x0:x1]
    patch[coverage[y0:y1, x0:x1]] = sampled[coverage[y0:y1, x0:x1]]
    return out, bounds


def main():
    background = np.asarray(Image.open(ROOT / "assets/sample-road-background.png").convert("RGBA"), dtype=np.uint8)
    depth = np.asarray(Image.open(ROOT / "assets/sample-road-depth.png").convert("L"), dtype=np.float32) / 255.0
    depth_scale = 1.0 - 0.65 * (1.0 - (0.34 + 0.66 * depth))
    width, height = background.shape[1], background.shape[0]
    morph.WIDTH, morph.HEIGHT = width, height
    cases = morph.morphology_masks()
    rows, display = [], {}
    for name, mask8 in cases.items():
        mask = mask8.astype(np.float32) / 255.0
        gx, gy = gradient(mask8)
        support = (mask > 0.0) | (gx != 0.0) | (gy != 0.0)
        coverage, tile_map = morph.tile_cover(support, TILE_SIZE)
        assert np.all(coverage | ~support)
        active_tiles = int(tile_map.sum())
        bounds = roi.bounds(coverage)
        for strength in STRENGTHS:
            dx, dy = roi.displacements(mask, depth_scale, gx, gy, strength, SCALE, TIME)
            full = render.image_sample_linear(background, dx, dy)
            candidate, render_bounds = render_roi(background, dx, dy, coverage)
            diff = np.abs(full.astype(np.int16) - candidate.astype(np.int16))
            rows.append({
                "maskName": name,
                "strengthPixels": strength,
                "noiseScalePixels": SCALE,
                "fixedTimeSeconds": TIME,
                "tileSizePixels": TILE_SIZE,
                "activeTiles": active_tiles,
                "supportPixels": int(support.sum()),
                "tileCoveragePixels": int(coverage.sum()),
                "tileCoveragePercent": float(coverage.mean() * 100.0),
                "outputBoundsXYXY": bounds,
                "changedPixelsVsFull": int(np.any(diff != 0, axis=2).sum()),
                "maeRgbVsFull": float(diff.mean()),
                "maxRgbDifferenceVsFull": int(diff.max()),
                "supportFullyCovered": bool(np.all(coverage | ~support)),
            })
            if strength == 18.0:
                display[name] = (full, candidate, diff)

    report = {
        "study": "mask-morphology-tiled-render-parity",
        "resolution": {"width": width, "height": height},
        "tileSizePixels": TILE_SIZE,
        "strengthsPixels": list(STRENGTHS),
        "noiseScalePixels": SCALE,
        "fixedTimeSeconds": TIME,
        "depthWeight": 0.65,
        "lensMix": 0.5,
        "supportRule": "heat mask nonzero OR central-difference gradient nonzero",
        "results": rows,
        "limits": ["CPU image simulation; no GPU timing or wavefront divergence measured.",
                   "Six masks share one procedural road background and one fixed time.",
                   "Tiled render is limited to conservative active tile coverage, then samples the full source image."],
    }
    (ROOT / "assets/mask-morphology-roi-render-study.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(len(display), 3, figsize=(12, 2.0 * len(display)), constrained_layout=True)
    for i, (name, (full, candidate, diff)) in enumerate(display.items()):
        axes[i, 0].imshow(full)
        axes[i, 0].set_title(f"{name}: full screen")
        axes[i, 1].imshow(candidate)
        axes[i, 1].set_title("16px active-tile ROI")
        axes[i, 2].imshow(np.max(diff, axis=2), cmap="magma", vmin=0, vmax=1)
        axes[i, 2].set_title(f"RGB difference; max={diff.max()}")
        for ax in axes[i]:
            ax.axis("off")
    fig.savefig(ROOT / "assets/mask-morphology-roi-render-study.png", dpi=150)
    print(json.dumps({"count": len(rows), "allZeroDiff": all(r["changedPixelsVsFull"] == 0 and r["maxRgbDifferenceVsFull"] == 0 for r in rows),
                      "strength8Parity": [r for r in rows if r["strengthPixels"] == 8.0],
                      "strength18Parity": [r for r in rows if r["strengthPixels"] == 18.0]}, indent=2))


if __name__ == "__main__":
    main()
