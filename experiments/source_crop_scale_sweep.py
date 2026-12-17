#!/usr/bin/env python3
"""Check source crop margin against noise scale and displacement strength."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import output_roi_safety_study as roi

ROOT = Path(__file__).resolve().parents[1]
NOISE_SCALES = (12.0, 28.0, 50.0)
STRENGTHS = (8.0, 18.0, 32.0)
TILE_SIZE = 16


def main():
    background, heat, depth_scale, gx, gy = roi.get_inputs()
    active = roi.support(heat, gx, gy)
    coverage = roi.tile_coverage(active, TILE_SIZE)
    output_bounds = roi.bounds(coverage)
    x0, y0, x1, y1 = output_bounds
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    local = coverage[y0:y1, x0:x1]
    rows = []
    for strength in STRENGTHS:
        for noise_scale in NOISE_SCALES:
            dx, dy = roi.displacements(heat, depth_scale, gx, gy, strength, noise_scale)
            displacement = np.maximum(np.abs(dx[active]), np.abs(dy[active]))
            observed_component_max = float(displacement.max())
            observed_margin = math.ceil(observed_component_max) + 1
            conservative_margin = math.ceil(strength) + 1
            sx0 = max(0, x0 - conservative_margin)
            sy0 = max(0, y0 - conservative_margin)
            sx1 = min(roi.WIDTH, x1 + conservative_margin)
            sy1 = min(roi.HEIGHT, y1 + conservative_margin)
            crop = background[sy0:sy1, sx0:sx1]
            sampled = roi.linear_sample_crop(crop, xx, yy, dx[y0:y1, x0:x1], dy[y0:y1, x0:x1],
                                             sx0, sy0, roi.WIDTH, roi.HEIGHT)
            candidate = background[..., :3].copy()
            candidate_patch = candidate[y0:y1, x0:x1]
            candidate_patch[local] = sampled[local]
            reference = roi.study.image_sample_linear(background, dx, dy)
            diff = np.abs(reference.astype(np.int16) - candidate.astype(np.int16))
            observed_x0 = max(0, x0 - observed_margin)
            observed_y0 = max(0, y0 - observed_margin)
            observed_x1 = min(roi.WIDTH, x1 + observed_margin)
            observed_y1 = min(roi.HEIGHT, y1 + observed_margin)
            observed_crop = background[observed_y0:observed_y1, observed_x0:observed_x1]
            observed_sampled = roi.linear_sample_crop(
                observed_crop, xx, yy, dx[y0:y1, x0:x1], dy[y0:y1, x0:x1],
                observed_x0, observed_y0, roi.WIDTH, roi.HEIGHT)
            observed_candidate = background[..., :3].copy()
            observed_patch = observed_candidate[y0:y1, x0:x1]
            observed_patch[local] = observed_sampled[local]
            observed_diff = np.abs(reference.astype(np.int16) - observed_candidate.astype(np.int16))
            rows.append({
                "strengthPixels": strength,
                "noiseScalePixels": noise_scale,
                "observedMaxAbsDisplacementComponentPx": observed_component_max,
                "observedFrameSafeCropMarginPixels": observed_margin,
                "conservativeStrengthBoundCropMarginPixels": conservative_margin,
                "marginDifferencePixels": conservative_margin - observed_margin,
                "outputBoundsXYXY": output_bounds,
                "sourceCropBoundsXYXY": [sx0, sy0, sx1, sy1],
                "sourceCropPercent": float((sx1 - sx0) * (sy1 - sy0) / (roi.WIDTH * roi.HEIGHT) * 100.0),
                "changedPixelsVsFullRender": int(np.any(diff != 0, axis=2).sum()),
                "maxRgbDifference": int(diff.max()),
                "observedMarginSourceCropPercent": float((observed_x1 - observed_x0) * (observed_y1 - observed_y0) / (roi.WIDTH * roi.HEIGHT) * 100.0),
                "observedMarginChangedPixelsVsFullRender": int(np.any(observed_diff != 0, axis=2).sum()),
                "observedMarginMaxRgbDifference": int(observed_diff.max()),
            })

    report = {
        "study": "source-crop-margin-vs-noise-scale",
        "resolution": {"width": roi.WIDTH, "height": roi.HEIGHT},
        "fixedTimeSeconds": roi.TIME,
        "depthWeight": 0.65,
        "lensMix": 0.5,
        "tileSizePixels": TILE_SIZE,
        "noiseScalesPixels": list(NOISE_SCALES),
        "strengthsPixels": list(STRENGTHS),
        "outputSupportBoundsXYXY": roi.bounds(active),
        "outputTileBoundsXYXY": output_bounds,
        "cropRule": "ceil(maximum per-axis displacement component) + one source texel for bilinear footprint; conservative bound uses declared strength + one texel",
        "variants": rows,
        "limits": [
            "Single road mask and one fixed frame at 1.2 seconds; observed margin is frame-specific and cannot replace the declared strength bound for animation.",
            "CPU image model only; no GPU runtime measured.",
            "Crop bounds clip to screen; sampler uses the same global screen-edge clamp as the full texture.",
        ],
    }
    (ROOT / "assets/source-crop-scale-sweep.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), constrained_layout=True)
    for ax, strength in zip(axes, STRENGTHS):
        selected = [r for r in rows if r["strengthPixels"] == strength]
        observed = [r["observedMaxAbsDisplacementComponentPx"] for r in selected]
        ax.bar([str(int(r["noiseScalePixels"])) for r in selected], observed, color="#5b8db8")
        ax.axhline(strength, color="#c75050", linestyle="--", label="Declared strength bound")
        ax.set_title(f"Strength {strength:g}px")
        ax.set_xlabel("Noise scale (px)")
        ax.set_ylabel("Observed max component (px)")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(ROOT / "assets/source-crop-scale-sweep.png", dpi=160)
    print(json.dumps({"variants": rows}, indent=2))


if __name__ == "__main__":
    main()
