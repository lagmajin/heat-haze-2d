#!/usr/bin/env python3
"""Measure source crop margins over a sampled 60fps heat-haze interval."""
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
FPS, DURATION = 60, 2.0
TILE_SIZE = 16


def active_displacement_maxima(heat, depth_scale, gx, gy, noise_scale, times):
    active = roi.support(heat, gx, gy)
    yy, xx = np.mgrid[0:roi.HEIGHT, 0:roi.WIDTH].astype(np.float32)
    x, y = xx[active], yy[active]
    hot = heat[active]
    mask = (heat * depth_scale)[active]
    grad_x, grad_y = (gx * depth_scale)[active], (gy * depth_scale)[active]
    grad_len = np.hypot(grad_x, grad_y)
    amp = np.clip(grad_len * 36.0, 0.0, 1.0)
    lens_x = np.divide(grad_x, grad_len, out=np.zeros_like(grad_x), where=grad_len > 1e-8) * amp
    lens_y = np.divide(grad_y, grad_len, out=np.zeros_like(grad_y), where=grad_len > 1e-8) * amp
    scale_factor = max(0.45, noise_scale / 28.0)
    nx = x / scale_factor
    maxima = []
    for time in times:
        phase = time * 1.25
        flow_y = time * 34.0 * hot
        ny = y - flow_y
        smooth = (np.sin(nx * 0.017 + ny * 0.011 + phase)
                  + 0.55 * np.sin(nx * 0.043 - ny * 0.019 - phase * 0.72)
                  + 0.27 * np.sin(nx * 0.009 + ny * 0.038 + phase * 1.31))
        noise_x = np.clip(smooth * mask, -1.0, 1.0)
        noise_y = np.clip(np.sin(x * 0.025 + time * 1.8) * 0.12 * mask, -1.0, 1.0)
        dx_unit = 0.5 * noise_x + 0.5 * lens_x
        dy_unit = 0.5 * noise_y + 0.5 * lens_y
        maxima.append(float(max(np.max(np.abs(dx_unit)), np.max(np.abs(dy_unit)))))
    maxima = np.asarray(maxima, dtype=np.float64)
    worst_index = int(np.argmax(maxima))
    return float(maxima[worst_index]), float(times[worst_index])


def crop_render_diff(background, heat, active, output_bounds, strength, noise_scale, time, depth_scale, gx, gy, margin):
    dx, dy = roi.displacements(heat, depth_scale, gx, gy, strength, noise_scale, time)
    reference = roi.study.image_sample_linear(background, dx, dy)
    x0, y0, x1, y1 = output_bounds
    sx0, sy0 = max(0, x0 - margin), max(0, y0 - margin)
    sx1, sy1 = min(roi.WIDTH, x1 + margin), min(roi.HEIGHT, y1 + margin)
    crop = background[sy0:sy1, sx0:sx1]
    xx, yy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    sampled = roi.linear_sample_crop(crop, xx, yy, dx[y0:y1, x0:x1], dy[y0:y1, x0:x1],
                                     sx0, sy0, roi.WIDTH, roi.HEIGHT)
    candidate = background[..., :3].copy()
    patch = candidate[y0:y1, x0:x1]
    local_support = active[y0:y1, x0:x1]
    patch[local_support] = sampled[local_support]
    diff = np.abs(reference.astype(np.int16) - candidate.astype(np.int16))
    return int(np.any(diff != 0, axis=2).sum()), int(diff.max()), [sx0, sy0, sx1, sy1]


def main():
    background, heat, depth_scale, gx, gy = roi.get_inputs()
    active = roi.support(heat, gx, gy)
    coverage = roi.tile_coverage(active, TILE_SIZE)
    output_bounds = roi.bounds(coverage)
    times = np.linspace(0.0, DURATION, int(FPS * DURATION) + 1)
    rows = []
    for scale in NOISE_SCALES:
        unit_max, worst_time = active_displacement_maxima(heat, depth_scale, gx, gy, scale, times)
        for strength in STRENGTHS:
            observed_max = unit_max * strength
            sampled_margin = math.ceil(observed_max) + 1
            declared_margin = math.ceil(strength) + 1
            changed, max_diff, sampled_crop_bounds = crop_render_diff(
                background, heat, active, output_bounds, strength, scale, worst_time,
                depth_scale, gx, gy, sampled_margin)
            declared_changed, declared_max_diff, declared_crop_bounds = crop_render_diff(
                background, heat, active, output_bounds, strength, scale, worst_time,
                depth_scale, gx, gy, declared_margin)
            rows.append({
                "noiseScalePixels": scale,
                "strengthPixels": strength,
                "worstSampledTimeSeconds": worst_time,
                "framesSearched": len(times),
                "maxUnitDisplacementComponent": unit_max,
                "sampledTemporalMaxAbsDisplacementComponentPixels": observed_max,
                "sampledTemporalCropMarginPixels": sampled_margin,
                "declaredStrengthCropMarginPixels": declared_margin,
                "sampledCropBoundsXYXY": sampled_crop_bounds,
                "sampledCropPercent": float((sampled_crop_bounds[2] - sampled_crop_bounds[0]) *
                                             (sampled_crop_bounds[3] - sampled_crop_bounds[1]) /
                                             (roi.WIDTH * roi.HEIGHT) * 100.0),
                "declaredCropBoundsXYXY": declared_crop_bounds,
                "declaredCropPercent": float((declared_crop_bounds[2] - declared_crop_bounds[0]) *
                                              (declared_crop_bounds[3] - declared_crop_bounds[1]) /
                                              (roi.WIDTH * roi.HEIGHT) * 100.0),
                "sampledMarginChangedPixelsVsFull": changed,
                "sampledMarginMaxRgbDifference": max_diff,
                "declaredMarginChangedPixelsVsFull": declared_changed,
                "declaredMarginMaxRgbDifference": declared_max_diff,
            })

    report = {
        "study": "source-crop-temporal-margin-sweep",
        "resolution": {"width": roi.WIDTH, "height": roi.HEIGHT},
        "timeRangeSeconds": [0.0, DURATION],
        "fps": FPS,
        "frames": len(times),
        "noiseScalesPixels": list(NOISE_SCALES),
        "strengthsPixels": list(STRENGTHS),
        "tileSizePixels": TILE_SIZE,
        "outputSupportBoundsXYXY": roi.bounds(active),
        "outputTileBoundsXYXY": output_bounds,
        "cropMarginRule": "ceil(max over support and sampled frames of max(abs(dx),abs(dy))) + 1 texel for bilinear footprint",
        "variants": rows,
        "limits": [
            "Temporal extrema are sampled at 60fps over 0-2 seconds, not continuous-time analytic bounds.",
            "Single road mask and background scene; source images are 960x540.",
            "CPU image model only; no GPU rendering or timing.",
        ],
    }
    (ROOT / "assets/source-crop-temporal-sweep.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for strength in STRENGTHS:
        selected = [r for r in rows if r["strengthPixels"] == strength]
        ax.plot([r["noiseScalePixels"] for r in selected],
                [r["sampledTemporalCropMarginPixels"] for r in selected],
                marker="o", label=f"Sampled margin · strength {strength:g}px")
        ax.axhline(math.ceil(strength) + 1, linestyle="--", alpha=0.45)
    ax.set_xlabel("Noise scale (px)")
    ax.set_ylabel("Source crop margin (px)")
    ax.set_xticks(NOISE_SCALES)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(ROOT / "assets/source-crop-temporal-sweep.png", dpi=160)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
