#!/usr/bin/env python3
"""Sweep heat-noise field resolution, spatial scale and strength (NumPy/Pillow/Matplotlib)."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
W, H = 960, 540
TIME = 1.2
FPS_REFERENCE_STRENGTHS = (8.0, 18.0)
NOISE_SCALES = (12.0, 28.0, 50.0)
FIELD_FACTORS = (1, 2, 3, 4)  # 1=full, 2=half, 3=third, 4=quarter linear resolution
DEPTH_WEIGHT = 0.65
LENS_MIX = 0.5
LENS_GAIN = 36.0


def gray(path):
    return np.asarray(Image.open(ROOT / path).convert("L"), dtype=np.float32) / 255.0


def sample_bilinear(field, x_positions, y_positions):
    x = np.clip(np.asarray(x_positions, dtype=np.float32), 0.0, field.shape[1] - 1.0)
    y = np.clip(np.asarray(y_positions, dtype=np.float32), 0.0, field.shape[0] - 1.0)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, field.shape[1] - 1), np.minimum(y0 + 1, field.shape[0] - 1)
    fx, fy = (x - x0)[None, :], (y - y0)[:, None]
    top = field[np.ix_(y0, x0)] * (1.0 - fx) + field[np.ix_(y0, x1)] * fx
    bottom = field[np.ix_(y1, x0)] * (1.0 - fx) + field[np.ix_(y1, x1)] * fx
    return top * (1.0 - fy) + bottom * fy


def image_sample_linear(background, dx, dy):
    sy, sx = np.mgrid[0:H, 0:W].astype(np.float32)
    sx = np.clip(sx + dx, 0.0, W - 1.0)
    sy = np.clip(sy + dy, 0.0, H - 1.0)
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    source = background[..., :3]
    vals = np.arange(256, dtype=np.float32) / 255.0
    srgb_to_linear = np.where(vals <= 0.04045, vals / 12.92, ((vals + 0.055) / 1.055) ** 2.4).astype(np.float32)
    lut_in = np.arange(4097, dtype=np.float32) / 4096.0
    encoded = np.where(lut_in <= 0.0031308, 12.92 * lut_in,
                       1.055 * np.power(lut_in, 1.0 / 2.4) - 0.055)
    linear_to_srgb = np.floor(np.clip(encoded, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    p00 = srgb_to_linear[source[y0, x0]]
    p10 = srgb_to_linear[source[y0, x1]]
    p01 = srgb_to_linear[source[y1, x0]]
    p11 = srgb_to_linear[source[y1, x1]]
    top = p00 + (p10 - p00) * fx
    bottom = p01 + (p11 - p01) * fx
    linear = top + (bottom - top) * fy
    indices = np.floor(np.clip(linear, 0.0, 1.0) * 4096.0 + 0.5).astype(np.int32)
    out = linear_to_srgb[indices]
    static = (dx == 0.0) & (dy == 0.0)
    out[static] = source[static]
    return out


def noise_field(x, y, heat, mask, scale, time, pixel_scale=1.0):
    # pixel_scale maps output pixels back into the base 960x540 coordinate system.
    scale_factor = max(0.45, scale / (28.0 * pixel_scale))
    phase = time * 1.25
    flow_y = time * 34.0 * heat
    nx = (x / pixel_scale) / scale_factor
    ny = (y / pixel_scale) - flow_y
    smooth = (np.sin(nx * 0.017 + ny * 0.011 + phase)
              + 0.55 * np.sin(nx * 0.043 - ny * 0.019 - phase * 0.72)
              + 0.27 * np.sin(nx * 0.009 + ny * 0.038 + phase * 1.31))
    dx = np.clip(smooth * mask, -1.0, 1.0)
    dy = np.clip(np.sin((x / pixel_scale) * 0.025 + time * 1.8) * 0.12 * mask, -1.0, 1.0)
    return dx, dy


def build_displacement(heat, depth_scale, gx, gy, background, scale, strength, factor, time=TIME, pixel_scale=1.0):
    mask = heat * depth_scale
    active_heat_count = int((heat > 0.0).sum())
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lens_xg, lens_yg = gx * depth_scale, gy * depth_scale
    lens_len = np.hypot(lens_xg, lens_yg)
    lens_amp = np.clip(lens_len * LENS_GAIN * pixel_scale, 0.0, 1.0)
    lens_x = np.divide(lens_xg, lens_len, out=np.zeros_like(lens_xg), where=lens_len > 1e-8) * lens_amp
    lens_y = np.divide(lens_yg, lens_len, out=np.zeros_like(lens_yg), where=lens_len > 1e-8) * lens_amp

    full_nx, full_ny = noise_field(xx, yy, heat, mask, scale, time, pixel_scale)
    if factor == 1:
        approx_nx, approx_ny = full_nx, full_ny
        lattice_count = active_heat_count
    else:
        low_w, low_h = W // factor, H // factor
        offset = (factor - 1.0) * 0.5
        low_x = offset + factor * np.arange(low_w, dtype=np.float32)
        low_y = offset + factor * np.arange(low_h, dtype=np.float32)
        low_heat = sample_bilinear(heat, low_x, low_y)
        low_depth = sample_bilinear(depth_scale, low_x, low_y)
        low_mask = low_heat * low_depth
        low_yy, low_xx = np.meshgrid(low_y, low_x, indexing="ij")
        low_nx, low_ny = noise_field(low_xx, low_yy, low_heat, low_mask, scale, time, pixel_scale)
        out_x = (np.arange(W, dtype=np.float32) - offset) / factor
        out_y = (np.arange(H, dtype=np.float32) - offset) / factor
        approx_nx = sample_bilinear(low_nx, out_x, out_y)
        approx_ny = sample_bilinear(low_ny, out_x, out_y)
        # The composite pass evaluates noise only for pixels inside the heat mask.
        approx_nx = np.where(heat > 0.0, approx_nx, 0.0)
        approx_ny = np.where(heat > 0.0, approx_ny, 0.0)
        lattice_count = low_w * low_h

    active_y, active_x = np.nonzero(heat > 0.0)
    offset = (factor - 1.0) * 0.5
    sample_x = np.clip((active_x.astype(np.float32) - offset) / factor, 0.0, W // factor - 1.0)
    sample_y = np.clip((active_y.astype(np.float32) - offset) / factor, 0.0, H // factor - 1.0)
    x0_roi = np.floor(sample_x).astype(np.int32)
    y0_roi = np.floor(sample_y).astype(np.int32)
    x1_roi = np.minimum(x0_roi + 1, W // factor - 1)
    y1_roi = np.minimum(y0_roi + 1, H // factor - 1)
    roi_field_texels = int((x1_roi.max() - x0_roi.min() + 1) * (y1_roi.max() - y0_roi.min() + 1))

    exact_dx = strength * ((1.0 - LENS_MIX) * full_nx + LENS_MIX * lens_x)
    exact_dy = strength * ((1.0 - LENS_MIX) * full_ny + LENS_MIX * lens_y)
    approx_dx = strength * ((1.0 - LENS_MIX) * approx_nx + LENS_MIX * lens_x)
    approx_dy = strength * ((1.0 - LENS_MIX) * approx_ny + LENS_MIX * lens_y)
    heat_active = heat > 0.0
    displacement_error = np.hypot(approx_dx - exact_dx, approx_dy - exact_dy)
    source_render = image_sample_linear(background, exact_dx, exact_dy)
    candidate_render = image_sample_linear(background, approx_dx, approx_dy)
    diff = np.abs(source_render.astype(np.int16) - candidate_render.astype(np.int16))
    changed = np.any(diff != 0, axis=2)
    vals = displacement_error[heat_active]
    row = {
        "fieldFactor": factor,
        "fieldWidth": W // factor,
        "fieldHeight": H // factor,
        "fieldEvaluationsPerFrame": lattice_count,
        "fieldEvaluationsVsFullResolutionActiveHeat": lattice_count / active_heat_count,
        "minRoiFieldTexelsForActiveHeatBounds": roi_field_texels,
        "minRoiTexelsVsFullResolutionActiveHeat": roi_field_texels / active_heat_count,
        "scalePx": scale,
        "strengthPx": strength,
        "displacementErrorPx": {
            "mean": float(vals.mean()), "p95": float(np.percentile(vals, 95)),
            "p99": float(np.percentile(vals, 99)), "max": float(vals.max()),
        },
        "imageDifference": {
            "changedPixels": int(changed.sum()),
            "changedPixelPercent": float(changed.mean() * 100.0),
            "maeRgb": float(diff.mean()),
            "rmseRgb": float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))),
            "maxAbsDiff": int(diff.max()),
        },
    }
    return row, source_render, candidate_render


def main():
    heat = gray("assets/sample-road-heat-mask.png")
    depth = gray("assets/sample-road-depth.png")
    background = np.asarray(Image.open(ROOT / "assets/sample-road-background.png").convert("RGBA"), dtype=np.uint8)
    depth_scale = 1.0 - DEPTH_WEIGHT * (1.0 - (0.34 + 0.66 * depth))
    gx, gy = np.empty_like(heat), np.empty_like(heat)
    gx[:, 1:-1] = (heat[:, 2:] - heat[:, :-2]) * 0.5
    gx[:, 0], gx[:, -1] = (heat[:, 1] - heat[:, 0]) * 0.5, (heat[:, -1] - heat[:, -2]) * 0.5
    gy[1:-1] = (heat[2:] - heat[:-2]) * 0.5
    gy[0], gy[-1] = (heat[1] - heat[0]) * 0.5, (heat[-1] - heat[-2]) * 0.5

    results = []
    reference_checks = []
    showcase = None
    for strength in FPS_REFERENCE_STRENGTHS:
        for scale in NOISE_SCALES:
            for factor in FIELD_FACTORS:
                row, exact_image, candidate_image = build_displacement(
                    heat, depth_scale, gx, gy, background, scale, strength, factor)
                results.append(row)
                if factor == 1 and scale == 28.0 and strength == 8.0:
                    browser_frame = np.asarray(Image.open(ROOT / "assets/heat-haze-fixed-frame.png").convert("RGB"), dtype=np.uint8)
                    diff = np.abs(exact_image.astype(np.int16) - browser_frame.astype(np.int16))
                    reference_checks.append({
                        "browserFixedFrameChangedPixels": int(np.any(diff != 0, axis=2).sum()),
                        "browserFixedFrameMaeRgb": float(diff.mean()),
                        "browserFixedFrameMaxAbsDiff": int(diff.max()),
                    })
                if factor in (1, 2, 4) and scale == 12.0 and strength == 18.0:
                    showcase = showcase or {"background": background[..., :3], "reference": exact_image}
                    showcase[f"factor{factor}"] = candidate_image

    report = {
        "study": "heat-haze-field-resolution-scale-strength-sweep",
        "resolution": {"width": W, "height": H},
        "fixedTimeSeconds": TIME,
        "depthWeightPercent": DEPTH_WEIGHT * 100.0,
        "lensMixPercent": LENS_MIX * 100.0,
        "sourceImages": {"background": "assets/sample-road-background.png",
                         "heatMask": "assets/sample-road-heat-mask.png",
                         "depthMap": "assets/sample-road-depth.png"},
        "fieldFactors": list(FIELD_FACTORS),
        "noiseScalesPx": list(NOISE_SCALES),
        "strengthsPx": list(FPS_REFERENCE_STRENGTHS),
        "activeHeatPixels": int((heat > 0.0).sum()),
        "variants": results,
        "referenceParity": reference_checks[0],
        "limits": ["One fixed time and one road scene; temporal sweep is documented separately.",
                   "Field evaluation counts exclude texture traffic, extra pass overhead and ROI dispatch setup.",
                   "CPU model only; no GPU timing."],
    }
    output_json = ROOT / "assets/noise-resolution-quality-sweep.json"
    output_png = ROOT / "assets/noise-resolution-quality-sweep.png"
    image_png = ROOT / "assets/noise-resolution-render-comparison.png"
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for row_index, strength in enumerate(FPS_REFERENCE_STRENGTHS):
        selected = [r for r in results if r["strengthPx"] == strength and r["fieldFactor"] != 1]
        for col_index, (metric, title) in enumerate((("maeRgb", "Final-image MAE (0–255 RGB)"),
                                                      ("p95", "Displacement-error p95 (px)"))):
            matrix = np.asarray([[next(r for r in selected if r["scalePx"] == scale and r["fieldFactor"] == factor)["imageDifference"][metric]
                                  if metric == "maeRgb" else
                                  next(r for r in selected if r["scalePx"] == scale and r["fieldFactor"] == factor)["displacementErrorPx"][metric]
                                  for factor in FIELD_FACTORS[1:]] for scale in NOISE_SCALES])
            ax = axes[row_index, col_index]
            im = ax.imshow(matrix, cmap="magma", aspect="auto")
            ax.set_xticks(range(len(FIELD_FACTORS) - 1), [f"1/{f}" for f in FIELD_FACTORS[1:]])
            ax.set_yticks(range(len(NOISE_SCALES)), [str(s) for s in NOISE_SCALES])
            ax.set_xlabel("Noise-field linear resolution")
            ax.set_ylabel("Noise scale (px)")
            ax.set_title(f"{title} · strength {strength:g}px")
            for y in range(matrix.shape[0]):
                for x in range(matrix.shape[1]):
                    ax.text(x, y, f"{matrix[y, x]:.4g}", ha="center", va="center", color="white", fontsize=8)
            fig.colorbar(im, ax=ax, shrink=0.82)
    fig.savefig(output_png, dpi=160)

    fig2, axes2 = plt.subplots(1, 4, figsize=(12, 4), constrained_layout=True)
    axes2[0].imshow(showcase["background"]); axes2[0].set_title("Background")
    axes2[1].imshow(showcase["reference"]); axes2[1].set_title("Full-resolution reference")
    axes2[2].imshow(showcase["factor2"]); axes2[2].set_title("Half-resolution field")
    diff = np.abs(showcase["factor4"].astype(np.int16) - showcase["reference"].astype(np.int16))
    active_y, active_x = np.nonzero(heat > 0.0)
    x0, x1, y0, y1 = int(active_x.min()), int(active_x.max() + 1), int(active_y.min()), int(active_y.max() + 1)
    axes2[3].imshow(np.clip(diff[y0:y1, x0:x1].astype(np.float32) * 16.0, 0, 255).astype(np.uint8), aspect="auto")
    axes2[3].set_title("16x quarter-field RGB diff · heat ROI")
    for ax in axes2: ax.axis("off")
    fig2.savefig(image_png, dpi=160)
    print(json.dumps({"json": str(output_json), "sweepPlot": str(output_png),
                      "renderComparison": str(image_png), "referenceParity": reference_checks[0],
                      "variants": len(results)}, indent=2))


if __name__ == "__main__":
    main()
