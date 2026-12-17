#!/usr/bin/env python3
"""Compare full and half-resolution heat noise; requires numpy, Pillow, matplotlib."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 960, 540
FPS = 60
DURATION = 2.0
STRENGTH = 8.0
NOISE_SCALE_PX = 28.0
DEPTH_WEIGHT = 0.65
LENS_MIX = 0.5


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def metrics(values):
    a = np.asarray(values, dtype=np.float64)
    return {
        "meanPx": float(a.mean()),
        "rmsPx": float(np.sqrt(np.mean(a * a))),
        "p95Px": float(np.percentile(a, 95)),
        "p99Px": float(np.percentile(a, 99)),
        "maxPx": float(a.max()),
    }


def sample_bilinear(field, x_positions, y_positions):
    x = np.clip(np.asarray(x_positions, dtype=np.float32), 0.0, field.shape[1] - 1.0)
    y = np.clip(np.asarray(y_positions, dtype=np.float32), 0.0, field.shape[0] - 1.0)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, field.shape[1] - 1), np.minimum(y0 + 1, field.shape[0] - 1)
    fx, fy = (x - x0)[None, :], (y - y0)[:, None]
    top = field[np.ix_(y0, x0)] * (1.0 - fx) + field[np.ix_(y0, x1)] * fx
    bottom = field[np.ix_(y1, x0)] * (1.0 - fx) + field[np.ix_(y1, x1)] * fx
    return top * (1.0 - fy) + bottom * fy


def render_linear_light(background, depth, gx, gy, noise_x, noise_y):
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    depth_scale = 1.0 - DEPTH_WEIGHT * (1.0 - (0.34 + 0.66 * depth))
    grad_x = gx * depth_scale
    grad_y = gy * depth_scale
    grad_len = np.hypot(grad_x, grad_y)
    grad_amp = np.clip(grad_len * 36.0, 0.0, 1.0)
    lens_x = np.divide(grad_x, grad_len, out=np.zeros_like(grad_x), where=grad_len > 1e-8) * grad_amp
    lens_y = np.divide(grad_y, grad_len, out=np.zeros_like(grad_y), where=grad_len > 1e-8) * grad_amp
    dx = STRENGTH * ((1.0 - LENS_MIX) * noise_x + LENS_MIX * lens_x)
    dy = STRENGTH * ((1.0 - LENS_MIX) * noise_y + LENS_MIX * lens_y)

    sx = np.clip(xx + dx, 0.0, WIDTH - 1.0)
    sy = np.clip(yy + dy, 0.0, HEIGHT - 1.0)
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, WIDTH - 1), np.minimum(y0 + 1, HEIGHT - 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    source = background[..., :3]
    srgb_to_linear = np.empty(256, dtype=np.float32)
    vals = np.arange(256, dtype=np.float32) / 255.0
    srgb_to_linear[:] = np.where(vals <= 0.04045, vals / 12.92, ((vals + 0.055) / 1.055) ** 2.4)
    linear_to_srgb = np.empty(4097, dtype=np.uint8)
    lut_in = np.arange(4097, dtype=np.float32) / 4096.0
    encoded = np.where(lut_in <= 0.0031308, 12.92 * lut_in,
                       1.055 * np.power(lut_in, 1.0 / 2.4) - 0.055)
    linear_to_srgb[:] = np.floor(np.clip(encoded, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    p00 = srgb_to_linear[source[y0, x0]]
    p10 = srgb_to_linear[source[y0, x1]]
    p01 = srgb_to_linear[source[y1, x0]]
    p11 = srgb_to_linear[source[y1, x1]]
    top = p00 + (p10 - p00) * fx
    bottom = p01 + (p11 - p01) * fx
    linear = top + (bottom - top) * fy
    indices = np.floor(np.clip(linear, 0.0, 1.0) * 4096.0 + 0.5).astype(np.int32)
    rendered = linear_to_srgb[indices]
    no_motion = (dx == 0.0) & (dy == 0.0)
    rendered[no_motion] = source[no_motion]
    return rendered


def main():
    heat = load_gray(ROOT / "assets/sample-road-heat-mask.png")
    depth = load_gray(ROOT / "assets/sample-road-depth.png")
    depth_scale = 1.0 - DEPTH_WEIGHT * (1.0 - (0.34 + 0.66 * depth))
    mask = heat * depth_scale

    gx = np.empty_like(heat)
    gy = np.empty_like(heat)
    gx[:, 1:-1] = (heat[:, 2:] - heat[:, :-2]) * 0.5
    gx[:, 0] = (heat[:, 1] - heat[:, 0]) * 0.5
    gx[:, -1] = (heat[:, -1] - heat[:, -2]) * 0.5
    gy[1:-1, :] = (heat[2:, :] - heat[:-2, :]) * 0.5
    gy[0, :] = (heat[1, :] - heat[0, :]) * 0.5
    gy[-1, :] = (heat[-1, :] - heat[-2, :]) * 0.5
    active_full = (heat > 0.0) | (gx != 0.0) | (gy != 0.0)
    ys, xs = np.nonzero(active_full)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    roi_x = np.arange(x_min, x_max + 1, dtype=np.float32)
    roi_y = np.arange(y_min, y_max + 1, dtype=np.float32)
    x = roi_x[None, :]
    y = roi_y[:, None]
    heat_roi = heat[y_min:y_max + 1, x_min:x_max + 1]
    mask_roi = mask[y_min:y_max + 1, x_min:x_max + 1]
    active = heat_roi > 0.0
    boundary = ((gx[y_min:y_max + 1, x_min:x_max + 1] != 0.0)
                | (gy[y_min:y_max + 1, x_min:x_max + 1] != 0.0)) & active
    core = active & ~boundary
    displacement_gain = STRENGTH * (1.0 - LENS_MIX)

    # A half-size GPU viewport places samples at base-image coordinates
    # 0.5, 2.5, ... when pixel coordinates are texel indices (UV*size - 0.5).
    # Inputs and reconstruction are bilinear at those exact texture centers.
    low_y, low_x = np.mgrid[0.5:HEIGHT:2, 0.5:WIDTH:2].astype(np.float32)
    low_heat = sample_bilinear(heat, low_x[0], low_y[:, 0])
    low_depth_scale = sample_bilinear(depth_scale, low_x[0], low_y[:, 0])
    low_mask = low_heat * low_depth_scale
    low_w, low_h = low_heat.shape[1], low_heat.shape[0]
    tx = np.clip((roi_x - 0.5) * 0.5, 0.0, low_w - 1.0)
    ty = np.clip((roi_y - 0.5) * 0.5, 0.0, low_h - 1.0)
    x0, y0 = np.floor(tx).astype(np.int32), np.floor(ty).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, low_w - 1), np.minimum(y0 + 1, low_h - 1)
    fx, fy = (tx - x0)[None, :], (ty - y0)[:, None]

    active_count = int(active_full.sum())
    heat_count = int((heat > 0.0).sum())
    roi_height, roi_width = active.shape
    needed_grid_x = int(x1.max() - x0.min() + 1)
    needed_grid_y = int(y1.max() - y0.min() + 1)
    roi_grid_samples = needed_grid_x * needed_grid_y

    all_spatial, edge_spatial, core_spatial = [], [], []
    all_temporal, edge_temporal, core_temporal = [], [], []
    frame_curve = []
    previous_error_x = previous_error_y = None
    frame_count = int(round(DURATION * FPS)) + 1
    noise_scale = max(0.45, NOISE_SCALE_PX / 28.0)

    for frame in range(frame_count):
        time = frame / FPS
        phase = time * 1.25
        flow_y = time * 34.0 * heat_roi
        nx = x / noise_scale
        ny = y - flow_y
        noise = (np.sin(nx * 0.017 + ny * 0.011 + phase)
                 + 0.55 * np.sin(nx * 0.043 - ny * 0.019 - phase * 0.72)
                 + 0.27 * np.sin(nx * 0.009 + ny * 0.038 + phase * 1.31))
        exact_x = np.clip(noise * mask_roi, -1.0, 1.0) * displacement_gain
        exact_y = np.clip(np.sin(x * 0.025 + time * 1.8) * 0.12 * mask_roi, -1.0, 1.0) * displacement_gain

        low_flow_y = time * 34.0 * low_heat
        low_nx = low_x / noise_scale
        low_ny = low_y - low_flow_y
        low_noise = (np.sin(low_nx * 0.017 + low_ny * 0.011 + phase)
                     + 0.55 * np.sin(low_nx * 0.043 - low_ny * 0.019 - phase * 0.72)
                     + 0.27 * np.sin(low_nx * 0.009 + low_ny * 0.038 + phase * 1.31))
        low_x_field = np.clip(low_noise * low_mask, -1.0, 1.0) * displacement_gain
        low_y_field = np.clip(np.sin(low_x * 0.025 + time * 1.8) * 0.12 * low_mask, -1.0, 1.0) * displacement_gain

        def bilinear(field):
            top = field[np.ix_(y0, x0)] * (1.0 - fx) + field[np.ix_(y0, x1)] * fx
            bottom = field[np.ix_(y1, x0)] * (1.0 - fx) + field[np.ix_(y1, x1)] * fx
            return top * (1.0 - fy) + bottom * fy

        # Preserve the reference's heat>0 gate in the full-resolution pass.
        # Without it, bilinear reconstruction leaks noise just outside the mask.
        approx_x = np.where(heat_roi > 0.0, bilinear(low_x_field), 0.0)
        approx_y = np.where(heat_roi > 0.0, bilinear(low_y_field), 0.0)
        error_x = approx_x - exact_x
        error_y = approx_y - exact_y
        error = np.hypot(error_x, error_y)
        all_spatial.append(error[active])
        edge_spatial.append(error[boundary])
        core_spatial.append(error[core])
        frame_curve.append({
            "timeSeconds": time,
            "heatedP95Px": float(np.percentile(error[active], 95)),
            "edgeP95Px": float(np.percentile(error[boundary], 95)),
            "activeMaxPx": float(error[active].max()),
        })
        if previous_error_x is not None:
            temporal = np.hypot(error_x - previous_error_x, error_y - previous_error_y)
            all_temporal.append(temporal[active])
            edge_temporal.append(temporal[boundary])
            core_temporal.append(temporal[core])
        previous_error_x, previous_error_y = error_x, error_y

    # Compare final sRGB images at the original fixed 1.2-second review frame.
    render_time = 1.2
    full_y, full_x = np.mgrid[0.5:HEIGHT:2, 0.5:WIDTH:2].astype(np.float32)
    phase = render_time * 1.25
    low_flow = render_time * 34.0 * low_heat
    lx = full_x / noise_scale
    ly = full_y - low_flow
    low_noise = (np.sin(lx * 0.017 + ly * 0.011 + phase)
                 + 0.55 * np.sin(lx * 0.043 - ly * 0.019 - phase * 0.72)
                 + 0.27 * np.sin(lx * 0.009 + ly * 0.038 + phase * 1.31))
    field_x = np.clip(low_noise * low_mask, -1.0, 1.0)
    field_y = np.clip(np.sin(full_x * 0.025 + render_time * 1.8) * 0.12 * low_mask, -1.0, 1.0)
    full_tx = np.clip((np.arange(WIDTH, dtype=np.float32) - 0.5) * 0.5, 0.0, low_w - 1.0)
    full_ty = np.clip((np.arange(HEIGHT, dtype=np.float32) - 0.5) * 0.5, 0.0, low_h - 1.0)
    full_x0, full_y0 = np.floor(full_tx).astype(np.int32), np.floor(full_ty).astype(np.int32)
    full_x1, full_y1 = np.minimum(full_x0 + 1, low_w - 1), np.minimum(full_y0 + 1, low_h - 1)
    full_fx, full_fy = (full_tx - full_x0)[None, :], (full_ty - full_y0)[:, None]

    def upsample(field):
        top = field[np.ix_(full_y0, full_x0)] * (1.0 - full_fx) + field[np.ix_(full_y0, full_x1)] * full_fx
        bottom = field[np.ix_(full_y1, full_x0)] * (1.0 - full_fx) + field[np.ix_(full_y1, full_x1)] * full_fx
        return top * (1.0 - full_fy) + bottom * full_fy

    approx_full_x = np.where(heat > 0.0, upsample(field_x), 0.0)
    approx_full_y = np.where(heat > 0.0, upsample(field_y), 0.0)
    full_x = np.arange(WIDTH, dtype=np.float32)[None, :]
    full_y = np.arange(HEIGHT, dtype=np.float32)[:, None]
    flow = render_time * 34.0 * heat
    sx = full_x / noise_scale
    sy = full_y - flow
    exact_noise = (np.sin(sx * 0.017 + sy * 0.011 + phase)
                   + 0.55 * np.sin(sx * 0.043 - sy * 0.019 - phase * 0.72)
                   + 0.27 * np.sin(sx * 0.009 + sy * 0.038 + phase * 1.31))
    exact_full_x = np.where(heat > 0.0, np.clip(exact_noise * mask, -1.0, 1.0), 0.0)
    exact_full_y = np.where(heat > 0.0, np.clip(np.sin(full_x * 0.025 + render_time * 1.8) * 0.12 * mask, -1.0, 1.0), 0.0)
    background = np.asarray(Image.open(ROOT / "assets/sample-road-background.png").convert("RGBA"), dtype=np.uint8)
    exact_render = render_linear_light(background, depth, gx, gy, exact_full_x, exact_full_y)
    approx_render = render_linear_light(background, depth, gx, gy, approx_full_x, approx_full_y)
    rgb_diff = np.abs(exact_render.astype(np.int16) - approx_render.astype(np.int16))
    changed = np.any(rgb_diff != 0, axis=2)
    browser_frame = np.asarray(Image.open(ROOT / "assets/heat-haze-fixed-frame.png").convert("RGB"), dtype=np.uint8)
    browser_diff = np.abs(exact_render.astype(np.int16) - browser_frame.astype(np.int16))
    browser_changed = np.any(browser_diff != 0, axis=2)
    image_comparison = {
        "fixedTimeSeconds": render_time,
        "changedRgbPixels": int(changed.sum()),
        "changedRgbPixelPercent": float(changed.mean() * 100.0),
        "maeRgb": float(rgb_diff.mean()),
        "rmseRgb": float(np.sqrt(np.mean(rgb_diff.astype(np.float64) ** 2))),
        "maxAbsDiff": int(rgb_diff.max()),
    }
    browser_reference_check = {
        "source": "assets/heat-haze-fixed-frame.png (Chromium fixed RAF time 1.2s)",
        "changedRgbPixels": int(browser_changed.sum()),
        "maeRgb": float(browser_diff.mean()),
        "maxAbsDiff": int(browser_diff.max()),
    }

    flatten = lambda rows: np.concatenate(rows) if rows else np.zeros(1, dtype=np.float64)
    report = {
        "study": "analytic-vs-bilinear-half-resolution-noise-field",
        "resolution": {"width": WIDTH, "height": HEIGHT},
        "sequence": {"fps": FPS, "durationSeconds": DURATION, "frames": frame_count,
                     "effectTimeStepSeconds": 1.0 / FPS},
        "settings": {"strengthPx": STRENGTH, "noiseScalePx": NOISE_SCALE_PX,
                     "speedSlider": 42,
                     "depthWeightPercent": 65, "lensMixPercent": LENS_MIX * 100.0,
                     "heatWidthSlider": "not applicable; heat mask is an image",
                     "sampling": "2x field centers at base-image coordinates 0.5, 2.5, ...; bilinear input and upsample"},
        "source": {"background": "assets/sample-road-background.png (procedural Canvas source)",
                   "heatMask": "assets/sample-road-heat-mask.png",
                   "depthMap": "assets/sample-road-depth.png"},
        "support": {"nonzeroHeatPixels": heat_count, "activeUnionPixels": active_count,
                    "activeBounds": {"x": x_min, "y": y_min, "width": roi_width, "height": roi_height},
                    "heatedBoundaryPixels": int(boundary.sum()), "heatedInteriorPixels": int(core.sum()),
                    "halfResFullFrameEvaluationsPerFrame": int(low_h * low_w),
                    "halfResMinimumLatticeSamplesForActiveBounds": roi_grid_samples,
                    "fullResolutionNoiseEvaluationsPerFrame": heat_count},
        "spatialDisplacementError": {"heatedMask": metrics(flatten(all_spatial)),
                                     "maskBoundary": metrics(flatten(edge_spatial)),
                                     "maskInterior": metrics(flatten(core_spatial))},
        "temporalIncrementErrorAtFps": {"heatedMask": metrics(flatten(all_temporal)),
                                        "maskBoundary": metrics(flatten(edge_temporal)),
                                        "maskInterior": metrics(flatten(core_temporal))},
        "finalImageDifferenceAt1_2s": image_comparison,
        "pythonReferenceVsBrowserRender": browser_reference_check,
        "perFrame": frame_curve,
        "limits": ["Float32 displacement-field comparison only; no final image MAE/RMSE.",
                   "No GPU timing; this does not include an extra render pass or texture bandwidth.",
                   "Single road mask and depth map; other effects and source imagery need evaluation."],
    }
    output_json = ROOT / "assets/half-res-noise-temporal-study.json"
    output_png = ROOT / "assets/half-res-noise-temporal-study.png"
    comparison_png = ROOT / "assets/half-res-noise-render-comparison.png"
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    times = [f["timeSeconds"] for f in frame_curve]
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.plot(times, [f["heatedP95Px"] for f in frame_curve], label="heated mask p95")
    ax.plot(times, [f["edgeP95Px"] for f in frame_curve], label="mask boundary p95")
    ax.plot(times, [f["activeMaxPx"] for f in frame_curve], label="active support max", alpha=0.72)
    ax.set_title("Half-resolution heat-noise field: displacement error over time")
    ax.set_xlabel("Effect time (s), 60 fps")
    ax.set_ylabel("Absolute displacement error (px)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output_png, dpi=160)
    fig2, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    axes[0, 0].imshow(background[..., :3])
    axes[0, 0].set_title("Background")
    axes[0, 1].imshow(exact_render)
    axes[0, 1].set_title("Full-resolution analytic noise")
    axes[1, 0].imshow(approx_render)
    axes[1, 0].set_title("2x noise field")
    axes[1, 1].imshow(np.clip(rgb_diff[y_min:y_max + 1, x_min:x_max + 1].astype(np.float32) * 80.0, 0.0, 255.0).astype(np.uint8), aspect="auto")
    axes[1, 1].set_title("80x RGB difference, heat ROI")
    for axis in axes.flat:
        axis.axis("off")
    fig2.savefig(comparison_png, dpi=160)
    print(json.dumps({
        "json": str(output_json), "plot": str(output_png),
        "support": report["support"],
        "spatial": report["spatialDisplacementError"],
        "temporal": report["temporalIncrementErrorAtFps"],
        "finalImageDifferenceAt1_2s": image_comparison,
        "pythonReferenceVsBrowserRender": browser_reference_check,
    }, indent=2))


if __name__ == "__main__":
    main()
