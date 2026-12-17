#!/usr/bin/env python3
"""Compare heat-haze at multiple final frame sizes (NumPy/Pillow/Matplotlib)."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as fieldstudy

ROOT = Path(__file__).resolve().parents[1]
RESOLUTIONS = ((960, 540), (1280, 720), (1920, 1080))
FIELD_FACTORS = (1, 2, 4)
TIME = 1.2
BASE_STRENGTH = 8.0
BASE_NOISE_SCALE = 28.0


def resize_image(path, size, mode):
    image = Image.open(ROOT / path).convert(mode)
    resampling = Image.Resampling.BILINEAR
    return np.asarray(image.resize(size, resampling))


def prepare_inputs(width, height):
    size = (width, height)
    background = resize_image("assets/sample-road-background.png", size, "RGBA").astype(np.uint8)
    heat = resize_image("assets/sample-road-heat-mask.png", size, "L").astype(np.float32) / 255.0
    depth = resize_image("assets/sample-road-depth.png", size, "L").astype(np.float32) / 255.0
    depth_scale = 1.0 - 0.65 * (1.0 - (0.34 + 0.66 * depth))
    gx = np.empty_like(heat)
    gy = np.empty_like(heat)
    gx[:, 1:-1] = (heat[:, 2:] - heat[:, :-2]) * 0.5
    gx[:, 0] = (heat[:, 1] - heat[:, 0]) * 0.5
    gx[:, -1] = (heat[:, -1] - heat[:, -2]) * 0.5
    gy[1:-1, :] = (heat[2:, :] - heat[:-2, :]) * 0.5
    gy[0, :] = (heat[1, :] - heat[0, :]) * 0.5
    gy[-1, :] = (heat[-1, :] - heat[-2, :]) * 0.5
    return background, heat, depth_scale, gx, gy


def metrics_row(width, height, pixel_policy, pixel_scale, factor, strength, scale, inputs):
    fieldstudy.W, fieldstudy.H = width, height
    background, heat, depth_scale, gx, gy = inputs
    result, reference, candidate = fieldstudy.build_displacement(
        heat, depth_scale, gx, gy, background, scale, strength, factor,
        time=TIME, pixel_scale=pixel_scale)
    row = {
        "outputWidth": width,
        "outputHeight": height,
        "outputScaleVs960": height / 540.0,
        "pixelPolicy": pixel_policy,
        "pixelScale": pixel_scale,
        "fieldFactor": factor,
        "strengthPx": strength,
        "noiseScalePx": scale,
        "fixedTimeSeconds": TIME,
        "heatActivePixels": int((heat > 0.0).sum()),
        "fieldEvaluationsPerFrame": result["fieldEvaluationsPerFrame"],
        "minRoiFieldTexelsForActiveHeatBounds": result["minRoiFieldTexelsForActiveHeatBounds"],
        "displacementErrorPx": result["displacementErrorPx"],
        "imageDifference": result["imageDifference"],
    }
    return row, reference, candidate


def main():
    variants = []
    browser_parity = None
    images_for_figure = {}
    for width, height in RESOLUTIONS:
        inputs = prepare_inputs(width, height)
        scale_factor = height / 540.0
        for policy, pixel_scale in (("fixed-pixel", 1.0), ("scale-with-frame", scale_factor)):
            strength = BASE_STRENGTH * pixel_scale
            noise_scale = BASE_NOISE_SCALE * pixel_scale
            for factor in FIELD_FACTORS:
                row, reference, candidate = metrics_row(
                    width, height, policy, pixel_scale, factor, strength, noise_scale, inputs)
                variants.append(row)
                if width == 960 and policy == "fixed-pixel" and factor == 1:
                    browser = np.asarray(Image.open(ROOT / "assets/heat-haze-fixed-frame.png").convert("RGB"), dtype=np.uint8)
                    diff = np.abs(reference.astype(np.int16) - browser.astype(np.int16))
                    browser_parity = {
                        "changedPixels": int(np.any(diff != 0, axis=2).sum()),
                        "maeRgb": float(diff.mean()),
                        "maxAbsDiff": int(diff.max()),
                    }
                if policy == "scale-with-frame" and factor in (1, 2, 4):
                    images_for_figure[(height, factor)] = candidate

    report = {
        "study": "final-output-resolution-sweep",
        "resolutions": [{"width": w, "height": h} for w, h in RESOLUTIONS],
        "resolutionModes": {
            "fixed-pixel": "strength=8px, noiseScale=28px, analytic coordinates retain output pixels",
            "scale-with-frame": "strength/noiseScale/flow/lens gain scale by output height relative to 540px",
        },
        "fieldFactors": list(FIELD_FACTORS),
        "fixedTimeSeconds": TIME,
        "depthWeightPercent": 65,
        "lensMixPercent": 50,
        "inputResampling": "Pillow bilinear; grayscale heat/depth resampled as 8-bit values; background resampled in sRGB",
        "sourceImages": {"background": "assets/sample-road-background.png",
                         "heatMask": "assets/sample-road-heat-mask.png",
                         "depthMap": "assets/sample-road-depth.png"},
        "browserParityAtNativeSize": browser_parity,
        "variants": variants,
        "limits": ["CPU image model only; field counts omit bandwidth, dispatch and GPU timing.",
                   "Resampled inputs approximate a higher-resolution render; no native 1080p source capture.",
                   "One scene, one fixed time; temporal stability is evaluated separately."],
    }
    output_json = ROOT / "assets/output-resolution-study.json"
    output_plot = ROOT / "assets/output-resolution-study.png"
    output_montage = ROOT / "assets/output-resolution-render-comparison.png"
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    heights = [h for _, h in RESOLUTIONS]
    for row_idx, policy in enumerate(("fixed-pixel", "scale-with-frame")):
        for col_idx, (metric, title) in enumerate((("maeRgb", "Final image MAE (0–255 RGB)"),
                                                    ("p95", "Displacement error p95 (px)"))):
            ax = axes[row_idx, col_idx]
            for factor in FIELD_FACTORS:
                values = []
                for h in heights:
                    variant = next(v for v in variants if v["outputHeight"] == h and v["pixelPolicy"] == policy and v["fieldFactor"] == factor)
                    values.append(variant["imageDifference"][metric] if metric == "maeRgb" else variant["displacementErrorPx"][metric])
                ax.plot(heights, values, marker="o", label=f"field 1/{factor}")
            ax.set_title(f"{title} · {policy}")
            ax.set_xlabel("Output height (px)")
            ax.grid(True, alpha=0.25)
            ax.legend(frameon=False)
    axes[0, 0].set_ylabel("MAE (0–255 RGB)")
    axes[1, 0].set_ylabel("p95 error (px)")
    fig.savefig(output_plot, dpi=160)

    fig2, axes2 = plt.subplots(3, 3, figsize=(9, 8), constrained_layout=True)
    for row_idx, height in enumerate(heights):
        for col_idx, factor in enumerate(FIELD_FACTORS):
            image = images_for_figure[(height, factor)]
            axes2[row_idx, col_idx].imshow(image)
            axes2[row_idx, col_idx].set_title(f"{height}p · field 1/{factor}")
            axes2[row_idx, col_idx].axis("off")
    fig2.savefig(output_montage, dpi=150)
    print(json.dumps({"json": str(output_json), "plot": str(output_plot),
                      "montage": str(output_montage), "variants": len(variants),
                      "browserParity": browser_parity}, indent=2))


if __name__ == "__main__":
    main()
