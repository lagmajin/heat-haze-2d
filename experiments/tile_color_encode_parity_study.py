#!/usr/bin/env python3
"""Compare browser LUT encoding with the tiled HLSL SRGB-SRV/encode path model."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mask_morphology_tile_study as morph
import output_roi_safety_study as roi
import noise_resolution_quality_sweep as study

ROOT = Path(__file__).resolve().parents[1]
STRENGTHS = (8.0, 18.0)
SCALE, TIME = 28.0, 1.2


def srgbsrv_sample_encode(background, dx, dy):
    height, width = background.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    sx, sy = np.clip(xx + dx, 0, width - 1), np.clip(yy + dy, 0, height - 1)
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]

    encoded8 = np.arange(256, dtype=np.float32) / np.float32(255.0)
    source_to_linear = np.where(
        encoded8 <= np.float32(0.04045), encoded8 / np.float32(12.92),
        np.power((encoded8 + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)))
    source = background[..., :3]
    p00, p10 = source_to_linear[source[y0, x0]], source_to_linear[source[y0, x1]]
    p01, p11 = source_to_linear[source[y1, x0]], source_to_linear[source[y1, x1]]
    top = p00 + (p10 - p00) * fx
    bottom = p01 + (p11 - p01) * fx
    linear_rgb = top + (bottom - top) * fy
    low = linear_rgb * np.float32(12.92)
    high = np.float32(1.055) * np.power(np.maximum(linear_rgb, 0), np.float32(1.0 / 2.4)) - np.float32(0.055)
    encoded = np.where(linear_rgb <= np.float32(0.0031308), low, high)
    output = np.floor(np.clip(encoded, 0, 1) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
    no_motion = (dx == 0.0) & (dy == 0.0)
    output[no_motion] = source[no_motion]
    return output


def gradients(mask8):
    mask = mask8.astype(np.float32) / 255.0
    gx, gy = np.zeros_like(mask), np.zeros_like(mask)
    gx[:, 1:-1] = (mask[:, 2:] - mask[:, :-2]) * 0.5
    gx[:, 0], gx[:, -1] = (mask[:, 1] - mask[:, 0]) * 0.5, (mask[:, -1] - mask[:, -2]) * 0.5
    gy[1:-1] = (mask[2:] - mask[:-2]) * 0.5
    gy[0], gy[-1] = mask[1] - mask[0], mask[-1] - mask[-2]
    return mask, gx, gy


def main():
    background = np.asarray(Image.open(ROOT / "assets/sample-road-background.png").convert("RGBA"), dtype=np.uint8)
    depth = np.asarray(Image.open(ROOT / "assets/sample-road-depth.png").convert("L"), dtype=np.float32) / 255.0
    depth_scale = 1.0 - 0.65 * (1.0 - (0.34 + 0.66 * depth))
    width, height = background.shape[1], background.shape[0]
    morph.WIDTH, morph.HEIGHT = width, height
    rows, visual = [], None
    copy_values = np.arange(256, dtype=np.float32) / np.float32(255.0)
    copied = np.floor(copy_values * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
    copy_check = {"inputValues": 256, "changedValues": int(np.count_nonzero(copied != np.arange(256, dtype=np.uint8)))}

    for name, mask8 in morph.morphology_masks().items():
        mask, gx, gy = gradients(mask8)
        for strength in STRENGTHS:
            dx, dy = roi.displacements(mask, depth_scale, gx, gy, strength, SCALE, TIME)
            reference = study.image_sample_linear(background, dx, dy)
            candidate = srgbsrv_sample_encode(background, dx, dy)
            delta = np.abs(reference.astype(np.int16) - candidate.astype(np.int16))
            changed = np.any(delta != 0, axis=2)
            rows.append({
                "maskName": name,
                "strengthPixels": strength,
                "noiseScalePixels": SCALE,
                "fixedTimeSeconds": TIME,
                "changedPixels": int(changed.sum()),
                "changedPixelPercent": float(changed.mean() * 100.0),
                "maeRgb": float(delta.mean()),
                "rmseRgb": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
                "maxRgbDifference": int(delta.max()),
            })
            if name == "road" and strength == 18.0:
                visual = (reference, candidate, delta)

    report = {
        "study": "lut-vs-srgb-srv-manual-encode-color-parity",
        "resolution": {"width": width, "height": height},
        "masks": list(morph.morphology_masks().keys()),
        "strengthsPixels": list(STRENGTHS),
        "noiseScalePixels": SCALE,
        "fixedTimeSeconds": TIME,
        "depthWeight": 0.65,
        "lensMix": 0.5,
        "reference": "CPU linear-light resampling with a 4097-sample linear-to-sRGB encode table",
        "candidate": "sRGB SRV hardware-linear sampling modeled in float32, shader-style analytic sRGB encode, UNORM round-to-nearest",
        "copyPassByteRoundtrip": copy_check,
        "variants": rows,
        "limits": ["Numerical CPU model, not actual GPU sampler/UNORM conversion behavior.",
                   "No DXIL/SPIR-V runtime or device color-format test available.",
                   "Hardware filter precision and shader pow implementation can introduce additional differences."],
    }
    (ROOT / "assets/tile-color-encode-parity-study.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for strength in STRENGTHS:
        selected = [r for r in rows if r["strengthPixels"] == strength]
        axes[0].plot([r["maskName"] for r in selected], [r["changedPixelPercent"] for r in selected],
                     marker="o", label=f"strength {strength:g}px")
        axes[1].plot([r["maskName"] for r in selected], [r["maeRgb"] for r in selected],
                     marker="o", label=f"strength {strength:g}px")
    axes[0].set_title("Pixels changed by encode path")
    axes[0].set_ylabel("Changed pixels (%)")
    axes[1].set_title("RGB MAE vs LUT reference")
    axes[1].set_ylabel("MAE (0–255 RGB)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    fig.savefig(ROOT / "assets/tile-color-encode-parity-study.png", dpi=160)

    reference, candidate, delta = visual
    diff = np.max(delta, axis=2)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    axes[0].imshow(reference); axes[0].set_title("LUT reference · strength 18px")
    axes[1].imshow(candidate); axes[1].set_title("sRGB SRV + analytic encode")
    axes[2].imshow(diff, cmap="magma", vmin=0, vmax=max(1, int(diff.max())))
    axes[2].set_title(f"Absolute difference · max={diff.max()}")
    for ax in axes: ax.axis("off")
    fig.savefig(ROOT / "assets/tile-color-encode-image-comparison.png", dpi=150)
    print(json.dumps({"copyRoundtrip": copy_check, "variants": rows}, indent=2))


if __name__ == "__main__":
    main()
