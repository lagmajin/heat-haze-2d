#!/usr/bin/env python3
"""Measure conservative active-tile bounds for the heat mask."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MASK_PATH = ROOT / "assets/sample-road-heat-mask.png"
TILE_SIZES = (4, 8, 16, 32, 64)


def analyze(mask, tile_size):
    height, width = mask.shape
    rows = (height + tile_size - 1) // tile_size
    cols = (width + tile_size - 1) // tile_size
    padded = np.zeros((rows * tile_size, cols * tile_size), dtype=bool)
    padded[:height, :width] = mask > 0
    tiles = padded.reshape(rows, tile_size, cols, tile_size).transpose(0, 2, 1, 3)
    active_tiles = np.any(tiles, axis=(2, 3))
    active_pixels = int((mask > 0).sum())
    evaluated_pixels = int(active_tiles.sum() * tile_size * tile_size)
    active_y, active_x = np.nonzero(active_tiles)
    actual_pixels = int(sum(min(tile_size, width - int(x) * tile_size) *
                            min(tile_size, height - int(y) * tile_size)
                            for y, x in zip(active_y, active_x)))
    # Bounding rectangle of active tiles approximates one dispatch/scissor ROI.
    yy, xx = np.nonzero(active_tiles)
    roi_cols = int(xx.max() - xx.min() + 1)
    roi_rows = int(yy.max() - yy.min() + 1)
    roi_tile_count = roi_cols * roi_rows
    roi_pixels = min(width, roi_cols * tile_size) * min(height, roi_rows * tile_size)
    return {
        "tileSize": tile_size,
        "activeTiles": int(active_tiles.sum()),
        "totalTiles": rows * cols,
        "activeTilePercent": float(active_tiles.mean() * 100.0),
        "activeTileCoveragePixelsClipped": actual_pixels,
        "activeTileCoveragePercentOfImage": float(actual_pixels / (height * width) * 100.0),
        "activeTileOverdrawVsHeatPixels": float(actual_pixels / active_pixels),
        "evaluationsVsFullScreen": float(actual_pixels / (height * width)),
        "boundingRectTileCount": roi_tile_count,
        "boundingRectPixels": roi_pixels,
        "boundingRectPercentOfImage": float(roi_pixels / (height * width) * 100.0),
        "heatNonzeroPixels": active_pixels,
        "imagePixels": height * width,
    }, active_tiles


def main():
    mask = np.asarray(Image.open(MASK_PATH).convert("L"), dtype=np.uint8)
    results, tile_maps = [], {}
    for size in TILE_SIZES:
        row, tile_map = analyze(mask, size)
        results.append(row)
        tile_maps[size] = tile_map

    report = {
        "study": "heat-mask-active-tile-coverage",
        "source": "assets/sample-road-heat-mask.png",
        "resolution": {"width": int(mask.shape[1]), "height": int(mask.shape[0])},
        "activeRule": "A tile is active if any 8-bit heat-mask pixel is non-zero.",
        "tileSizes": list(TILE_SIZES),
        "results": results,
        "limits": [
            "Static CPU mask coverage only; no GPU runtime or wavefront divergence measured.",
            "No displacement is computed outside the active heat support, so expansion for displaced output sampling is not included.",
            "The tile count is conservative and may over-process many pixels for sparse or thin masks.",
        ],
    }
    (ROOT / "assets/mask-tile-study.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    sizes = [r["tileSize"] for r in results]
    axes[0].plot(sizes, [r["activeTileCoveragePercentOfImage"] for r in results], marker="o", label="Active tile area")
    axes[0].plot(sizes, [r["boundingRectPercentOfImage"] for r in results], marker="s", label="Bounding tile ROI")
    axes[0].axhline(float((mask > 0).mean() * 100), linestyle="--", color="black", label="Nonzero mask pixels")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("Tile edge (pixels)")
    axes[0].set_ylabel("Screen area processed (%)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=False)
    axes[1].plot(sizes, [r["activeTileOverdrawVsHeatPixels"] for r in results], marker="o")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("Tile edge (pixels)")
    axes[1].set_ylabel("Tile-covered pixels / heat pixels")
    axes[1].grid(True, alpha=0.25)
    fig.savefig(ROOT / "assets/mask-tile-study.png", dpi=160)

    # Visualize 16-pixel active tile coverage against the source mask.
    size = 16
    tile_mask = np.repeat(np.repeat(tile_maps[size], size, axis=0), size, axis=1)[:mask.shape[0], :mask.shape[1]]
    overlay = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    overlay[..., 0] = np.where(tile_mask, 255, 24)
    overlay[..., 1] = np.where(mask > 0, 255, 24)
    overlay[..., 2] = 24
    Image.fromarray(overlay, "RGB").save(ROOT / "assets/mask-tile-coverage.png")
    print(json.dumps({"results": results, "assets": ["assets/mask-tile-study.png", "assets/mask-tile-coverage.png"]}, indent=2))


if __name__ == "__main__":
    main()
