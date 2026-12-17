#!/usr/bin/env python3
"""Compare tile culling efficiency across heat-mask morphologies."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 960, 540
TILE_SIZES = (4, 8, 16, 32, 64)


def gradient_support(mask):
    field = mask.astype(np.float32) / 255.0
    gx, gy = np.zeros_like(field), np.zeros_like(field)
    gx[:, 1:-1] = (field[:, 2:] - field[:, :-2]) * 0.5
    gx[:, 0], gx[:, -1] = (field[:, 1] - field[:, 0]) * 0.5, (field[:, -1] - field[:, -2]) * 0.5
    gy[1:-1] = (field[2:] - field[:-2]) * 0.5
    gy[0], gy[-1] = (field[1] - field[0]) * 0.5, (field[-1] - field[-2]) * 0.5
    return (mask > 0) | (gx != 0.0) | (gy != 0.0)


def circle_mask(centers, radius):
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    for cx, cy in centers:
        mask[((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2] = 255
    return mask


def morphology_masks():
    road = np.asarray(Image.open(ROOT / "assets/sample-road-heat-mask.png").convert("L"), dtype=np.uint8)
    masks = {"road": road}
    masks["single_disk"] = circle_mask([(480, 335)], 101)
    masks["four_islands"] = circle_mask([(260, 165), (700, 165), (260, 375), (700, 375)], 50)
    masks["clustered_islands"] = circle_mask(
        [(x, y) for y in (240, 300, 360, 420) for x in (410, 470, 530, 590)], 25)
    line_image = Image.new("L", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(line_image)
    xs = np.linspace(0, WIDTH - 1, WIDTH)
    for phase in (0.0, 1.1, 2.2, 3.3):
        cy = 75 + phase * 105
        points = [(int(x), int(cy + 26 * np.sin(x * 0.012 + phase))) for x in xs]
        draw.line(points, fill=255, width=7)
    masks["thin_waves"] = np.asarray(line_image, dtype=np.uint8)
    dots = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    for cy in np.linspace(15, HEIGHT - 15, 20):
        for cx in np.linspace(15, WIDTH - 15, 20):
            dots[(xx - cx) ** 2 + (yy - cy) ** 2 <= 5 ** 2] = 255
    masks["dispersed_dots"] = dots
    return masks


def tile_cover(support, tile_size):
    h, w = support.shape
    rows, cols = (h + tile_size - 1) // tile_size, (w + tile_size - 1) // tile_size
    padded = np.zeros((rows * tile_size, cols * tile_size), dtype=bool)
    padded[:h, :w] = support
    tile_map = padded.reshape(rows, tile_size, cols, tile_size).transpose(0, 2, 1, 3).any(axis=(2, 3))
    coverage = np.repeat(np.repeat(tile_map, tile_size, axis=0), tile_size, axis=1)[:h, :w]
    assert np.all(coverage | ~support)
    return coverage, tile_map


def rect_bounds(binary):
    y, x = np.nonzero(binary)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def analyze(name, mask):
    support = gradient_support(mask)
    count = int(support.sum())
    all_rows = []
    tile_maps = {}
    for size in TILE_SIZES:
        coverage, tile_map = tile_cover(support, size)
        tile_maps[size] = tile_map
        bx0, by0, bx1, by1 = rect_bounds(coverage)
        count_coverage = int(coverage.sum())
        rect_count = (bx1 - bx0) * (by1 - by0)
        all_rows.append({
            "maskName": name,
            "tileSize": size,
            "heatPixels": int((mask > 0).sum()),
            "effectSupportPixels": count,
            "effectSupportPercent": count / (WIDTH * HEIGHT) * 100.0,
            "activeTiles": int(tile_map.sum()),
            "totalTiles": int(tile_map.size),
            "tileCoveragePixels": count_coverage,
            "tileCoveragePercent": count_coverage / (WIDTH * HEIGHT) * 100.0,
            "tileOverdrawVsSupport": count_coverage / count,
            "outputBoundsXYXY": [bx0, by0, bx1, by1],
            "outputBoundsPercent": rect_count / (WIDTH * HEIGHT) * 100.0,
            "coverageContainsFullSupport": bool(np.all(coverage | ~support)),
        })
    return all_rows, support, tile_maps


def main():
    masks = morphology_masks()
    results, by_mask = [], {}
    for name, mask in masks.items():
        rows, support, tile_maps = analyze(name, mask)
        results.extend(rows)
        by_mask[name] = (mask, support, tile_maps)

    report = {
        "study": "heat-mask-morphology-active-tile-sweep",
        "resolution": {"width": WIDTH, "height": HEIGHT},
        "tileSizesPixels": list(TILE_SIZES),
        "maskCases": [
            {"name": "road", "source": "assets/sample-road-heat-mask.png"},
            {"name": "single_disk", "source": "synthetic centered disk, radius 101px"},
            {"name": "four_islands", "source": "synthetic four disks, radius 50px"},
            {"name": "clustered_islands", "source": "synthetic 4x4 disks, radius 25px"},
            {"name": "thin_waves", "source": "synthetic four thin sinusoidal curves, width 7px"},
            {"name": "dispersed_dots", "source": "synthetic 20x20 grid of disks, radius 5px"},
        ],
        "activeRule": "A tile is active if any pixel has nonzero heat or nonzero central-difference mask gradient.",
        "results": results,
        "limits": ["Static CPU mask coverage; not GPU time or wavefront divergence.",
                   "Synthetic morphologies are diagnostic cases, not a sample of all production masks.",
                   "Every reported active-tile coverage is a conservative superset of heat/gradient support."],
    }
    (ROOT / "assets/mask-morphology-tile-study.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(len(masks), 2, figsize=(8, 2.1 * len(masks)), constrained_layout=True)
    for row, (name, (mask, support, tile_maps)) in enumerate(by_mask.items()):
        size = 16
        tile_mask = np.repeat(np.repeat(tile_maps[size], size, axis=0), size, axis=1)[:HEIGHT, :WIDTH]
        overlay = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        overlay[..., 0] = np.where(tile_mask, 255, 18)
        overlay[..., 1] = np.where(support, 255, 18)
        overlay[..., 2] = 20
        axes[row, 0].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"{name}: heat mask")
        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title("16px active tiles (red), support (green)")
        for ax in axes[row]:
            ax.axis("off")
    fig.savefig(ROOT / "assets/mask-morphology-tile-coverage.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for name in masks:
        selected = [r for r in results if r["maskName"] == name]
        sizes = [r["tileSize"] for r in selected]
        axes[0].plot(sizes, [r["tileCoveragePercent"] for r in selected], marker="o", label=name)
        axes[1].plot(sizes, [r["outputBoundsPercent"] for r in selected], marker="o", label=name)
    axes[0].set_title("Active tile coverage")
    axes[1].set_title("Single bounding-rectangle ROI")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(TILE_SIZES, labels=[str(v) for v in TILE_SIZES])
        ax.set_xlabel("Tile edge (px)")
        ax.set_ylabel("Screen area (%)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(ROOT / "assets/mask-morphology-tile-cost.png", dpi=160)
    print(json.dumps({
        name: [{"tile": r["tileSize"], "supportPercent": round(r["effectSupportPercent"], 2),
                "tileCoveragePercent": round(r["tileCoveragePercent"], 2),
                "bboxPercent": round(r["outputBoundsPercent"], 2),
                "overdraw": round(r["tileOverdrawVsSupport"], 2)}
               for r in results if r["maskName"] == name]
        for name in masks
    }, indent=2))


if __name__ == "__main__":
    main()
