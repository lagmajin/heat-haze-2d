#!/usr/bin/env python3
"""Nominal resource-payload model for fullscreen early-out vs copy+active tiles."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
N_REUSES = (1, 2, 4, 8, 16, 60)
TILE_SIZES = (8, 16, 32, 64)


def main():
    source = json.loads((ROOT / "assets/mask-morphology-tile-study.json").read_text())
    variants = []
    for row in source["results"]:
        if row["tileSize"] not in TILE_SIZES:
            continue
        pixels = row["imagePixels"] if "imagePixels" in row else 960 * 540
        support = row["effectSupportPixels"]
        coverage = row["tileCoveragePixels"]
        active_tiles = row["activeTiles"]
        baseline = pixels * (1 + 8 + 4 + 4) + support * 1
        # One cull build per mask update: R8 heat + RG32F gradient reads,
        # uint2 tile list append plus 32-bit counter atomic per active tile.
        cull_build = pixels * (1 + 8) + active_tiles * (8 + 4)
        # Every frame: source-to-output copy (4B read + 4B write), active-tile
        # mask/gradient checks, then depth/source sample/output store for support.
        copy_and_tile = pixels * (4 + 4) + coverage * (1 + 8) + support * (1 + 4 + 4)
        for reuses in N_REUSES:
            average_tiled = cull_build / reuses + copy_and_tile
            variants.append({
                "maskName": row["maskName"],
                "tileSizePixels": row["tileSize"],
                "maskReusesPerBuild": reuses,
                "screenPixels": pixels,
                "supportPixels": support,
                "activeTiles": active_tiles,
                "tileCoveragePixels": coverage,
                "baselineNominalBytesPerFrame": baseline,
                "cullBuildNominalBytesPerMaskUpdate": cull_build,
                "copyPlusTileNominalBytesPerFrame": copy_and_tile,
                "amortizedTiledNominalBytesPerFrame": average_tiled,
                "amortizedTiledOverBaseline": average_tiled / baseline,
                "percentNominalPayloadChange": (average_tiled / baseline - 1.0) * 100.0,
            })

    report = {
        "study": "tiled-composite-nominal-resource-payload-model",
        "resolution": {"width": 960, "height": 540},
        "maskReuseCounts": list(N_REUSES),
        "tileSizesPixels": list(TILE_SIZES),
        "formatAssumptionsBytes": {"heatMaskR8": 1, "heatGradientRG32F": 8,
                                   "depthR8": 1, "sourceColorRGBA8": 4, "outputRGBA8": 4,
                                   "activeTileCoordUint2": 8, "counterAtomicUint": 4},
        "baselineModel": "per output pixel: heat+gradient+source sample+render-target write; plus depth sample on support pixels",
        "tiledModel": "one cull scan per mask update; per frame copy source to output, inspect heat+gradient on covered tile pixels, and sample depth/source plus store on support pixels",
        "interpretation": "nominal texture/resource payload bytes with one 4B source sample result; not DRAM traffic, bandwidth measurement, instruction cost, or GPU time",
        "variants": variants,
        "limits": [
            "Source sample/filter cache reuse is not modeled; actual bilinear taps may generate more requests but can be cache-resident.",
            "Does not count dispatch, barriers, shader instruction issue, occupancy, compression, or copy-engine overlap.",
            "Assumes one copy every frame and one active-list rebuild per mask update.",
            "Inputs are the six static masks and measured support/coverage counts from the mask morphology study.",
        ],
    }
    (ROOT / "assets/tiled-gpu-access-model.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for name in ("road", "four_islands", "thin_waves", "dispersed_dots"):
        selected = [v for v in variants if v["maskName"] == name and v["tileSizePixels"] == 16]
        ax.plot([v["maskReusesPerBuild"] for v in selected],
                [v["amortizedTiledOverBaseline"] for v in selected], marker="o", label=name)
    ax.axhline(1.0, color="black", linestyle="--", label="Equal nominal payload")
    ax.set_xscale("log", base=2)
    ax.set_xticks(N_REUSES, labels=[str(v) for v in N_REUSES])
    ax.set_xlabel("Frames reused per mask build")
    ax.set_ylabel("Tiled model / full-screen model")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(ROOT / "assets/tiled-gpu-access-model.png", dpi=160)
    print(json.dumps({name: [round(v["amortizedTiledOverBaseline"], 3) for v in variants
                             if v["maskName"] == name and v["tileSizePixels"] == 16]
                      for name in ("road", "four_islands", "thin_waves", "dispersed_dots")}, indent=2))


if __name__ == "__main__":
    main()
