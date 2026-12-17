#!/usr/bin/env python3
"""Lower-bound screen-pixel visit model for active-tile list reuse."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 960, 540
FRAME_COUNTS = (1, 2, 4, 8, 16, 32, 60, 120)
SELECTED_TILES = (8, 16, 32, 64)


def main():
    tile_data = json.loads((ROOT / "assets/mask-tile-study.json").read_text())
    by_size = {row["tileSize"]: row for row in tile_data["results"]}
    active_heat_pixels = tile_data["results"][0]["heatNonzeroPixels"]
    variants = []
    for size in SELECTED_TILES:
        row = by_size[size]
        fraction = row["activeTileCoveragePercentOfImage"] / 100.0
        for frames in FRAME_COUNTS:
            baseline = frames * WIDTH * HEIGHT
            build_once_then_reuse = WIDTH * HEIGHT + frames * row["activeTileCoveragePixelsClipped"]
            rebuild_each_frame = frames * (WIDTH * HEIGHT + row["activeTileCoveragePixelsClipped"])
            variants.append({
                "tileSize": size,
                "framesPerMaskUpdate": frames,
                "activeTileFraction": fraction,
                "baselineEligibilityVisits": baseline,
                "baselineEffectEvaluationsAfterPixelCheck": frames * active_heat_pixels,
                "buildOnceClassificationPlusActiveTileVisits": build_once_then_reuse,
                "buildOnceActiveTilePixelChecks": frames * row["activeTileCoveragePixelsClipped"],
                "buildOnceEffectEvaluationsAfterPixelCheck": frames * active_heat_pixels,
                "buildEveryFrameClassificationPlusActiveTileVisits": rebuild_each_frame,
                "buildEveryFrameActiveTilePixelChecks": frames * row["activeTileCoveragePixelsClipped"],
                "buildEveryFrameEffectEvaluationsAfterPixelCheck": frames * active_heat_pixels,
                "reuseVisitsVsBaseline": build_once_then_reuse / baseline,
                "perFrameBuildVisitsVsBaseline": rebuild_each_frame / baseline,
                "idealBreakEvenFramesIgnoringDispatchAndBarriers": 1.0 / (1.0 - fraction),
            })

    report = {
        "study": "active-tile-list-amortization-lower-bound",
        "resolution": {"width": WIDTH, "height": HEIGHT},
        "model": {
            "baseline": "one screen-wide mask/gradient eligibility scan per frame plus expensive effect work only at nonzero heat pixels",
            "buildOnceThenReuse": "one screen-wide mask/gradient cull scan per mask update, then active-tile composite work per frame",
            "buildEveryFrame": "screen-wide cull scan plus active-tile composite work every frame",
            "interpretation": "pixel checks and expensive effect evaluations are reported separately; active tiles retain per-pixel early-out, so effect evaluations remain at heat pixels; no universal weighted runtime proxy",
        },
        "frameCountsPerMaskUpdate": list(FRAME_COUNTS),
        "variants": variants,
        "limits": [
            "Ignores barrier, atomic, dispatch, memory traffic, cache behavior, shader work differences, and mask upload/update cost.",
            "Build-once reuse assumes the heat mask and gradient remain unchanged for the whole interval.",
            "A per-frame rebuild has no screen-visit advantage in this model and adds active tile work.",
            "Real adoption requires end-to-end GPU timestamps including cull/list generation and consumer pass.",
        ],
    }
    path = ROOT / "assets/tile-cull-amortization-study.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for size in SELECTED_TILES:
        pair = [v for v in variants if v["tileSize"] == size and v["framesPerMaskUpdate"] in (1, 2, 4, 8, 60)]
        print(size, [(v["framesPerMaskUpdate"], round(v["reuseVisitsVsBaseline"], 3),
                      round(v["perFrameBuildVisitsVsBaseline"], 3),
                      v["baselineEffectEvaluationsAfterPixelCheck"], v["buildOnceActiveTilePixelChecks"]) for v in pair])
    print(path)


if __name__ == "__main__":
    main()
