#!/usr/bin/env python3
"""Extend the nominal tiled payload model across 8/16/32 px tile edges."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import mask_morphology_tile_study as morphology

ROOT = Path(__file__).resolve().parents[1]
REUSES = (1, 2, 4, 8, 16, 60)
TILE_SIZES = (8, 16, 32)


def main():
    source = json.loads((ROOT / 'assets/mask-morphology-tile-study.json').read_text())
    morphology.WIDTH, morphology.HEIGHT = 960, 540
    masks = morphology.morphology_masks()
    support_bounds = {}
    for name, mask in masks.items():
        support = morphology.gradient_support(mask)
        yy, xx = np.nonzero(support)
        support_bounds[name] = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
    variants = []
    for row in source['results']:
        if row['tileSize'] not in TILE_SIZES:
            continue
        pixels = 960 * 540
        support = row['effectSupportPixels']
        coverage = row['tileCoveragePixels']
        active_tiles = row['activeTiles']
        x0, y0, x1, y1 = support_bounds[row['maskName']]
        rect_w, rect_h = x1 - x0, y1 - y0
        rect_pixels = rect_w * rect_h
        # ROI dispatch begins at the exact support bound; final groups can contain invalid tail threads.
        roi_threads = (((rect_w + row['tileSize'] - 1) // row['tileSize']) * row['tileSize']
                       * ((rect_h + row['tileSize'] - 1) // row['tileSize']) * row['tileSize'])
        # 17 B per screen pixel plus one depth byte for each support pixel.
        baseline = pixels * 17 + support
        # One mask build: R8 heat + RG32F gradient scan, uint2 append + counter atomic.
        cull = pixels * 9 + active_tiles * 12
        # Every frame: 8 B/pixel copy, heat+gradient checks over covered pixels,
        # then depth/source/output access over effect support.
        frame = pixels * 8 + coverage * 9 + support * 9
        roi_frame = pixels * 8 + rect_pixels * 9 + support * 9
        for reuse in REUSES:
            tiled = cull / reuse + frame
            tiled_vs_roi_crossover = (cull / (9 * max(1, rect_pixels - coverage))
                                      if rect_pixels > coverage else None)
            variants.append({
                'maskName': row['maskName'], 'tileSizePixels': row['tileSize'],
                'maskReusesPerBuild': reuse, 'screenPixels': pixels,
                'supportPixels': support, 'activeTiles': active_tiles,
                'tileCoveragePixels': coverage,
                'supportBoundsXYXY': [x0, y0, x1, y1],
                'roiRectanglePixels': rect_pixels,
                'roiPaddedThreadCount': roi_threads,
                'roiNominalPayloadPerFrame': roi_frame,
                'roiOverFullscreenBaseline': roi_frame / baseline,
                'tiledOverRoiNominalPayload': tiled / roi_frame,
                'tileCullBreakEvenMaskReuseFramesVsROI': tiled_vs_roi_crossover,
                'baselineNominalBytesPerFrame': baseline,
                'cullBuildNominalBytesPerMaskUpdate': cull,
                'copyPlusTileNominalBytesPerFrame': frame,
                'amortizedTiledNominalBytesPerFrame': tiled,
                'amortizedTiledOverBaseline': tiled / baseline,
                'percentNominalPayloadChange': (tiled / baseline - 1) * 100,
            })
    report = {
        'study': 'tiled-composite-tile-edge-payload-sweep',
        'resolution': {'width': 960, 'height': 540},
        'tileSizesPixels': list(TILE_SIZES), 'maskReuseCounts': list(REUSES),
        'method': 'Reuse support/coverage/active-tile counts from mask-morphology-tile-study.json; compute nominal format payload according to tiled-gpu-access-model.json.',
        'interpretation': 'Format payload arithmetic only; not DRAM traffic, measured bandwidth, instruction issue, or GPU time.',
        'variants': variants,
        'limits': [
            'Includes one 9 B/pixel heat+gradient cull scan amortized over mask reuse and 12 B per active tile append/counter cost.',
            'Every frame includes 8 B/pixel background copy, 9 B per covered tile pixel, and 9 B per effect-support pixel.',
            'ROI baseline uses one support bounding rectangle with 9 B per rectangle pixel plus the same copy and support work; bbox generation cost is excluded and assumes a cached/static mask.',
            'ROI padded thread count reports rounded-up group invocations; pixel payload excludes invalid tail threads. Scheduler cost of those threads is not modeled.',
            'Cache reuse, dispatch/barrier overhead, shader occupancy, compression, and copy overlap are not modeled.',
            'Different tile edge changes coverage and therefore the modeled per-frame cost; actual implementation must measure image parity and timestamps on GPU.'
        ]
    }
    (ROOT / 'assets/tile-edge-payload-sweep.json').write_text(json.dumps(report, indent=2) + '\n')
    names = list(dict.fromkeys(v['maskName'] for v in variants))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True, sharey=True)
    for ax, edge in zip(axes, TILE_SIZES):
        for name in names:
            chosen = [v for v in variants if v['maskName'] == name and v['tileSizePixels'] == edge]
            ax.plot([v['maskReusesPerBuild'] for v in chosen],
                    [v['amortizedTiledOverBaseline'] for v in chosen], marker='o', label=name)
            roi_ratio = chosen[0]['roiOverFullscreenBaseline']
            roi_label = 'bounding ROI' if name == names[0] else None
            ax.plot(REUSES, [roi_ratio] * len(REUSES), linestyle=':', alpha=.6, color='gray', label=roi_label)
        ax.axhline(1, color='black', linestyle='--', linewidth=1)
        ax.set_title(f'{edge}px tiles')
        ax.set_xscale('log', base=2); ax.set_xticks(REUSES, labels=[str(x) for x in REUSES])
        ax.set_xlabel('Frames per mask build'); ax.grid(True, alpha=.25)
    axes[0].set_ylabel('Tiled / full-screen nominal payload')
    axes[-1].legend(frameon=False, fontsize=8, loc='best')
    fig.savefig(ROOT / 'assets/tile-edge-payload-sweep.png', dpi=160)
    summary = {}
    for edge in TILE_SIZES:
        summary[str(edge)] = {}
        for name in names:
            chosen = [v for v in variants if v['tileSizePixels'] == edge and v['maskName'] == name]
            roi_ratio = chosen[0]['roiOverFullscreenBaseline']
            wins = [v['maskReusesPerBuild'] for v in chosen if v['amortizedTiledOverBaseline'] < roi_ratio]
            summary[str(edge)][name] = {
                'roiOverFullscreen': round(roi_ratio, 3),
                'tiledOverFullscreenAtReuse1_4_16': [round(v['amortizedTiledOverBaseline'], 3)
                    for v in chosen if v['maskReusesPerBuild'] in (1,4,16)],
                'firstSampledReuseWhereTiledBeatsRoi': min(wins) if wins else None,
                'continuousBreakEvenReuseFrames': round(chosen[0]['tileCullBreakEvenMaskReuseFramesVsROI'], 2)
                    if chosen[0]['tileCullBreakEvenMaskReuseFramesVsROI'] is not None else None}
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
