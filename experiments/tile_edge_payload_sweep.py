#!/usr/bin/env python3
"""Extend the nominal tiled payload model across 8/16/32 px tile edges."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REUSES = (1, 2, 4, 8, 16, 60)
TILE_SIZES = (8, 16, 32)


def main():
    source = json.loads((ROOT / 'assets/mask-morphology-tile-study.json').read_text())
    variants = []
    for row in source['results']:
        if row['tileSize'] not in TILE_SIZES:
            continue
        pixels = 960 * 540
        support = row['effectSupportPixels']
        coverage = row['tileCoveragePixels']
        active_tiles = row['activeTiles']
        # 17 B per screen pixel plus one depth byte for each support pixel.
        baseline = pixels * 17 + support
        # One mask build: R8 heat + RG32F gradient scan, uint2 append + counter atomic.
        cull = pixels * 9 + active_tiles * 12
        # Every frame: 8 B/pixel copy, heat+gradient checks over covered pixels,
        # then depth/source/output access over effect support.
        frame = pixels * 8 + coverage * 9 + support * 9
        for reuse in REUSES:
            tiled = cull / reuse + frame
            variants.append({
                'maskName': row['maskName'], 'tileSizePixels': row['tileSize'],
                'maskReusesPerBuild': reuse, 'screenPixels': pixels,
                'supportPixels': support, 'activeTiles': active_tiles,
                'tileCoveragePixels': coverage,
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
        ax.axhline(1, color='black', linestyle='--', linewidth=1)
        ax.set_title(f'{edge}px tiles')
        ax.set_xscale('log', base=2); ax.set_xticks(REUSES, labels=[str(x) for x in REUSES])
        ax.set_xlabel('Frames per mask build'); ax.grid(True, alpha=.25)
    axes[0].set_ylabel('Tiled / full-screen nominal payload')
    axes[-1].legend(frameon=False, fontsize=8, loc='best')
    fig.savefig(ROOT / 'assets/tile-edge-payload-sweep.png', dpi=160)
    print(json.dumps({edge: {name: [round(v['amortizedTiledOverBaseline'], 3) for v in variants
                   if v['tileSizePixels'] == edge and v['maskName'] == name and v['maskReusesPerBuild'] in (1,4,16)]
                   for name in names} for edge in TILE_SIZES}, indent=2))

if __name__ == '__main__':
    main()
