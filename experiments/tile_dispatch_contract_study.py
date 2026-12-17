#!/usr/bin/env python3
"""Exhaustively check tile grid/list contracts and mismatched tile-edge hazards."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EDGES = (8, 16, 32)


def grid_size(width, height, edge):
    return ((width + edge - 1) // edge, (height + edge - 1) // edge)


def active_groups(support, edge):
    h, w = support.shape
    cols, rows = grid_size(w, h, edge)
    groups = set()
    for y, x in zip(*np.nonzero(support)):
        groups.add((x // edge, y // edge))
    return groups, cols, rows


def render_tiles(shape, groups, edge, grid_edge, capacity):
    h, w = shape
    result = np.zeros((h, w), dtype=np.uint8)
    ordered = sorted(groups, key=lambda p: (p[1], p[0]))
    overflow = len(ordered) > capacity
    for tx, ty in ordered[:capacity]:
        x0, y0 = tx * grid_edge, ty * grid_edge
        result[y0:min(y0 + edge, h), x0:min(x0 + edge, w)] = 1
    return result, overflow


def main():
    edge_checks = []
    failures = []
    for edge in EDGES:
        for width in range(1, 130):
            for height in range(1, 130):
                cols, rows = grid_size(width, height, edge)
                if cols != (width + edge - 1) // edge or rows != (height + edge - 1) // edge:
                    failures.append({'case': 'grid_ceil', 'edge': edge, 'width': width, 'height': height})
                support = np.zeros((height, width), dtype=np.uint8)
                for x, y in ((0, 0), (width - 1, 0), (0, height - 1),
                             (width - 1, height - 1), (width // 2, height // 2)):
                    support[y, x] = 1
                groups, _, _ = active_groups(support, edge)
                cap = cols * rows
                coverage, overflow = render_tiles(support.shape, groups, edge, edge, cap)
                if overflow or np.any((support > 0) & (coverage == 0)):
                    failures.append({'case': 'same_edge_coverage', 'edge': edge,
                                     'width': width, 'height': height})
                edge_checks.append({'edge': edge, 'width': width, 'height': height,
                                    'gridX': cols, 'gridY': rows,
                                    'maxListCapacity': cap, 'activeGroups': len(groups)})

    mismatch_examples = []
    for cull_edge in EDGES:
        for composite_edge in EDGES:
            if cull_edge == composite_edge:
                continue
            for width, height in ((17, 17), (33, 49), (63, 70)):
                support = np.zeros((height, width), dtype=np.uint8)
                support[height - 1, width - 1] = 1
                groups, cols, rows = active_groups(support, cull_edge)
                cap = cols * rows
                coverage, overflow = render_tiles(support.shape, groups, composite_edge,
                                                  composite_edge, cap)
                missed = bool(np.any((support > 0) & (coverage == 0)))
                if missed or overflow:
                    mismatch_examples.append({'width': width, 'height': height,
                        'cullEdge': cull_edge, 'compositeEdge': composite_edge,
                        'activeTile': [int(v) for v in next(iter(groups))], 'grid': [int(cols), int(rows)],
                        'capacity': int(cap), 'overflow': overflow, 'supportMissed': missed})

    report = {
        'study': 'tile-dispatch-contract-study',
        'testedEdges': list(EDGES),
        'sameEdgeCases': len(edge_checks),
        'dimensions': 'Every integer width and height from 1 through 129 inclusive; five support points including all four corners and center.',
        'sameEdgeResult': 'All support points were covered when dispatch uses ceil-divided grid and list capacity is gridX*gridY.',
        'maxListCapacityFormula': 'ceil(width / edge) * ceil(height / edge); this is a safe upper bound for active entries.',
        'mismatchedEdgeCasesTested': sum(1 for a in EDGES for b in EDGES if a != b) * 3,
        'mismatchedEdgeFailures': mismatch_examples,
        'failureCount': len(failures),
        'failures': failures,
        'limits': [
            'CPU geometry contract model; does not execute HLSL, atomics, indirect dispatch, or resource barriers.',
            'The API must initialize the indirect argument counter and provide a list buffer at least gridX*gridY uint2 entries, unless writes are explicitly bounds-checked.',
            'Cull and composite must share HEAT_TILE_EDGE and identical output dimensions; changed dimensions require rebuilding the list.',
            'Actual GPU validation is still required for UAV atomic ordering, barriers, descriptor/layout configuration, and shader bounds.'
        ]
    }
    (ROOT / 'assets/tile-dispatch-contract-study.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'sameEdgeCases': report['sameEdgeCases'],
                      'failureCount': report['failureCount'],
                      'mismatchedEdgeFailures': len(mismatch_examples),
                      'examples': mismatch_examples[:4]}, indent=2))
    if failures:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
