#!/usr/bin/env python3
"""Compare compact tile-list metadata encodings by capacity and nominal bytes."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EDGES = (8, 16, 32)
MASK_DATA = ROOT / 'assets/mask-morphology-tile-study.json'

def main():
    source = json.loads(MASK_DATA.read_text())
    results = []
    for row in source['results']:
        edge = row['tileSize']
        if edge not in EDGES: continue
        total = row['totalTiles']; active = row['activeTiles']
        # Same conservative no-overflow capacity: every screen tile may become active.
        encodings = {
            'uint2_append': {'buildBytes': total * 8, 'listBytes': total * 8,
                             'activeBytes': active * 8, 'countBytes': 4},
            'linear_index_append': {'buildBytes': total * 4, 'listBytes': total * 4,
                                    'activeBytes': active * 4, 'countBytes': 4},
            'dense_bitset': {'buildBytes': total / 8, 'listBytes': (total + 7)//8,
                             'activeBytes': (total + 7)//8, 'countBytes': 0},
        }
        for name, sizes in encodings.items():
            results.append({'maskName': row['maskName'], 'tileSizePixels': edge,
                'totalTiles': total, 'activeTiles': active,
                'activeFraction': active / total,
                'encoding': name, **sizes,
                'rebuildBytesPerFramePlusResident': sizes['buildBytes'] + sizes['listBytes'],
                'residentBytes': sizes['listBytes'] + sizes['countBytes']})
    report = {
        'study': 'tile-metadata-encoding-capacity-model',
        'resolution': {'width':960,'height':540}, 'tileEdgesPixels':list(EDGES),
        'methods': {
          'uint2_append':'Atomic append of 8-byte (x,y) coordinates; reserve worst-case capacity for every tile.',
          'linear_index_append':'Atomic append of 4-byte row-major tile index; derive x/y in consumer.',
          'dense_bitset':'One bit per tile, written by one group per tile without global append; consumer dispatches grid and tests bit.'},
        'interpretation':'Metadata capacity and nominal transfer only. Does not estimate group execution, atomics, cache-line traffic, scan, or GPU time.',
        'results':results,
        'limits':['Append variants assume full-grid worst-case allocation even when only a few tiles are active.','Dense bitset needs no active-list compaction but consumer still launches all tile groups unless a separate compaction/indirect mechanism exists.','Metadata bytes omit heat/gradient, background copy, tile pixel processing, barriers, reset, descriptor and dispatch costs.','No GPU runtime or timestamp available; selection requires end-to-end measurement.']}
    (ROOT/'assets/tile-metadata-encoding-study.json').write_text(json.dumps(report,indent=2)+'\n')
    masks=list(dict.fromkeys(r['maskName'] for r in results))
    fig, axes=plt.subplots(1,3,figsize=(13,4.6),sharey=True,constrained_layout=True)
    styles={'uint2_append':'o-','linear_index_append':'s-','dense_bitset':'^-'}
    for ax,edge in zip(axes,EDGES):
      for enc,style in styles.items():
        vals=[]
        for mask in masks:
          row=next(r for r in results if r['tileSizePixels']==edge and r['maskName']==mask and r['encoding']==enc)
          vals.append(row['residentBytes'])
        ax.plot(masks,vals,style,label=enc)
      ax.set_title(f'{edge}px tiles'); ax.tick_params(axis='x',rotation=50); ax.grid(alpha=.25); ax.set_ylabel('Resident metadata bytes')
    axes[-1].legend(frameon=False,fontsize=8)
    fig.savefig(ROOT/'assets/tile-metadata-encoding-study.png',dpi=160)
    for edge in EDGES:
      print('edge',edge)
      for mask in masks:
        rs=[r for r in results if r['tileSizePixels']==edge and r['maskName']==mask]
        print(mask,'active',rs[0]['activeTiles'],'/',rs[0]['totalTiles'], 'resident uint2/index/bitset',[round(next(r['residentBytes'] for r in rs if r['encoding']==e),1) for e in styles])

if __name__=='__main__': main()
