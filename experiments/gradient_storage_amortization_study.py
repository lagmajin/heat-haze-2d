#!/usr/bin/env python3
"""Model nominal mask/gradient payload across storage formats and reuse counts."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
N=960*540
EDGES=(8,16,32)
REUSES=(1,2,4,8,16,60)
FORMATS={
 'rg32f':{'buildReadBytesPerPixel':5,'buildWriteBytesPerPixel':8,'cullReadBytesPerPixel':9,'compositeReadBytesPerCoveragePixel':9},
 'rg16f':{'buildReadBytesPerPixel':5,'buildWriteBytesPerPixel':4,'cullReadBytesPerPixel':5,'compositeReadBytesPerCoveragePixel':5},
 'rg8_snorm':{'buildReadBytesPerPixel':5,'buildWriteBytesPerPixel':2,'cullReadBytesPerPixel':3,'compositeReadBytesPerCoveragePixel':3},
 'direct_r8_neighbors':{'buildReadBytesPerPixel':0,'buildWriteBytesPerPixel':0,'cullReadBytesPerPixel':5,'compositeReadBytesPerCoveragePixel':5},
}


def main():
 source=json.loads((ROOT/'assets/mask-morphology-tile-study.json').read_text())
 variants=[]
 for row in source['results']:
  edge=row['tileSize']
  if edge not in EDGES: continue
  cov=row['tileCoveragePixels']; active=row['activeTiles']
  for reuse in REUSES:
   for name,f in FORMATS.items():
    build=N*(f['buildReadBytesPerPixel']+f['buildWriteBytesPerPixel'])
    cull=N*f['cullReadBytesPerPixel']
    composite=cov*f['compositeReadBytesPerCoveragePixel']
    total_per_frame=(build+cull+reuse*composite)/reuse
    variants.append({'maskName':row['maskName'],'tileSizePixels':edge,'maskReuseFrames':reuse,
      'gradientPath':name,'activeTiles':active,'coveragePixels':cov,'screenPixels':N,
      'gradientBuildNominalBytesPerMaskUpdate':build,'cullMaskGradientNominalBytesPerUpdate':cull,
      'compositeMaskGradientNominalBytesPerFrame':composite,
      'amortizedNominalBytesPerFrame':total_per_frame,
      'ratioVsDirectR8':total_per_frame / next((N*(FORMATS['direct_r8_neighbors']['cullReadBytesPerPixel']+FORMATS['direct_r8_neighbors']['buildReadBytesPerPixel']+FORMATS['direct_r8_neighbors']['buildWriteBytesPerPixel'])+reuse*cov*FORMATS['direct_r8_neighbors']['compositeReadBytesPerCoveragePixel'])/reuse for _ in [0]),
      'activeListAtomicEntriesPerMaskUpdate':active})
 report={'study':'gradient-storage-amortized-payload-model','resolution':{'width':960,'height':540},
   'tileEdgesPixels':list(EDGES),'maskReuseFrames':list(REUSES),'maskCases':list(dict.fromkeys(r['maskName'] for r in source['results'])),
   'modelAssumptions':{
    'screenPixels':N,
    'gradientBuild':'Precompute each mask update from five logical R8 mask loads/pixel (center and clamped neighbors); write 2-channel field according to format. This is a conservative load-count model and may overcount cache/center reuse.',
    'cull':'Every mask update scans the full screen. Stored formats read heat R8 plus gradient field; direct mode reads heat center plus four neighboring R8 values.',
    'composite':'Each frame checks active tile coverage. Stored formats read heat R8 plus gradient field; direct mode reads heat center plus four neighboring R8 values.',
    'excluded':'Source color, depth, output writes, list atomic payload, compute instructions, cache traffic, compression, dispatch/barriers, occupancy, and overlap. Active-list count is carried for context but not costed.'},
   'variants':variants,
   'limits':['Nominal format/load payload arithmetic only; not DRAM traffic, bandwidth, or GPU time.',
    'Direct derivative computes the exact same central difference from R8 values in CPU parity study, but its extra texture instructions and cache behavior are unmeasured.',
    'Gradient precompute may already exist or be shared with other consumers; amortization then changes.',
    'Tile coverage values are static CPU coverage estimates; dispatch overhead is excluded.']}
 (ROOT/'assets/gradient-storage-amortization-study.json').write_text(json.dumps(report,indent=2)+'\n')
 # Plot relative nominal payload for representative geometry, K=1/4/16.
 chosen=('road','thin_waves','dispersed_dots')
 fig,axes=plt.subplots(1,3,figsize=(14,4.5),sharey=True,constrained_layout=True)
 for ax,name in zip(axes,chosen):
  for edge in EDGES:
   for path in ('rg32f','rg16f','rg8_snorm'):
    rows=[v for v in variants if v['maskName']==name and v['tileSizePixels']==edge and v['gradientPath']==path]
    ax.plot([r['maskReuseFrames'] for r in rows],[r['ratioVsDirectR8'] for r in rows],marker='o',label=f'{edge}px {path}')
  ax.axhline(1,color='black',linestyle='--',linewidth=1)
  ax.set_xscale('log',base=2);ax.set_xticks(REUSES,labels=[str(k) for k in REUSES]);ax.set_title(name);ax.set_xlabel('Frames per mask update');ax.grid(True,alpha=.25)
 axes[0].set_ylabel('Stored-gradient / direct-R8 nominal payload')
 axes[-1].legend(fontsize=7,frameon=False)
 fig.savefig(ROOT/'assets/gradient-storage-amortization-study.png',dpi=160)
 # crossover examples at K=4 and 16
 summary={}
 for name in chosen:
  summary[name]={}
  for edge in EDGES:
   for reuse in (1,4,16,60):
    paths={v['gradientPath']:round(v['amortizedNominalBytesPerFrame']/1e6,2) for v in variants if v['maskName']==name and v['tileSizePixels']==edge and v['maskReuseFrames']==reuse}
    summary[name][f'{edge}px K={reuse} MB-frame']=paths
 print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
