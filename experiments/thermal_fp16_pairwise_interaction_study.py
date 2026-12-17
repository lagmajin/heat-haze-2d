#!/usr/bin/env python3
"""Compare FP16 temperature storage and gradient arithmetic error interaction."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import thermal_pairwise_gradient_temporal_study as base
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import metrics

ROOT=Path(__file__).resolve().parents[1]

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    names=['fp32_four_index','fp32_pairwise','fp16_delta_four_index','fp16_delta_pairwise','fp16_absolute_pairwise']
    tracks={k:[] for k in names}; supports=[]; frames=[]
    for f in range(base.FRAMES):
        rise=base.make_rise(f); support=rise>.01*base.MAX_RISE; supports.append(support)
        true=(base.AMBIENT+rise).astype(np.float32)
        temp16=(rise/base.MAX_RISE).astype(np.float16).astype(np.float32)*base.MAX_RISE+base.AMBIENT
        tempabs=(base.AMBIENT+rise).astype(np.float16).astype(np.float32)
        row={}
        for label,temp in [('fp32',true),('delta16',temp16),('absolute16',tempabs)]:
            tl,tr,tu,td=base.clamped_neighbors(temp)
            nl=(1+base.NREF*base.AMBIENT/tl).astype(np.float32);nr=(1+base.NREF*base.AMBIENT/tr).astype(np.float32)
            nu=(1+base.NREF*base.AMBIENT/tu).astype(np.float32);nd=(1+base.NREF*base.AMBIENT/td).astype(np.float32)
            dx=.5*(nr-nl)/base.PX_WORLD*base.FOCAL*base.PROJ*base.PATH
            dy=.5*(nd-nu)/base.PX_WORLD*base.FOCAL*base.PROJ*base.PATH
            if True:
                gx=.5*base.NREF*base.AMBIENT*(tl-tr)/np.maximum(tl*tr,1.)/base.PX_WORLD
                gy=.5*base.NREF*base.AMBIENT*(tu-td)/np.maximum(tu*td,1.)/base.PX_WORLD
                dpx=gx*base.FOCAL*base.PROJ*base.PATH; dpy=gy*base.FOCAL*base.PROJ*base.PATH
                row['fp32_pairwise' if label=='fp32' else ('delta16_pairwise' if label=='delta16' else 'absolute16_pairwise')]=(dpx,dpy)
            row['fp32_four' if label=='fp32' else ('delta16_four' if label=='delta16' else 'absolute16_pairwise')]=(dx,dy)
        for out, source in zip(names, ['fp32_four','fp32_pairwise','delta16_four','delta16_pairwise','absolute16_pairwise']): tracks[out].append(row[source])
        if f==15:
            frames=[render.image_sample_linear(bg,*row[source]) for source in ['fp32_four','fp32_pairwise','delta16_four','delta16_pairwise','absolute16_pairwise']]
    ref=tracks['fp32_pairwise']; result={}
    for k in names:
        es=[]; temporal=[]; img=[]
        for i in range(base.FRAMES):
            dx,dy=tracks[k][i];rx,ry=ref[i]
            es.append(np.hypot(dx-rx,dy-ry)[supports[i]])
            img.append(metrics(render.image_sample_linear(bg,rx,ry),render.image_sample_linear(bg,dx,dy)))
            if i:
                px,py=tracks[k][i-1];prx,pry=ref[i-1]
                temporal.append(np.hypot((dx-px)-(rx-prx),(dy-py)-(ry-pry))[supports[i]|supports[i-1]])
        e=np.concatenate(es);te=np.concatenate(temporal)
        result[k]={'displacementErrorPx':{'p95':float(np.percentile(e,95)),'p99':float(np.percentile(e,99)),'max':float(e.max())},
          'temporalIncrementResidualPx':{'p95':float(np.percentile(te,95)),'p99':float(np.percentile(te,99)),'max':float(te.max())},
          'frameImageMaeVsFp32PairwiseP95':float(np.percentile([x['maeRgbCode'] for x in img],95))}
    report={'study':'thermal-fp16-pairwise-interaction','resolution':[base.W,base.H],
      'motion':{'fps':base.FPS,'frames':base.FRAMES,'pixelsPerFrame':base.SPEED/base.FPS},
      'temperatureEncoding':'delta16: round(deltaT/80K) to IEEE binary16 then decode and restore Kelvin; absolute16: round Kelvin directly to binary16',
      'reference':'FP32 sampled temperature with pairwise reciprocal difference',
      'results':result,
      'limitations':['CPU NumPy float32 arithmetic and idealized binary16 round-trip; hardware texture filtering, GPU time and HLSL image parity are not measured.','Single smooth translating plume and one background; no evolving turbulence or perceptual flicker test.']}
    (ROOT/'assets/thermal-fp16-pairwise-interaction-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    labels=['FP32\nfour-index','FP32\npairwise','delta FP16\nfour-index','delta FP16\npairwise','absolute FP16\npairwise']
    ax[0].bar(labels,[result[k]['displacementErrorPx']['p95'] for k in names],color='#4f7f9d');ax[0].set_ylabel('Displacement error p95 (px)');ax[0].set_title('vs FP32 pairwise reference')
    ax[1].bar(labels,[result[k]['temporalIncrementResidualPx']['p99'] for k in names],color='#bd8050');ax[1].set_ylabel('Temporal residual p99 (px)');ax[1].set_title('31 frames at 0.3 px/frame')
    fig.savefig(ROOT/'assets/thermal-fp16-pairwise-interaction-study.png',dpi=160)
    Image.fromarray(np.concatenate(frames,axis=1).astype(np.uint8),'RGB').save(ROOT/'assets/thermal-fp16-pairwise-interaction-render.png')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
