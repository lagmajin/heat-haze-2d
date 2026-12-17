#!/usr/bin/env python3
"""Sweep foreground/background displacement separation for 2.5D heat haze."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
from thermal_depth_edge_sampling_study import make_scene,bilinear

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
BG_SHIFTS=(4.,8.,12.,16.)
PARALLAX_GAPS=(0.,1.,2.,4.,8.,12.)

def main():
    bg_srgb,fg_srgb,mask,_=make_scene()
    def decode(v):
        q=np.asarray(v,dtype=np.float32)/255
        return np.where(q<=.04045,q/12.92,((q+.055)/1.055)**2.4)
    def encode(v):
        q=np.clip(v,0,1)
        return np.where(q<=.0031308,q*12.92,1.055*q**(1/2.4)-.055)*255
    bg=decode(bg_srgb);fg=decode(fg_srgb)
    scene=bg*(1-mask[...,None])+fg*mask[...,None]
    fg_premult=fg*mask[...,None]
    yy,xx=np.mgrid[0:H,0:W]
    envelope=np.exp(-.5*((yy-270)/105)**2)
    edge=((mask>0)&(distance_transform_edt(mask>0)<=12))|((mask==0)&(distance_transform_edt(mask==0)<=12))
    rows=[];renders={}
    for bgshift in BG_SHIFTS:
      for gap in PARALLAX_GAPS:
        fgshift=max(0.,bgshift-gap)
        bgdx=np.full((H,W),bgshift)*envelope;fgdx=np.full((H,W),fgshift)*envelope
        # Baseline: a single already-composited image sampled using background displacement.
        naive,_=bilinear(scene,bgdx,np.zeros_like(bgdx))
        # Reference: each plane and the foreground coverage travel at their own depth shift.
        bw,_=bilinear(bg,bgdx,np.zeros_like(bgdx));fw,_=bilinear(fg_premult,fgdx,np.zeros_like(fgdx))
        alpha,_=bilinear(mask[...,None],fgdx,np.zeros_like(fgdx))
        alpha=alpha[...,0].clip(0,1)
        layered=bw*(1-alpha[...,None])+fw
        naive_srgb=encode(naive);layered_srgb=encode(layered)
        diff=np.abs(naive_srgb-layered_srgb)
        rows.append({'backgroundPeakShiftPx':bgshift,'foregroundPeakShiftPx':fgshift,'parallaxGapPx':gap,
          'fullFrameMaeRgbCode':float(diff.mean()),'edgeBandMaeRgbCode':float(diff[edge].mean()),
          'edgeBandP95RgbDifference':float(np.percentile(diff[edge],95)),
          'edgeBandMaxRgbDifference':float(diff[edge].max()),
          'changedEdgePixels':int(np.any(diff[edge]>.5,axis=1).sum()) if False else int(np.any(diff>.5,axis=2)[edge].sum()),
          'edgeBandPixels':int(edge.sum())})
        if bgshift==16. and gap in (0.,2.,4.,8.,12.):renders[gap]=(naive_srgb,layered_srgb)
    report={'study':'thermal-layered-refraction-parallax-gap-sweep','resolution':[W,H],
      'scene':'Stylized road and synthetic opaque foreground sign with hidden background plane available; warp and composite in linear light, encode sRGB for metrics/images.',
      'method':'Vary relative foreground/background horizontal peak shift; compare single composite warp at background shift against independently warped layers and foreground mask.',
      'backgroundPeakShiftsPixels':list(BG_SHIFTS),'foregroundBackgroundGapsPixels':list(PARALLAX_GAPS),
      'displacementEnvelope':'exp(-0.5*((y-270)/105)^2)',
      'results':rows,'limitations':['Synthetic opaque sign, one stylized background, CPU bilinear sampler.','Hidden per-layer background is known in this scene; a single RGB+depth image cannot reconstruct disoccluded pixels.','No subjective quality judgment or GPU time; depth shift is illustrative, not calibrated camera projection.']}
    (ROOT/'assets/thermal-layer-parallax-sweep.json').write_text(json.dumps(report,indent=2)+'\n')
    matrix=np.array([[next(r['edgeBandMaeRgbCode'] for r in rows if r['backgroundPeakShiftPx']==b and r['parallaxGapPx']==g) for g in PARALLAX_GAPS] for b in BG_SHIFTS])
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    im=axes[0].imshow(matrix,aspect='auto',origin='lower',cmap='magma')
    axes[0].set_xticks(range(len(PARALLAX_GAPS)),labels=PARALLAX_GAPS);axes[0].set_yticks(range(len(BG_SHIFTS)),labels=BG_SHIFTS)
    axes[0].set_xlabel('Foreground/background shift gap (px)');axes[0].set_ylabel('Background peak shift (px)');axes[0].set_title('Silhouette edge-band MAE')
    fig.colorbar(im,ax=axes[0],label='RGB code difference')
    for b in BG_SHIFTS:
      vals=[next(r['edgeBandP95RgbDifference'] for r in rows if r['backgroundPeakShiftPx']==b and r['parallaxGapPx']==g) for g in PARALLAX_GAPS]
      axes[1].plot(PARALLAX_GAPS,vals,marker='o',label=f'background {b:g}px')
    axes[1].set_xlabel('Foreground/background shift gap (px)');axes[1].set_ylabel('Edge-band RGB p95 difference');axes[1].set_title('Parallax separation sensitivity');axes[1].grid(alpha=.25);axes[1].legend()
    fig.savefig(ROOT/'assets/thermal-layer-parallax-sweep.png',dpi=160)
    panels=[]
    for gap in (0.,2.,4.,8.,12.):panels.extend(renders[gap])
    Image.fromarray(np.concatenate(panels,axis=1).clip(0,255).astype(np.uint8),'RGB').save(ROOT/'assets/thermal-layer-parallax-render.png')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
