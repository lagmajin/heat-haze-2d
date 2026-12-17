#!/usr/bin/env python3
"""Compare heat-mask Gaussian prefiltering, refraction image change and tile support."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mask_morphology_tile_study as morph
import output_roi_safety_study as roi
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import gradient, metrics

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
SIGMAS=(0.0,0.5,1.0,2.0)
TILES=(8,16,32)
TIME,SCALE,STRENGTH=1.2,28.0,18.0
DEPTH_WEIGHT,LENS_MIX=.65,.5

def active_tile_stats(support,edge):
    h,w=support.shape; cols=(w+edge-1)//edge; rows=(h+edge-1)//edge
    padded=np.zeros((rows*edge,cols*edge),dtype=bool); padded[:h,:w]=support
    grid=padded.reshape(rows,edge,cols,edge).transpose(0,2,1,3).any(axis=(2,3))
    coverage=np.repeat(np.repeat(grid,edge,axis=0),edge,axis=1)[:h,:w]
    return {'activeTiles':int(grid.sum()),'totalTiles':int(grid.size),'coveragePixels':int(coverage.sum()),
            'coveragePercent':float(coverage.mean()*100)}

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    depth_scale=1-DEPTH_WEIGHT*(1-(.34+.66*depth))
    morph.WIDTH,morph.HEIGHT=W,H
    masks=morph.morphology_masks(); rows=[]; images={}
    for name,mask8 in masks.items():
        base=mask8.astype(np.float32)/255
        reference=None
        for sigma in SIGMAS:
            heat=base.copy() if sigma==0 else gaussian_filter(base,sigma=sigma,mode='nearest',truncate=3).astype(np.float32)
            heat=np.clip(heat,0,1)
            gx,gy=gradient(heat)
            dx,dy=roi.displacements(heat,depth_scale,gx,gy,STRENGTH,SCALE,TIME)
            image=render.image_sample_linear(bg,dx,dy)
            if sigma==0: reference=image
            support=(heat>1/255)|(np.abs(gx)>1/255)|(np.abs(gy)>1/255)
            grad_mag=np.hypot(gx,gy)
            edge_band=(np.abs(gx)>1/255)|(np.abs(gy)>1/255)
            curvature=np.abs(laplace(heat))[edge_band] if np.any(edge_band) else np.array([0.0])
            row={'maskName':name,'gaussianSigmaPixels':sigma,'strengthPixels':STRENGTH,
                'noiseScalePixels':SCALE,'fixedTimeSeconds':TIME,'thresholdCode':1,
                'supportPixels':int(support.sum()),'supportPercent':float(support.mean()*100),
                'gradientMagnitude':{'mean':float(grad_mag.mean()),'p95':float(np.percentile(grad_mag,95)),'max':float(grad_mag.max())},
                'gradientCurvatureAbsOnEdgeBand':{'edgePixels':int(edge_band.sum()),'mean':float(curvature.mean()),'p95':float(np.percentile(curvature,95)),'max':float(curvature.max())},
                'tileSupport':{str(edge):active_tile_stats(support,edge) for edge in TILES}}
            if sigma>0: row['imageDifferenceVsUnblurred']=metrics(reference,image)
            else: row['imageDifferenceVsUnblurred']={'changedPixels':0,'changedPercent':0.0,'maeRgbCode':0.0,'rmseRgbCode':0.0,'maxRgbDifference':0}
            rows.append(row)
            if name in ('road','thin_waves','dispersed_dots'):
                images[(name,sigma)]=image
    report={'study':'heat-mask-edge-gaussian-prefilter-quality','resolution':[W,H],
      'maskCases':list(masks),'gaussianSigmaPixels':list(SIGMAS),'tileEdgesPixels':list(TILES),
      'thresholdCode':1,'supportRule':'heat > 1/255 OR abs(gradient.x) > 1/255 OR abs(gradient.y) > 1/255, matching one-code cull threshold scale.',
      'renderConditions':{'timeSeconds':TIME,'noiseScalePixels':SCALE,'strengthPixels':STRENGTH,'depthWeight':DEPTH_WEIGHT,'lensMix':LENS_MIX},
      'blur':'Separable scipy Gaussian blur in float32 with nearest boundary, truncate=3 sigma; sigma 0 preserves source mask.',
      'results':rows,
      'limits':['One static frame on one road background/depth map; synthetic morphologies are diagnostic shapes.',
        'Gaussian blur changes the thermal support and appearance; measurements are not a perceptual quality score.',
        'The thresholded support count models the existing 1-code cull threshold; exact-zero culling without threshold has different support.',
        'Blur generation cost, GPU filtering, image texture format, temporal motion and GPU time are not measured.']}
    (ROOT/'assets/mask-edge-blur-quality-study.json').write_text(json.dumps(report,indent=2)+'\n')
    # Render grid with mask and sigma columns.
    fig,axes=plt.subplots(3,4,figsize=(14,7),constrained_layout=True)
    for i,name in enumerate(('road','thin_waves','dispersed_dots')):
        for j,sigma in enumerate(SIGMAS):
            axes[i,j].imshow(images[(name,sigma)])
            axes[i,j].set_title(f'{name} · σ={sigma:g}px'); axes[i,j].axis('off')
    fig.savefig(ROOT/'assets/mask-edge-blur-render-comparison.png',dpi=145)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    for name in masks:
        selected=[r for r in rows if r['maskName']==name]
        axes[0].plot(SIGMAS,[r['imageDifferenceVsUnblurred']['maeRgbCode'] for r in selected],marker='o',label=name)
        axes[1].plot(SIGMAS,[r['supportPercent'] for r in selected],marker='o',label=name)
        axes[2].plot(SIGMAS,[r['gradientCurvatureAbsOnEdgeBand']['p95'] for r in selected],marker='o',label=name)
    for ax,title,ylabel in zip(axes,('Output image change','1-code thermal support','Mask curvature p95'),('RGB MAE vs σ=0 (code/255)','Screen pixels (%)','|laplace(heat)|')):
        ax.set_title(title); ax.set_xlabel('Gaussian sigma (px)'); ax.set_ylabel(ylabel); ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.savefig(ROOT/'assets/mask-edge-blur-quality-study.png',dpi=155)
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),sharey=True,constrained_layout=True)
    for ax,edge in zip(axes,TILES):
        for name in masks:
            selected=[r for r in rows if r['maskName']==name]
            ax.plot(SIGMAS,[r['tileSupport'][str(edge)]['activeTiles'] for r in selected],marker='o',label=name)
        ax.set_title(f'{edge}px tiles'); ax.set_xlabel('Gaussian sigma (px)'); ax.set_ylabel('Active tiles'); ax.grid(alpha=.25)
    axes[-1].legend(fontsize=7)
    fig.savefig(ROOT/'assets/mask-edge-blur-tile-support.png',dpi=155)
    print(json.dumps([r for r in rows if r['maskName'] in ('road','thin_waves','dispersed_dots')],indent=2))

if __name__=='__main__': main()
