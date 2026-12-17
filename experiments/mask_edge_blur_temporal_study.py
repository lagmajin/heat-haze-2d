#!/usr/bin/env python3
"""Measure temporal residual and tile-support change from heat-mask preblur."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mask_morphology_tile_study as morph
import output_roi_safety_study as roi
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import resize_linear, gradient, metrics

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
SIGMAS=(0.0,.5,1.0,2.0)
TILES=(8,16,32)
FPS,DURATION=60,.5
STRENGTH,SCALE=8.0,28.0
VX,VY=18.0,5.0

def translate(field,dx,dy):
    h,w=field.shape[:2]
    return render.sample_bilinear(field,np.arange(w,dtype=np.float32)-dx,np.arange(h,dtype=np.float32)-dy)

def scalar_stats(a):
    a=np.asarray(a,dtype=np.float64)
    return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'max':float(a.max())}

def tile_support(heat,gx,gy,edge):
    support=(heat>1/255)|(np.abs(gx)>1/255)|(np.abs(gy)>1/255)
    h,w=support.shape; rows=(h+edge-1)//edge; cols=(w+edge-1)//edge
    padded=np.zeros((rows*edge,cols*edge),dtype=bool); padded[:h,:w]=support
    tiles=padded.reshape(rows,edge,cols,edge).transpose(0,2,1,3).any(axis=(2,3))
    return int(tiles.sum())

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    depth_scale=1-.65*(1-(.34+.66*depth))
    morph.WIDTH,morph.HEIGHT=W,H
    masks=morph.morphology_masks()
    cases={'road':masks['road'],'thin_waves':masks['thin_waves'],'dispersed_dots':masks['dispersed_dots']}
    times=np.arange(round(DURATION*FPS)+1,dtype=np.float32)/FPS
    rows=[]; images={}
    for name,mask8 in cases.items():
        base=mask8.astype(np.float32)/255
        variants={sig:(base if sig==0 else gaussian_filter(base,sigma=sig,mode='nearest',truncate=3).astype(np.float32)) for sig in SIGMAS}
        for sigma,field in variants.items():
            gx,gy=gradient(field)
            previous={}
            displacement_frame_p95=[]; temporal_residual_p95=[]; temporal_residual_max=[]
            heat_support_percent=[]; effect_support_percent=[]; frame_tile_counts={str(e):[] for e in TILES}
            image_diffs=[]; midpoint_image=None; ref_midpoint=None
            for frame,t in enumerate(times):
                ox,oy=VX*float(t),VY*float(t)
                heat=translate(field,ox,oy)
                gx,gy=gradient(heat)
                dx,dy=roi.displacements(heat,depth_scale,gx,gy,STRENGTH,SCALE,float(t))
                support=(heat>0)|(gx!=0)|(gy!=0)
                threshold_support=(heat>1/255)|(np.abs(gx)>1/255)|(np.abs(gy)>1/255)
                heat_support_percent.append(float((heat>1/255).mean()*100))
                effect_support_percent.append(float(threshold_support.mean()*100))
                for edge in TILES: frame_tile_counts[str(edge)].append(tile_support(heat,gx,gy,edge))
                if sigma==0:
                    ref_dx,ref_dy=dx,dy; ref_support=support
                else:
                    ref_heat=translate(variants[0.0],ox,oy)
                    rgx,rgy=gradient(ref_heat)
                    ref_dx,ref_dy=roi.displacements(ref_heat,depth_scale,rgx,rgy,STRENGTH,SCALE,float(t))
                    ref_support=(ref_heat>0)|(rgx!=0)|(rgy!=0)
                    err=np.hypot(dx-ref_dx,dy-ref_dy)[support|ref_support]
                    displacement_frame_p95.append(float(np.percentile(err,95)))
                if frame:
                    if sigma==0:
                        temporal_residual_p95.append(0.0); temporal_residual_max.append(0.0)
                    else:
                        prdx,prdy,ps=previous['candidate']; rprx,rpry,rps=previous['reference']
                        active=support|ps|ref_support|rps
                        residual=np.hypot((dx-prdx)-(ref_dx-rprx),(dy-prdy)-(ref_dy-rpry))[active]
                        temporal_residual_p95.append(float(np.percentile(residual,95)))
                        temporal_residual_max.append(float(residual.max()))
                previous={'candidate':(dx.copy(),dy.copy(),support.copy()),
                          'reference':(ref_dx.copy(),ref_dy.copy(),ref_support.copy())}
                if frame==round(DURATION*FPS/2):
                    midpoint_image=render.image_sample_linear(bg,dx,dy)
                    ref_midpoint=render.image_sample_linear(bg,ref_dx,ref_dy)
                    images[(name,sigma)]=midpoint_image
            if sigma==0:
                displacement_frame_p95=[0.0]*len(times); temporal_residual_p95=[0.0]*(len(times)-1); temporal_residual_max=[0.0]*(len(times)-1)
                ref_midpoint=midpoint_image
            rows.append({'maskName':name,'gaussianSigmaPixels':sigma,'frames':len(times),'fps':FPS,
              'durationSeconds':DURATION,'motionVelocityPixelsPerSecond':[VX,VY],
              'perFrameMotionPixels':[VX/FPS,VY/FPS],'strengthPixels':STRENGTH,'noiseScalePixels':SCALE,
              'heatSupportPercentDuringMotion':scalar_stats(heat_support_percent),
              'effectSupportPercentDuringMotion':scalar_stats(effect_support_percent),
              'activeTileCountsDuringMotion':{e:scalar_stats(v) for e,v in frame_tile_counts.items()},
              'framewiseDisplacementDifferencePx':scalar_stats(displacement_frame_p95),
              'temporalIncrementResidualPx':scalar_stats(temporal_residual_p95),
              'temporalIncrementResidualMaxPx':scalar_stats(temporal_residual_max),
              'midpointImageDifferenceVsUnblurred':metrics(ref_midpoint,midpoint_image)})
    fig,axes=plt.subplots(3,6,figsize=(18,8),constrained_layout=True)
    for i,name in enumerate(cases):
        cols=((0,'full reference'),(.5,'σ=.5px'),(1,'σ=1px'),(2,'σ=2px'),(1,'σ=1px · render'),(2,'σ=2px · render'))
        for j,(sigma,title) in enumerate(cols):
            axes[i,j].imshow(images[(name,sigma)]); axes[i,j].set_title(f'{name} · {title}'); axes[i,j].axis('off')
    fig.savefig(ROOT/'assets/mask-edge-blur-temporal-render-sheet.png',dpi=145)
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),constrained_layout=True)
    for name in cases:
        selected=[r for r in rows if r['maskName']==name]
        axes[0].plot(SIGMAS,[r['temporalIncrementResidualPx']['p95'] for r in selected],marker='o',label=name)
        axes[1].plot(SIGMAS,[r['effectSupportPercentDuringMotion']['mean'] for r in selected],marker='o',label=name)
        axes[2].plot(SIGMAS,[r['activeTileCountsDuringMotion']['16']['mean'] for r in selected],marker='o',label=name)
    for ax,title,ylabel in zip(axes,('Temporal increment residual p95','1-code heat support','16px active tiles'),('Pixels','Screen area (%)','Tile groups')):
        ax.set_title(title); ax.set_xlabel('Gaussian sigma (px)'); ax.set_ylabel(ylabel); ax.grid(alpha=.25)
    axes[0].legend(frameon=False)
    fig.savefig(ROOT/'assets/mask-edge-blur-temporal-study.png',dpi=155)
    report={'study':'moving-mask-gaussian-prefilter-temporal','resolution':[W,H],
      'maskCases':list(cases),'gaussianSigmaPixels':list(SIGMAS),'tileEdgesPixels':list(TILES),
      'fps':FPS,'durationSeconds':DURATION,'motionVelocityPixelsPerSecond':[VX,VY],
      'renderConditions':{'strengthPixels':STRENGTH,'noiseScalePixels':SCALE,'depthWeight':.65,'lensMix':.5},
      'blur':'Gaussian filter generated once per static mask with float32, nearest boundary, truncate=3 sigma; the blurred mask is then translated bilinearly each frame.',
      'metrics':'Framewise displacement difference compares blurred and unblurred candidate on union support. Temporal increment residual compares candidate displacement increments between adjacent frames, again blurred minus unblurred. This is numerical temporal change, not a perceptual flicker score.',
      'results':rows,'limits':['One background/depth map and three diagnostic masks; CPU float32 only.','Static preblur cost and mask update/build cadence are excluded; dynamic masks need their convolution included.','Support uses 1-code threshold for heat/tile planning; image displacement evaluation uses all nonzero mask/gradient values.','No GPU texture filtering, timestamp, or perceptual video evaluation.']}
    (ROOT/'assets/mask-edge-blur-temporal-study.json').write_text(json.dumps(report,indent=2)+'\n')
    for r in rows:
        print(r['maskName'],r['gaussianSigmaPixels'],'disp p95',round(r['framewiseDisplacementDifferencePx']['p95'],4),
          'temporal p95',round(r['temporalIncrementResidualPx']['p95'],4),
          'image MAE',round(r['midpointImageDifferenceVsUnblurred']['maeRgbCode'],4),
          'effect support mean%',round(r['effectSupportPercentDuringMotion']['mean'],2),'tile16 mean/max',round(r['activeTileCountsDuringMotion']['16']['mean'],1),r['activeTileCountsDuringMotion']['16']['max'])

if __name__=='__main__': main()
