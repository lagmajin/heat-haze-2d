#!/usr/bin/env python3
"""Render heat haze across depth attenuation weights and depth sources."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = (0.0, 0.35, 0.65, 1.0)
STRENGTH, SCALE, TIME, LENS_MIX = 18.0, 28.0, 1.2, 0.5


def main():
    bg = np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'), dtype=np.uint8)
    heat = np.asarray(Image.open(ROOT/'assets/sample-road-heat-mask.png').convert('L'), dtype=np.float32)/255
    depth = np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'), dtype=np.float32)/255
    h,w = heat.shape
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    gx=np.zeros_like(heat); gy=np.zeros_like(heat)
    gx[:,1:-1]=(heat[:,2:]-heat[:,:-2])*.5; gx[:,0]=(heat[:,1]-heat[:,0])*.5; gx[:,-1]=(heat[:,-1]-heat[:,-2])*.5
    gy[1:-1]=(heat[2:]-heat[:-2])*.5; gy[0]=heat[1]-heat[0]; gy[-1]=heat[-1]-heat[-2]
    support=(heat>0)|(gx!=0)|(gy!=0)
    # Request unmasked noise so each candidate applies its depth-weighted heat mask exactly once.
    base_nx,base_ny=render.noise_field(xx,yy,heat,np.ones_like(heat),SCALE,TIME)
    cases={}; rows=[]
    ref_dx=STRENGTH*((1-LENS_MIX)*np.clip(base_nx*heat,-1,1)+LENS_MIX*gx)
    ref_dy=STRENGTH*((1-LENS_MIX)*np.clip(base_ny*heat,-1,1)+LENS_MIX*gy)
    ref_active_count=int((support & (np.hypot(ref_dx,ref_dy)>0)).sum())
    for source,dep in [('depth_map',depth),('screen_y_fallback',np.clip((yy-260)/280,0,1))]:
        for weight in WEIGHTS:
            dscale=1-weight*(1-(.34+.66*dep))
            mask=heat*dscale
            dxg,dyg=gx*dscale,gy*dscale
            length=np.hypot(dxg,dyg)
            amp=np.clip(length*36,0,1)
            lx=np.divide(dxg,length,out=np.zeros_like(dxg),where=length>1e-8)*amp
            ly=np.divide(dyg,length,out=np.zeros_like(dyg),where=length>1e-8)*amp
            nx=np.clip(base_nx*mask,-1,1); ny=np.clip(base_ny*mask,-1,1)
            dx=STRENGTH*((1-LENS_MIX)*nx+LENS_MIX*lx)
            dy=STRENGTH*((1-LENS_MIX)*ny+LENS_MIX*ly)
            image=render.image_sample_linear(bg,dx,dy)
            magnitude=np.hypot(dx,dy)
            active=support & (magnitude>0)
            cases[(source,weight)]=image
            rows.append({'depthSource':source,'depthWeight':weight,'strengthPixels':STRENGTH,
                'noiseScalePixels':SCALE,'fixedTimeSeconds':TIME,'lensMix':LENS_MIX,
                'heatSupportPixels':int(support.sum()),'displacedSupportPixels':int(active.sum()),
                'displacementMagnitudePx':{'meanOnSupport':float(magnitude[support].mean()),
                    'p95OnSupport':float(np.percentile(magnitude[support],95)),
                    'p99OnSupport':float(np.percentile(magnitude[support],99)),
                    'maxOnSupport':float(magnitude[support].max())},
                'maskDepthScaleRange':{'min':float(dscale[support].min()),'max':float(dscale[support].max())},
                'nominalActivePixelCostVsWeight0':float(active.sum()/max(1,ref_active_count))})
    # Compare each depth weight with unattenuated reference for the same source.
    for row in rows:
        ref=cases[(row['depthSource'],0.0)]; candidate=cases[(row['depthSource'],row['depthWeight'])]
        delta=np.abs(ref.astype(np.int16)-candidate.astype(np.int16))
        row['vsNoDepthAttenuation']={'changedPixels':int(np.any(delta!=0,axis=2).sum()),
            'changedPixelPercent':float(np.any(delta!=0,axis=2).mean()*100),
            'maeRgb':float(delta.mean()),'maxRgbDifference':int(delta.max())}
    report={'study':'depth-weight-heat-haze-render-sweep','resolution':{'width':w,'height':h},
        'weights':list(WEIGHTS),'inputs':{'background':'assets/sample-road-background.png','heatMask':'assets/sample-road-heat-mask.png','depthMap':'assets/sample-road-depth.png'},
        'method':'Keep same heat, noise, lens mix and strength; vary only depth attenuation source and weight. CPU float32 displacement model and linear-light image resampling.',
        'results':rows,'limits':['CPU image simulation only; no HLSL runtime or GPU timing.','Depth map is synthetic grayscale scene guidance, not measured geometry.','Active-pixel count is an algorithmic proxy; depth weight changes values but does not by itself remove shader invocations.']}
    (ROOT/'assets/depth-weight-render-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
    for r,source in enumerate(('depth_map','screen_y_fallback')):
        for c,weight in enumerate(WEIGHTS):
            axes[r,c].imshow(cases[(source,weight)]); axes[r,c].set_title(f'{source}, weight {weight:.0%}'); axes[r,c].axis('off')
    fig.savefig(ROOT/'assets/depth-weight-render-study.png',dpi=150)
    print(json.dumps([{k:r[k] for k in ('depthSource','depthWeight','displacementMagnitudePx','vsNoDepthAttenuation')} for r in rows],indent=2))

if __name__=='__main__': main()
