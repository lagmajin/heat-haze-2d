#!/usr/bin/env python3
"""Measure subpixel moving-mask error for reduced-resolution heat/gradient textures."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mask_morphology_tile_study as morph
import output_roi_safety_study as roi
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import resize_linear, gradient, metrics

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
FACTORS=(1,2,4,8)
FPS,DURATION=60,0.5
STRENGTH,SCALE=8.0,28.0
VX,VY=18.0,5.0 # output pixels/sec, deliberately subpixel per frame

def translate(field,dx,dy):
    h,w=field.shape[:2]
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    # destination pixel samples the source at the inverse translation.
    return render.sample_bilinear(field,np.arange(w,dtype=np.float32)-dx,np.arange(h,dtype=np.float32)-dy)

def stats(values):
    a=np.asarray(values,dtype=np.float64)
    return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'max':float(a.max())}

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    depth_scale=1-.65*(1-(.34+.66*depth))
    morph.WIDTH,morph.HEIGHT=W,H
    masks=morph.morphology_masks()
    cases={'road':masks['road'],'thin_waves':masks['thin_waves'],'dispersed_dots':masks['dispersed_dots']}
    times=np.arange(round(DURATION*FPS)+1,dtype=np.float32)/FPS
    results=[]; image_cases={}
    for name,base8 in cases.items():
      base=base8.astype(np.float32)/255
      base_gx,base_gy=gradient(base)
      low_cache={}
      for factor in FACTORS:
        lw,lh=W//factor,H//factor
        low_cache[factor]={
          'heat':resize_linear(base,lw,lh),
          'gx':resize_linear(base_gx,lw,lh),
          'gy':resize_linear(base_gy,lw,lh)}
      previous={f:{m:None for m in ('derive_after_motion','derive_before_reduce')} for f in FACTORS}
      metric_lists={(f,m):{'frame_error_p95':[],'frame_error_max':[],'frame_error_mean':[],
                            'temporal_error_p95':[],'temporal_error_max':[],'temporal_error_mean':[]}
                    for f in FACTORS[1:] for m in ('derive_after_motion','derive_before_reduce')}
      for frame,t in enumerate(times):
        ox,oy=VX*float(t),VY*float(t)
        ref_heat=translate(base,ox,oy)
        rgx,rgy=gradient(ref_heat)
        ref_dx,ref_dy=roi.displacements(ref_heat,depth_scale,rgx,rgy,STRENGTH,SCALE,float(t))
        ref_support=(ref_heat>0)|(rgx!=0)|(rgy!=0)
        if frame==round(DURATION*FPS/2):
          image_cases[(name,1,'reference')]=render.image_sample_linear(bg,ref_dx,ref_dy)
        for factor in FACTORS[1:]:
          low=low_cache[factor]
          ldx,ldy=ox/factor,oy/factor
          low_heat_moving=translate(low['heat'],ldx,ldy)
          heat_recon=resize_linear(low_heat_moving,W,H)
          agx,agy=gradient(low_heat_moving,spacing=float(factor))
          agx=resize_linear(agx,W,H); agy=resize_linear(agy,W,H)
          bgx=resize_linear(translate(low['gx'],ldx,ldy),W,H)
          bgy=resize_linear(translate(low['gy'],ldx,ldy),W,H)
          for method,(gx,gy) in (('derive_after_motion',(agx,agy)),('derive_before_reduce',(bgx,bgy))):
            dx,dy=roi.displacements(heat_recon,depth_scale,gx,gy,STRENGTH,SCALE,float(t))
            err=np.hypot(dx-ref_dx,dy-ref_dy)[ref_support]
            slot=metric_lists[(factor,method)]
            slot['frame_error_p95'].append(float(np.percentile(err,95)))
            slot['frame_error_max'].append(float(err.max()))
            slot['frame_error_mean'].append(float(err.mean()))
            prior=previous[factor][method]
            if prior is not None:
              prdx,prdy,psupport,pdx,pdy=prior
              active=ref_support|psupport
              temporal=np.hypot((dx-pdx)-(ref_dx-prdx),(dy-pdy)-(ref_dy-prdy))[active]
              slot['temporal_error_p95'].append(float(np.percentile(temporal,95)))
              slot['temporal_error_max'].append(float(temporal.max()))
              slot['temporal_error_mean'].append(float(temporal.mean()))
            previous[factor][method]=(ref_dx.copy(),ref_dy.copy(),ref_support.copy(),dx.copy(),dy.copy())
            if frame==round(DURATION*FPS/2):
              image_cases[(name,factor,method)]=render.image_sample_linear(bg,dx,dy)
      for factor in FACTORS[1:]:
        for method in ('derive_after_motion','derive_before_reduce'):
          slot=metric_lists[(factor,method)]
          results.append({'maskName':name,'factor':factor,'method':method,
            'frames':len(times),'fps':FPS,'durationSeconds':DURATION,
            'translationVelocityPixelsPerSecond':[VX,VY],
            'perFrameTranslationPixels':[VX/FPS,VY/FPS],
            'strengthPixels':STRENGTH,'noiseScalePixels':SCALE,
            'framewiseDisplacementErrorPx':{k:stats(v) for k,v in (
              ('perFrameP95',slot['frame_error_p95']),('perFrameMax',slot['frame_error_max']),('perFrameMean',slot['frame_error_mean']))},
            'temporalIncrementErrorPx':{k:stats(v) for k,v in (
              ('perFrameP95',slot['temporal_error_p95']),('perFrameMax',slot['temporal_error_max']),('perFrameMean',slot['temporal_error_mean']))}})
    for row in results:
      ref_image=image_cases[(row['maskName'],1,'reference')]
      candidate_image=image_cases[(row['maskName'],row['factor'],row['method'])]
      row['midpointImageDifferenceVsFullResolution']=metrics(ref_image,candidate_image)
    # Fixed-time parity image sheet complements the all-frame displacement residual.
    fig,axes=plt.subplots(3,6,figsize=(18,8),constrained_layout=True)
    for i,name in enumerate(cases):
      for j,(factor,method) in enumerate(((1,'reference'),(2,'derive_after_motion'),(4,'derive_after_motion'),(8,'derive_after_motion'),(4,'derive_before_reduce'),(8,'derive_before_reduce'))):
        axes[i,j].imshow(image_cases[(name,factor,method)])
        title='full-res reference' if factor==1 else f'1/{factor} · {"derive after" if method=="derive_after_motion" else "derive before"}'
        axes[i,j].set_title(title); axes[i,j].axis('off')
    fig.savefig(ROOT/'assets/moving-mask-temporal-render-comparison.png',dpi=145)
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
    for ax,key,title in ((axes[0],'framewiseDisplacementErrorPx','Per-frame displacement error p95'),(axes[1],'temporalIncrementErrorPx','Frame-increment residual p95')):
      for name in cases:
        for method,style in (('derive_after_motion','o-'),('derive_before_reduce','s--')):
          rows=[r for r in results if r['maskName']==name and r['method']==method]
          ax.plot([r['factor'] for r in rows],[r[key]['perFrameP95']['p95'] for r in rows],style,label=f'{name} · {method}')
      ax.set_xscale('log',base=2); ax.set_xticks(FACTORS[1:],labels=[str(x) for x in FACTORS[1:]])
      ax.set_xlabel('Resolution reduction factor'); ax.set_ylabel('Pixels'); ax.set_title(title); ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.savefig(ROOT/'assets/moving-mask-temporal-resolution-study.png',dpi=155)
    report={'study':'moving-heat-mask-temporal-resolution','resolution':[W,H],
      'maskCases':list(cases),'factors':list(FACTORS),'fps':FPS,'durationSeconds':DURATION,
      'motionModel':'Translate each static mask at constant subpixel velocity in output-pixel coordinates using clamp bilinear sampling; reduced texture receives translation divided by reduction factor.',
      'velocityPixelsPerSecond':[VX,VY], 'frames':len(times),
      'renderConditions':{'strengthPixels':STRENGTH,'noiseScalePixels':SCALE,'depthWeight':.65,'lensMix':.5},
      'methods':{'derive_after_motion':'Downsample base heat mask; translate in reduced texture coordinates per frame; derive central-difference gradient on each moving reduced mask and divide by reduction factor; reconstruct heat and gradient.',
       'derive_before_reduce':'Derive full-resolution base gradient; downsample heat and gradient separately; translate both reduced fields per frame; reconstruct.'},
      'results':results,
      'limits':['CPU float32 model with one road background/depth map and three diagnostic heat masks.','All 31 frame displacements are compared; final RGB comparison is a representative midpoint frame, not a perceptual temporal score.','Reduced mask is not quantized to R8 after resizing. Actual texture format/filter/mipmap behavior may change the result.','No GPU timestamp, temporal perception test, or shader execution measured.']}
    (ROOT/'assets/moving-mask-temporal-resolution-study.json').write_text(json.dumps(report,indent=2)+'\n')
    for r in results: print(r['maskName'],r['factor'],r['method'],'err p95',round(r['framewiseDisplacementErrorPx']['perFrameP95']['p95'],4),'temporal p95',round(r['temporalIncrementErrorPx']['perFrameP95']['p95'],5),'temporal max',round(r['temporalIncrementErrorPx']['perFrameMax']['max'],4),'mid RGB MAE',round(r['midpointImageDifferenceVsFullResolution']['maeRgbCode'],4))

if __name__=='__main__': main()
