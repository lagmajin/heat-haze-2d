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
STORAGES=('float32','r8_unorm')
METHODS=('derive_after_motion','derive_before_reduce')
FPS,DURATION=60,0.5
STRENGTH,SCALE=8.0,28.0
VX,VY=18.0,5.0

def translate(field,dx,dy):
    h,w=field.shape[:2]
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
    results=[]; images={}
    for name,base8 in cases.items():
        base=base8.astype(np.float32)/255
        base_gx,base_gy=gradient(base)
        low_cache={}
        for factor in FACTORS[1:]:
            lw,lh=W//factor,H//factor
            low_heat=resize_linear(base,lw,lh)
            low_cache[factor]={
                'heat':{'float32':low_heat,'r8_unorm':np.rint(low_heat*255).astype(np.uint8).astype(np.float32)/255},
                'gx':resize_linear(base_gx,lw,lh),'gy':resize_linear(base_gy,lw,lh)}
        previous={(f,m,q):None for f in FACTORS[1:] for m in METHODS for q in STORAGES}
        accum={(f,m,q):{'frame_p95':[],'frame_max':[],'frame_mean':[],
                        'temporal_p95':[],'temporal_max':[],'temporal_mean':[]}
               for f in FACTORS[1:] for m in METHODS for q in STORAGES}
        middle=round(DURATION*FPS/2)
        for frame,t in enumerate(times):
            ox,oy=VX*float(t),VY*float(t)
            ref_heat=translate(base,ox,oy)
            rgx,rgy=gradient(ref_heat)
            ref_dx,ref_dy=roi.displacements(ref_heat,depth_scale,rgx,rgy,STRENGTH,SCALE,float(t))
            ref_support=(ref_heat>0)|(rgx!=0)|(rgy!=0)
            if frame==middle:
                images[(name,1,'reference','float32')]=render.image_sample_linear(bg,ref_dx,ref_dy)
            for factor in FACTORS[1:]:
                low=low_cache[factor]; ldx,ldy=ox/factor,oy/factor
                for storage in STORAGES:
                    moving_heat=translate(low['heat'][storage],ldx,ldy)
                    heat_recon=resize_linear(moving_heat,W,H)
                    agx,agy=gradient(moving_heat,spacing=float(factor))
                    agx=resize_linear(agx,W,H); agy=resize_linear(agy,W,H)
                    bgx=resize_linear(translate(low['gx'],ldx,ldy),W,H)
                    bgy=resize_linear(translate(low['gy'],ldx,ldy),W,H)
                    for method,(gx,gy) in (('derive_after_motion',(agx,agy)),('derive_before_reduce',(bgx,bgy))):
                        dx,dy=roi.displacements(heat_recon,depth_scale,gx,gy,STRENGTH,SCALE,float(t))
                        err=np.hypot(dx-ref_dx,dy-ref_dy)[ref_support]
                        slot=accum[(factor,method,storage)]
                        slot['frame_p95'].append(float(np.percentile(err,95)))
                        slot['frame_max'].append(float(err.max()))
                        slot['frame_mean'].append(float(err.mean()))
                        key=(factor,method,storage); prior=previous[key]
                        if prior is not None:
                            prdx,prdy,psupport,pdx,pdy=prior
                            active=ref_support|psupport
                            temporal=np.hypot((dx-pdx)-(ref_dx-prdx),(dy-pdy)-(ref_dy-prdy))[active]
                            slot['temporal_p95'].append(float(np.percentile(temporal,95)))
                            slot['temporal_max'].append(float(temporal.max()))
                            slot['temporal_mean'].append(float(temporal.mean()))
                        previous[key]=(ref_dx.copy(),ref_dy.copy(),ref_support.copy(),dx.copy(),dy.copy())
                        if frame==middle:
                            images[(name,factor,method,storage)]=render.image_sample_linear(bg,dx,dy)
        for factor in FACTORS[1:]:
            for method in METHODS:
                for storage in STORAGES:
                    slot=accum[(factor,method,storage)]
                    results.append({'maskName':name,'factor':factor,'method':method,'heatStorage':storage,
                        'frames':len(times),'fps':FPS,'durationSeconds':DURATION,
                        'translationVelocityPixelsPerSecond':[VX,VY],
                        'perFrameTranslationPixels':[VX/FPS,VY/FPS],
                        'strengthPixels':STRENGTH,'noiseScalePixels':SCALE,
                        'framewiseDisplacementErrorPx':{k:stats(v) for k,v in (
                            ('perFrameP95',slot['frame_p95']),('perFrameMax',slot['frame_max']),('perFrameMean',slot['frame_mean']))},
                        'temporalIncrementErrorPx':{k:stats(v) for k,v in (
                            ('perFrameP95',slot['temporal_p95']),('perFrameMax',slot['temporal_max']),('perFrameMean',slot['temporal_mean']))}})
    for row in results:
        ref=images[(row['maskName'],1,'reference','float32')]
        candidate=images[(row['maskName'],row['factor'],row['method'],row['heatStorage'])]
        row['midpointImageDifferenceVsFullResolution']=metrics(ref,candidate)
    fig,axes=plt.subplots(3,6,figsize=(18,8),constrained_layout=True)
    for i,name in enumerate(cases):
        columns=((1,'reference','float32'),(2,'derive_after_motion','float32'),(4,'derive_after_motion','float32'),
                 (8,'derive_after_motion','float32'),(4,'derive_before_reduce','float32'),(8,'derive_before_reduce','float32'))
        for j,(factor,method,storage) in enumerate(columns):
            axes[i,j].imshow(images[(name,factor,method,storage)])
            title='full-res reference' if factor==1 else f'1/{factor} · {"derive after" if method==METHODS[0] else "derive before"}'
            axes[i,j].set_title(title); axes[i,j].axis('off')
    fig.savefig(ROOT/'assets/moving-mask-temporal-render-comparison.png',dpi=145)
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
    for ax,key,title in ((axes[0],'framewiseDisplacementErrorPx','Per-frame displacement error p95'),
                         (axes[1],'temporalIncrementErrorPx','Frame-increment residual p95')):
        for name in cases:
            for method,style in (('derive_after_motion','o-'),('derive_before_reduce','s--')):
                rows=[r for r in results if r['maskName']==name and r['method']==method and r['heatStorage']=='float32']
                ax.plot([r['factor'] for r in rows],[r[key]['perFrameP95']['p95'] for r in rows],style,label=f'{name} · {method}')
        ax.set_xscale('log',base=2); ax.set_xticks(FACTORS[1:],labels=[str(x) for x in FACTORS[1:]])
        ax.set_xlabel('Resolution reduction factor'); ax.set_ylabel('Pixels'); ax.set_title(title); ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.savefig(ROOT/'assets/moving-mask-temporal-resolution-study.png',dpi=155)
    quant_deltas=[]
    for name in cases:
        for factor in FACTORS[1:]:
            for method in METHODS:
                f32=next(r for r in results if r['maskName']==name and r['factor']==factor and r['method']==method and r['heatStorage']=='float32')
                r8=next(r for r in results if r['maskName']==name and r['factor']==factor and r['method']==method and r['heatStorage']=='r8_unorm')
                quant_deltas.append({'maskName':name,'factor':factor,'method':method,
                  'framewiseDisplacementP95DeltaPx':r8['framewiseDisplacementErrorPx']['perFrameP95']['p95']-f32['framewiseDisplacementErrorPx']['perFrameP95']['p95'],
                  'temporalIncrementP95DeltaPx':r8['temporalIncrementErrorPx']['perFrameP95']['p95']-f32['temporalIncrementErrorPx']['perFrameP95']['p95'],
                  'midpointImageMaeDeltaCode':r8['midpointImageDifferenceVsFullResolution']['maeRgbCode']-f32['midpointImageDifferenceVsFullResolution']['maeRgbCode']})
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharex=True,constrained_layout=True)
    for ax,key,title in ((axes[0],'framewiseDisplacementP95DeltaPx','R8 − float heat · displacement p95'),
                         (axes[1],'temporalIncrementP95DeltaPx','R8 − float heat · temporal residual p95')):
        for name in cases:
            for method,marker in (('derive_after_motion','o'),('derive_before_reduce','s')):
                selected=[r for r in quant_deltas if r['maskName']==name and r['method']==method]
                ax.plot([r['factor'] for r in selected],[r[key] for r in selected],marker=marker,label=f'{name} · {method}')
        ax.axhline(0,color='black',linestyle='--',linewidth=1)
        ax.set_xscale('log',base=2); ax.set_xticks(FACTORS[1:],labels=[str(x) for x in FACTORS[1:]])
        ax.set_xlabel('Resolution reduction factor'); ax.set_ylabel('R8 increment (px)'); ax.set_title(title); ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.savefig(ROOT/'assets/moving-mask-r8-quantization-study.png',dpi=155)
    report={'study':'moving-heat-mask-temporal-resolution','resolution':[W,H],
        'maskCases':list(cases),'factors':list(FACTORS),'heatStorageVariants':['float32','r8_unorm_round_to_nearest'],
        'fps':FPS,'durationSeconds':DURATION,
        'motionModel':'Translate each static mask at constant subpixel velocity in output-pixel coordinates using clamp bilinear sampling; reduced texture receives translation divided by reduction factor.',
        'velocityPixelsPerSecond':[VX,VY],'frames':len(times),
        'renderConditions':{'strengthPixels':STRENGTH,'noiseScalePixels':SCALE,'depthWeight':.65,'lensMix':.5},
        'methods':{'derive_after_motion':'Downsample base heat mask; translate in reduced texture coordinates per frame; derive central-difference gradient on each moving reduced mask and divide by reduction factor; reconstruct heat and gradient.',
          'derive_before_reduce':'Derive full-resolution base gradient; downsample heat and gradient separately; translate both reduced fields per frame; reconstruct.'},
        'quantizationNotes':'R8 UNORM variant rounds the reduced base heat texture to nearest 8-bit code once; subsequent subpixel translation and filtering are float32 bilinear, matching filtered texture samples rather than per-frame re-quantization.',
        'results':results,'r8QuantizationPairedDeltas':quant_deltas,
        'limits':['CPU float32 model with one road background/depth map and three diagnostic heat masks.',
          'All 31 frame displacements are compared; RGB comparison is a representative midpoint frame, not a perceptual temporal score. Temporal residual compares candidate and reference frame-to-frame displacement increments on the union of reference support.',
          'R8 is tested only for the reduced heat texture; gradient remains float32. Hardware texture format/filter/mipmap behavior may differ.',
          'No GPU timestamp, temporal perception test, or shader execution measured.']}
    (ROOT/'assets/moving-mask-temporal-resolution-study.json').write_text(json.dumps(report,indent=2)+'\n')
    for r in results:
        if r['method']=='derive_after_motion':
            print(r['maskName'],r['factor'],r['heatStorage'],
              'err p95',round(r['framewiseDisplacementErrorPx']['perFrameP95']['p95'],4),
              'temporal p95',round(r['temporalIncrementErrorPx']['perFrameP95']['p95'],5),
              'mid RGB MAE',round(r['midpointImageDifferenceVsFullResolution']['maeRgbCode'],4))

if __name__=='__main__': main()
