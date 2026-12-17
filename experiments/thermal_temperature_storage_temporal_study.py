#!/usr/bin/env python3
"""Measure temporal displacement errors from quantized moving temperature fields."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import metrics

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
AMBIENT=300.0; MAX_RISE=80.0; REFRACTIVITY=2.77e-4
FOCAL=1200.0; PX_WORLD=8.0/FOCAL
FPS=60; FRAMES=31; SPEED_PX_S=18.0
ENCODINGS=('fp16_absolute_K','fp16_normalized_rise','r8_unorm_normalized_rise','r16_unorm_normalized_rise')

def field(frame):
    shift=frame*FPS**-1*SPEED_PX_S
    x=(np.arange(W,dtype=np.float32)-W*.5-shift)*PX_WORLD
    y=(430-np.arange(H,dtype=np.float32))*PX_WORLD
    xx,yy=np.meshgrid(x,y)
    t=np.clip(yy/.08,0,1); ramp=t*t*(3-2*t)
    rise=(MAX_RISE*np.exp(-.5*(xx/.20)**2)*ramp*np.exp(-np.maximum(yy,0)/.8)).astype(np.float32)
    return rise

def encode(rise,name):
    if name=='fp16_absolute_K': return (AMBIENT+rise).astype(np.float16).astype(np.float32)
    if name=='fp16_normalized_rise': return (rise/MAX_RISE).astype(np.float16).astype(np.float32)*MAX_RISE+AMBIENT
    if name=='r8_unorm_normalized_rise': return np.rint(rise/MAX_RISE*255).astype(np.uint8).astype(np.float32)/255*MAX_RISE+AMBIENT
    if name=='r16_unorm_normalized_rise': return np.rint(rise/MAX_RISE*65535).astype(np.uint16).astype(np.float32)/65535*MAX_RISE+AMBIENT
    return AMBIENT+rise

def displacement(temp):
    n=1+REFRACTIVITY*AMBIENT/temp
    gx=np.empty_like(n); gy=np.empty_like(n)
    gx[:,1:-1]=(n[:,2:]-n[:,:-2])*.5;gx[:,0]=n[:,1]-n[:,0];gx[:,-1]=n[:,-1]-n[:,-2]
    gy[1:-1]=(n[2:]-n[:-2])*.5;gy[0]=n[1]-n[0];gy[-1]=n[-1]-n[-2]
    scale=FOCAL*.9/PX_WORLD
    return gx*scale,-gy*scale

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    tracks={k:{'dx':[],'dy':[],'images':[]} for k in ('fp32_reference',)+ENCODINGS}
    supports=[]
    for frame in range(FRAMES):
        rise=field(frame);supports.append(rise>.01*MAX_RISE)
        for name in tracks:
            temp=encode(rise,name)
            dx,dy=displacement(temp)
            tracks[name]['dx'].append(dx);tracks[name]['dy'].append(dy)
            if frame==15: tracks[name]['images']=render.image_sample_linear(bg,dx,dy)
    ref=tracks['fp32_reference']; rows=[]
    for name in ENCODINGS:
        abs_errors=[];increment_errors=[]; image_metrics=[]
        for i in range(FRAMES):
            e=np.hypot(tracks[name]['dx'][i]-ref['dx'][i],tracks[name]['dy'][i]-ref['dy'][i])
            abs_errors.append(e[supports[i]])
            image=render.image_sample_linear(bg,tracks[name]['dx'][i],tracks[name]['dy'][i])
            ref_image=render.image_sample_linear(bg,ref['dx'][i],ref['dy'][i])
            image_metrics.append(metrics(ref_image,image))
            if i:
                cdx=tracks[name]['dx'][i]-tracks[name]['dx'][i-1]
                cdy=tracks[name]['dy'][i]-tracks[name]['dy'][i-1]
                rdx=ref['dx'][i]-ref['dx'][i-1];rdy=ref['dy'][i]-ref['dy'][i-1]
                increment_errors.append(np.hypot(cdx-rdx,cdy-rdy)[supports[i]|supports[i-1]])
        abs_cat=np.concatenate(abs_errors); inc_cat=np.concatenate(increment_errors)
        rows.append({'encoding':name,'frameCount':FRAMES,'motionPixelsPerFrame':SPEED_PX_S/FPS,
          'displacementErrorPx':{'mean':float(abs_cat.mean()),'p95':float(np.percentile(abs_cat,95)),'p99':float(np.percentile(abs_cat,99)),'max':float(abs_cat.max())},
          'temporalIncrementResidualPx':{'mean':float(inc_cat.mean()),'p95':float(np.percentile(inc_cat,95)),'p99':float(np.percentile(inc_cat,99)),'max':float(inc_cat.max())},
          'midFrameImageDifferenceVsFp32':image_metrics[15],
          'frameImageMaeCodeP95':float(np.percentile([m['maeRgbCode'] for m in image_metrics],95)),
          'frameImageMaxDifferenceP95':float(np.percentile([m['maxRgbDifference'] for m in image_metrics],95))})
    report={'study':'thermal-temperature-storage-temporal-error','resolution':[W,H],
      'motion':{'fps':FPS,'frames':FRAMES,'speedPixelsPerSecond':SPEED_PX_S,'pixelsPerFrame':SPEED_PX_S/FPS},
      'temperatureRangeK':[AMBIENT,AMBIENT+MAX_RISE],'activeSupport':'deltaT > 1% max rise; union of neighboring-frame supports for increment error',
      'results':rows,'limitations':['Synthetic smooth plume translating at constant subpixel speed; no evolving turbulence or subjective flicker test.','All results are CPU float32 math after idealized quantization; sampler filtering, texture hardware, GPU time are not measured.','Temporal increment residual is difference from FP32 reference motion, not absolute perceived flicker.']}
    (ROOT/'assets/thermal-temperature-storage-temporal-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    names=[r['encoding'] for r in rows]
    axes[0].bar(names,[r['displacementErrorPx']['p95'] for r in rows]);axes[0].tick_params(axis='x',rotation=26);axes[0].set_ylabel('Displacement error p95 (px)');axes[0].set_title('Absolute field error')
    axes[1].bar(names,[r['temporalIncrementResidualPx']['p99'] for r in rows],color='#b36c39');axes[1].tick_params(axis='x',rotation=26);axes[1].set_ylabel('Temporal increment residual p99 (px)');axes[1].set_title('Frame-to-frame error')
    fig.savefig(ROOT/'assets/thermal-temperature-storage-temporal-study.png',dpi=160)
    sheet=np.concatenate([tracks[k]['images'] for k in ('fp32_reference',)+ENCODINGS],axis=1)
    Image.fromarray(sheet.astype(np.uint8),'RGB').save(ROOT/'assets/thermal-temperature-storage-temporal-render.png')
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
