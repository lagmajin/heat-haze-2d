#!/usr/bin/env python3
"""Compare thermal temperature encodings before refractive-index gradients."""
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
AMBIENT=300.0
MAX_RISE=80.0
REFRACTIVITY=2.77e-4
FOCAL=1200.0
PX_WORLD=8.0/FOCAL

def temp_rise_field():
    x=(np.arange(W,dtype=np.float32)-W*.5)*PX_WORLD
    y=(430-np.arange(H,dtype=np.float32))*PX_WORLD
    xx,yy=np.meshgrid(x,y)
    t=np.clip(yy/.08,0,1)
    ramp=t*t*(3-2*t)
    return (MAX_RISE*np.exp(-.5*(xx/.20)**2)*ramp*np.exp(-np.maximum(yy,0)/.8)).astype(np.float32)

def central(a):
    gx=np.empty_like(a); gy=np.empty_like(a)
    gx[:,1:-1]=(a[:,2:]-a[:,:-2])*.5; gx[:,0]=a[:,1]-a[:,0]; gx[:,-1]=a[:,-1]-a[:,-2]
    gy[1:-1]=(a[2:]-a[:-2])*.5; gy[0]=a[1]-a[0]; gy[-1]=a[-1]-a[-2]
    return gx,gy

def displacement(temp):
    n=1+REFRACTIVITY*AMBIENT/temp
    gx,gy=central(n)
    scale=FOCAL*(1-8/80)/PX_WORLD
    return gx*scale,-gy*scale

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    rise=temp_rise_field(); true_temp=AMBIENT+rise
    encoded={
      'fp32_absolute_K':true_temp,
      'fp16_absolute_K':true_temp.astype(np.float16).astype(np.float32),
      'fp16_normalized_rise':(rise/MAX_RISE).astype(np.float16).astype(np.float32)*MAX_RISE+AMBIENT,
      'r8_unorm_normalized_rise':(np.rint(rise/MAX_RISE*255).astype(np.uint8).astype(np.float32)/255)*MAX_RISE+AMBIENT,
      'r16_unorm_normalized_rise':(np.rint(rise/MAX_RISE*65535).astype(np.uint16).astype(np.float32)/65535)*MAX_RISE+AMBIENT}
    ref_dx,ref_dy=displacement(true_temp)
    ref_image=render.image_sample_linear(bg,ref_dx,ref_dy)
    support=rise>.01*MAX_RISE
    rows=[]; errors={}; images={}
    for name,temp in encoded.items():
      dx,dy=displacement(temp)
      err=np.hypot(dx-ref_dx,dy-ref_dy)[support]
      image=render.image_sample_linear(bg,dx,dy)
      qtemp=(temp-AMBIENT)
      rows.append({'encoding':name,
        'bytesPerPixel':{'fp32_absolute_K':4,'fp16_absolute_K':2,'fp16_normalized_rise':2,'r8_unorm_normalized_rise':1,'r16_unorm_normalized_rise':2}[name],
        'temperatureStepAt300K':{'fp32_absolute_K':0,'fp16_absolute_K':.25,'fp16_normalized_rise':MAX_RISE/2048,'r8_unorm_normalized_rise':MAX_RISE/255,'r16_unorm_normalized_rise':MAX_RISE/65535}[name],
        'displacementErrorPx':{'mean':float(err.mean()),'p95':float(np.percentile(err,95)),'p99':float(np.percentile(err,99)),'max':float(err.max())},
        'temperatureErrorK':{'max':float(np.max(np.abs(temp-true_temp))),'rmse':float(np.sqrt(np.mean((temp-true_temp)**2)))},
        'imageDifferenceVsFp32':metrics(ref_image,image)})
      errors[name]=np.hypot(dx-ref_dx,dy-ref_dy); images[name]=image
    report={'study':'thermal-temperature-storage-precision','resolution':[W,H],
      'temperatureEncoding':'Store absolute Kelvin, or store normalized deltaT/MAX_RISE and reconstruct Kelvin before n(T).',
      'model':'n-1=2.77e-4*300/T, central-difference gradient in screen pixels, thin-screen projection with layer/background depths 8m/80m.',
      'rangeK':[AMBIENT,AMBIENT+MAX_RISE],'activeSupport':'deltaT > 1% of max rise',
      'results':rows,'limitations':['Synthetic smooth field and one background; no temporal stability or measured GPU timing.','R8/R16 normalized values use ideal UNORM rounding; actual texture format/filter behavior is not measured.','Temperature step is an encoding scale at 300K, not a universal error bound across all values.']}
    (ROOT/'assets/thermal-temperature-storage-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    names=list(encoded)
    axes[0].bar(names,[next(r['displacementErrorPx']['p95'] for r in rows if r['encoding']==n) for n in names])
    axes[0].tick_params(axis='x',rotation=28);axes[0].set_ylabel('Active support displacement error p95 (px)');axes[0].set_title('Encoding precision')
    axes[1].bar(names,[next(r['bytesPerPixel'] for r in rows if r['encoding']==n) for n in names],color='#b77842')
    axes[1].tick_params(axis='x',rotation=28);axes[1].set_ylabel('Bytes per temperature pixel');axes[1].set_title('Nominal texture storage')
    fig.savefig(ROOT/'assets/thermal-temperature-storage-study.png',dpi=160)
    fig,axes=plt.subplots(1,len(names),figsize=(15,4),constrained_layout=True)
    for ax,name in zip(axes,names):
      ax.imshow(errors[name],cmap='magma',vmin=0,vmax=max(.01,max(v.max() for v in errors.values())))
      ax.set_title(name.replace('_','\n'));ax.axis('off')
    fig.savefig(ROOT/'assets/thermal-temperature-storage-error.png',dpi=150)
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
