#!/usr/bin/env python3
"""Compare reconstruction filters for moving low-resolution thermal fields."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import metrics

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540; AMBIENT=300.; MAX_RISE=80.; NREF=2.77e-4
FPS=60; FRAMES=31; SPEED=18.; RATE_LIST=(.5,.25)
PX_WORLD=8/1200

def rise_field(xpx,ypx,shift):
    x=(xpx-W*.5-shift)*PX_WORLD
    y=(430-ypx)*PX_WORLD
    t=np.clip(y/.08,0,1); ramp=t*t*(3-2*t)
    return MAX_RISE*np.exp(-.5*(x/.20)**2)*ramp*np.exp(-np.maximum(y,0)/.8)

def temp_at_output(shift):
    x,y=np.meshgrid(np.arange(W),np.arange(H))
    return (AMBIENT+rise_field(x,y,shift)).astype(np.float32)

def refractive_gradient(temp,spacing_pixels=1.0):
    n=1+NREF*AMBIENT/temp
    gy,gx=np.gradient(n,spacing_pixels,spacing_pixels)
    scale=1200*.9/PX_WORLD
    return gx*scale,-gy*scale

def coords_for_lowres(rate):
    yy,xx=np.meshgrid(np.arange(H),np.arange(W),indexing='ij')
    return np.asarray([yy*rate+(rate-1)/2,xx*rate+(rate-1)/2])

def lowres_temp(rate,shift):
    lh=int(np.ceil(H*rate));lw=int(np.ceil(W*rate))
    y=(np.arange(lh)+.5)/rate-.5
    x=(np.arange(lw)+.5)/rate-.5
    xx,yy=np.meshgrid(x,y)
    return (AMBIENT+rise_field(xx,yy,shift)).astype(np.float32)

def reconstruct(a,coords,order):
    return map_coordinates(a,coords,order=order,mode='nearest',prefilter=(order>1)).astype(np.float32)

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    variants=['nearest_temperature_then_gradient','bilinear_temperature_then_gradient','bicubic_temperature_then_gradient','bilinear_gradient_reconstruction']
    records=[]; mid_images={}; per_variant={}
    for rate in RATE_LIST:
      coords=coords_for_lowres(rate)
      for variant in variants:
        ref_fields=[]; candidate_fields=[]; supports=[]; frame_mae=[]; mid_img=None
        temp_min=float('inf');temp_max=float('-inf')
        for f in range(FRAMES):
          shift=f*SPEED/FPS
          temp_ref=temp_at_output(shift)
          ref_dx,ref_dy=refractive_gradient(temp_ref)
          low=lowres_temp(rate,shift)
          if variant.endswith('temperature_then_gradient'):
            order={'nearest_temperature_then_gradient':0,'bilinear_temperature_then_gradient':1,'bicubic_temperature_then_gradient':3}[variant]
            temp=reconstruct(low,coords,order)
            temp_min=min(temp_min,float(temp.min()));temp_max=max(temp_max,float(temp.max()))
            dx,dy=refractive_gradient(temp)
          else:
            low_dx,low_dy=refractive_gradient(low,1/rate)
            dx=reconstruct(low_dx,coords,1);dy=reconstruct(low_dy,coords,1)
          ref_fields.append((ref_dx,ref_dy));candidate_fields.append((dx,dy))
          rise=temp_ref-AMBIENT;supports.append(rise>.01*MAX_RISE)
          image=render.image_sample_linear(bg,dx,dy)
          ref_image=render.image_sample_linear(bg,ref_dx,ref_dy)
          frame_mae.append(metrics(ref_image,image)['maeRgbCode'])
          if f==15:mid_img=image
        abs_all=[];inc_all=[]
        for f in range(FRAMES):
          dx,dy=candidate_fields[f];rx,ry=ref_fields[f]
          e=np.hypot(dx-rx,dy-ry);abs_all.append(e[supports[f]])
          if f:
            ddx=dx-candidate_fields[f-1][0];ddy=dy-candidate_fields[f-1][1]
            rdx=rx-ref_fields[f-1][0];rdy=ry-ref_fields[f-1][1]
            inc=np.hypot(ddx-rdx,ddy-rdy);inc_all.append(inc[supports[f]|supports[f-1]])
        abs_all=np.concatenate(abs_all);inc_all=np.concatenate(inc_all)
        rec={'fieldSamplesPerAxis':rate,'reconstruction':variant,'frameCount':FRAMES,
          'nominalFieldEvaluationRatio':rate**2,'temporalMotionPixelsPerFrame':SPEED/FPS,
          'displacementErrorPx':{'p95':float(np.percentile(abs_all,95)),'p99':float(np.percentile(abs_all,99)),'max':float(abs_all.max())},
          'temporalIncrementResidualPx':{'p95':float(np.percentile(inc_all,95)),'p99':float(np.percentile(inc_all,99)),'max':float(inc_all.max())},
          'frameImageMaeCodeP95':float(np.percentile(frame_mae,95)),
          'reconstructedTemperatureRangeK':[temp_min,temp_max] if np.isfinite(temp_min) else None}
        records.append(rec);mid_images[(rate,variant)]=mid_img
        per_variant[(rate,variant)]=rec
    report={'study':'thermal-low-resolution-thermal-field-sampler-temporal','resolution':[W,H],
      'model':'Smooth rising Gaussian thermal plume, translated 18px/s at 60fps; compare low-resolution reconstruction against full-resolution analytic field.',
      'ratesPerAxis':list(RATE_LIST),'samplers':{'nearest':0,'bilinear':1,'bicubic':3},
      'metrics':'Errors measured within union of frame thermal supports (deltaT > 1% max rise); temporal increment residual compares candidate frame displacement increments to full-resolution reference.',
      'results':records,'limitations':['CPU scipy interpolation does not emulate GPU sampler precision/filter implementation exactly.','Single synthetic background/profile and rigid translation; no subjective flicker test.','Nominal work ratio counts field pixels only and excludes reconstruction/sampler cost; no GPU timing.']}
    (ROOT/'assets/thermal-sampler-temporal-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
    for rate in RATE_LIST:
      sel=[r for r in records if r['fieldSamplesPerAxis']==rate]
      axes[0].plot([r['reconstruction'].replace('_temperature_then_gradient','').replace('_gradient_reconstruction',' grad') for r in sel],[r['temporalIncrementResidualPx']['p99'] for r in sel],marker='o',label=f'{rate:g}×/axis')
      axes[1].plot([r['reconstruction'].replace('_temperature_then_gradient','').replace('_gradient_reconstruction',' grad') for r in sel],[r['displacementErrorPx']['p99'] for r in sel],marker='o',label=f'{rate:g}×/axis')
    for ax,title,ylabel in [(axes[0],'Temporal increment error','p99 residual (px)'),(axes[1],'Absolute displacement error','p99 error (px)')]:
      ax.set_title(title);ax.set_ylabel(ylabel);ax.tick_params(axis='x',rotation=25);ax.grid(alpha=.25);ax.legend()
    fig.savefig(ROOT/'assets/thermal-sampler-temporal-study.png',dpi=160)
    tiles=[]
    for rate in RATE_LIST:
      tiles.extend([mid_images[(rate,v)] for v in variants])
    sheet=np.concatenate(tiles,axis=1)
    Image.fromarray(sheet.astype(np.uint8),'RGB').save(ROOT/'assets/thermal-sampler-temporal-render.png')
    print(json.dumps(records,indent=2))

if __name__=='__main__':main()
