#!/usr/bin/env python3
"""Measure the quality/time-error effect of clamping bicubic temperature ringing."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import metrics
from thermal_sampler_temporal_study import (ROOT,W,H,AMBIENT,MAX_RISE,FPS,FRAMES,SPEED,
    RATE_LIST,temp_at_output,lowres_temp,coords_for_lowres,reconstruct,refractive_gradient)

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    variants=('bilinear_temperature','bicubic_temperature','bicubic_clamp_ambient')
    rows=[];images={};error_images={}
    for rate in RATE_LIST:
      coords=coords_for_lowres(rate)
      for variant in variants:
        ref_fields=[];candidate_fields=[];supports=[];frame_mae=[]
        lo=float('inf');hi=float('-inf');clamped_pixels=0;total_pixels=0
        for frame in range(FRAMES):
          shift=frame*SPEED/FPS
          ref_temp=temp_at_output(shift);ref_dx,ref_dy=refractive_gradient(ref_temp)
          low=lowres_temp(rate,shift)
          order=1 if variant=='bilinear_temperature' else 3
          temp=reconstruct(low,coords,order)
          if variant=='bicubic_clamp_ambient':
            clamped_pixels+=int(np.count_nonzero(temp<AMBIENT));total_pixels+=temp.size
            temp=np.maximum(temp,AMBIENT)
          lo=min(lo,float(temp.min()));hi=max(hi,float(temp.max()))
          dx,dy=refractive_gradient(temp)
          ref_fields.append((ref_dx,ref_dy));candidate_fields.append((dx,dy))
          rise=ref_temp-AMBIENT;supports.append(rise>.01*MAX_RISE)
          image=render.image_sample_linear(bg,dx,dy)
          frame_mae.append(metrics(render.image_sample_linear(bg,ref_dx,ref_dy),image)['maeRgbCode'])
          if frame==15:
            images[(rate,variant)]=image
            error_images[(rate,variant)]=np.hypot(dx-ref_dx,dy-ref_dy)
        abs_e=[];inc_e=[]
        for f in range(FRAMES):
          dx,dy=candidate_fields[f];rx,ry=ref_fields[f]
          e=np.hypot(dx-rx,dy-ry);abs_e.append(e[supports[f]])
          if f:
            ddx=dx-candidate_fields[f-1][0];ddy=dy-candidate_fields[f-1][1]
            rdx=rx-ref_fields[f-1][0];rdy=ry-ref_fields[f-1][1]
            inc_e.append(np.hypot(ddx-rdx,ddy-rdy)[supports[f]|supports[f-1]])
        abs_e=np.concatenate(abs_e);inc_e=np.concatenate(inc_e)
        rows.append({'samplesPerAxis':rate,'variant':variant,'frameCount':FRAMES,
          'temperatureRangeK':[lo,hi],'fractionOfAllPixelsClamped':clamped_pixels/total_pixels if total_pixels else 0,
          'displacementErrorPx':{'p95':float(np.percentile(abs_e,95)),'p99':float(np.percentile(abs_e,99)),'max':float(abs_e.max())},
          'temporalIncrementResidualPx':{'p95':float(np.percentile(inc_e,95)),'p99':float(np.percentile(inc_e,99)),'max':float(inc_e.max())},
          'frameImageMaeCodeP95':float(np.percentile(frame_mae,95))})
    report={'study':'thermal-bicubic-ambient-clamp-temporal','resolution':[W,H],
      'motion':{'pixelsPerSecond':SPEED,'fps':FPS,'frames':FRAMES,'pixelsPerFrame':SPEED/FPS},
      'clamp':'max(reconstructedTemperature, ambientK); only ambient lower bound applied.',
      'results':rows,'limitations':['Clamp changes local temperature gradients and may create a kink at ambient; this experiment measures that side effect.','CPU SciPy interpolation; not GPU hardware sampler parity or timing.','Smooth synthetic plume and constant translation only; no subjective visual stability measure.']}
    (ROOT/'assets/thermal-bicubic-clamp-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for rate in RATE_LIST:
      sel=[r for r in rows if r['samplesPerAxis']==rate]
      axes[0].plot([r['variant'].replace('_temperature','').replace('_ambient','') for r in sel],[r['displacementErrorPx']['p99'] for r in sel],marker='o',label=f'{rate:g}×/axis')
      axes[1].plot([r['variant'].replace('_temperature','').replace('_ambient','') for r in sel],[r['temporalIncrementResidualPx']['p99'] for r in sel],marker='o',label=f'{rate:g}×/axis')
    for ax,title,ylabel in ((axes[0],'Displacement error','p99 error (px)'),(axes[1],'Temporal increment error','p99 residual (px)')):
      ax.set_title(title);ax.set_ylabel(ylabel);ax.tick_params(axis='x',rotation=25);ax.grid(alpha=.25);ax.legend()
    fig.savefig(ROOT/'assets/thermal-bicubic-clamp-study.png',dpi=160)
    rate=.25
    panels=[]
    for variant in variants:
      panels.append(images[(rate,variant)])
      panels.append(np.repeat(np.clip(error_images[(rate,variant)]/0.15*255,0,255).astype(np.uint8)[...,None],3,axis=2))
    sheet=np.concatenate(panels,axis=1)
    Image.fromarray(sheet.astype(np.uint8),'RGB').save(ROOT/'assets/thermal-bicubic-clamp-render.png')
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
