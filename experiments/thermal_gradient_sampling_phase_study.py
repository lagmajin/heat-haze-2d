#!/usr/bin/env python3
"""Measure spatial sampling density and grid phase error for thermal refraction."""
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
REFRACTIVITY=2.77e-4
MAX_RISE=80.0
FOCAL=1200.0
LAYER=8.0
BACKGROUND=80.0
PX_WORLD=8.0/FOCAL
X0=-W*PX_WORLD/2
Y0=(430-H)*PX_WORLD

def thermal_field(x,y):
    t=np.clip(y/.08,0.0,1.0)
    ramp=t*t*(3-2*t)
    vertical=np.where(y>0,ramp*np.exp(-np.maximum(y,0)/.8),0.0)
    return MAX_RISE*np.exp(-.5*(x/.20)**2)*vertical

def analytic_gradient(x,y):
    dT=thermal_field(x,y)
    n=1+REFRACTIVITY*AMBIENT/(AMBIENT+dT)
    common=-REFRACTIVITY*AMBIENT/(AMBIENT+dT)**2
    dTdx=-(x/.20**2)*dT
    t=np.clip(y/.08,0.0,1.0)
    ramp=t*t*(3-2*t)
    dramp=np.where((y>0)&(y<.08),6*t*(1-t)/.08,0.0)
    dTdy=MAX_RISE*np.exp(-.5*(x/.20)**2)*np.exp(-np.maximum(y,0)/.8)*(dramp-ramp/.8)
    return common*dTdx,common*dTdy

def image_grid(samples_per_px,phase_x,phase_y):
    step=PX_WORLD/samples_per_px
    # Preserve pixel-center world coordinates while shifting the sampling lattice phase.
    cols=int(np.ceil(W*samples_per_px))+2
    rows=int(np.ceil(H*samples_per_px))+2
    gx=X0+(np.arange(cols)-1+phase_x)*step
    gy=(430-(np.arange(rows)-1+phase_y)/samples_per_px)*PX_WORLD
    xx,yy=np.meshgrid(gx,gy)
    dT=thermal_field(xx,yy)
    n=1+REFRACTIVITY*AMBIENT/(AMBIENT+dT)
    gy_n,gx_n=np.gradient(n,-step,step)
    # bilinear sample gradient at each output pixel center
    qx=(np.arange(W)*samples_per_px+1-phase_x)
    qy=(np.arange(H)*samples_per_px+1-phase_y)
    ix=np.floor(qx).astype(int); iy=np.floor(qy).astype(int)
    fx=qx-ix; fy=qy-iy
    i1=np.minimum(ix+1,cols-1); j1=np.minimum(iy+1,rows-1)
    def sample(a):
        return (a[iy[:,None],ix[None,:]]*(1-fy[:,None])*(1-fx[None,:])+
          a[iy[:,None],i1[None,:]]*(1-fy[:,None])*fx[None,:]+
          a[j1[:,None],ix[None,:]]*fy[:,None]*(1-fx[None,:])+
          a[j1[:,None],i1[None,:]]*fy[:,None]*fx[None,:])
    scale=FOCAL*(1-LAYER/BACKGROUND)
    return scale*sample(gx_n),-scale*sample(gy_n),cols*rows

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    px,py=np.meshgrid(np.arange(W),np.arange(H))
    x=X0+px*PX_WORLD
    y=(430-py)*PX_WORLD
    gx,gy=analytic_gradient(x,y)
    factor=FOCAL*(1-LAYER/BACKGROUND)
    ref_dx=factor*gx; ref_dy=-factor*gy
    reference=render.image_sample_linear(bg,ref_dx,ref_dy)
    active=thermal_field(x,y)>.01*MAX_RISE
    results=[]; phase_fields={}
    for rate in (0.25,0.5,1.0,2.0):
      for phase in (0.0,0.25,0.5,0.75):
        dx,dy,samples=image_grid(rate,phase,phase)
        error=np.hypot(dx-ref_dx,dy-ref_dy)
        image=render.image_sample_linear(bg,dx,dy)
        row={'samplesPerOutputPixelAxis':rate,'gridPhasePixels':phase,
          'gradientSampleCount':samples,'fieldEvaluationRatioVsFullOutput':samples/(W*H),
          'displacementErrorPx':{'mean':float(error.mean()),'p95':float(np.percentile(error,95)),
            'p99':float(np.percentile(error,99)),'max':float(error.max())},
          'activeSupportDisplacementErrorPx':{'mean':float(error[active].mean()),'p95':float(np.percentile(error[active],95)),
            'p99':float(np.percentile(error[active],99)),'max':float(error[active].max())},
          'imageDifferenceVsAnalytic':metrics(reference,image)}
        results.append(row); phase_fields[(rate,phase)]=(dx,dy,image)
    report={'study':'thermal-gradient-grid-density-and-phase','resolution':[W,H],
      'model':'Analytic rising Gaussian temperature plume; n-1=2.77e-4*300/T; central-difference gradient on sampled lattice; bilinear reconstruction to output pixel centers.',
      'samplingRatesPerAxis':[0.25,0.5,1.0,2.0],'gridPhasesPixels':[0.0,0.25,0.5,0.75],
      'reference':'Analytic derivative evaluated at output pixel centers, not a finite-grid render.',
      'results':results,'limits':['Synthetic field and one background only; no subjective quality or temporal motion test.','Sample count includes a one-cell interpolation border and does not model GPU cache, texture instructions, or timestamps.','The coarser field is sampled directly from the analytic profile; mask rasterization and R8 quantization are excluded.']}
    (ROOT/'assets/thermal-gradient-grid-phase-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for rate in (0.25,0.5,1.0,2.0):
      vals=[r['activeSupportDisplacementErrorPx']['p95'] for r in results if r['samplesPerOutputPixelAxis']==rate]
      axes[0].plot([0,.25,.5,.75],vals,marker='o',label=f'{rate:g}×/axis')
    axes[0].set_xlabel('Grid phase (pixels)');axes[0].set_ylabel('Active support error p95 (px)');axes[0].set_title('Grid phase sensitivity');axes[0].legend();axes[0].grid(alpha=.25)
    rates=[.25,.5,1.,2.]
    for phase in (0.,.5):
      vals=[next(r['activeSupportDisplacementErrorPx']['p95'] for r in results if r['samplesPerOutputPixelAxis']==rate and r['gridPhasePixels']==phase) for rate in rates]
      axes[1].plot([str(v) for v in rates],vals,marker='o',label=f'phase {phase:g}px')
    axes[1].set_xlabel('Samples per axis per output pixel');axes[1].set_ylabel('Active support error p95 (px)');axes[1].set_title('Density vs phase');axes[1].legend();axes[1].grid(alpha=.25)
    fig.savefig(ROOT/'assets/thermal-gradient-grid-phase-study.png',dpi=160)
    # Visible side-by-side phase endpoints at half resolution.
    a=phase_fields[(.5,0.)][2];b=phase_fields[(.5,.5)][2]
    sheet=np.concatenate((a,b),axis=1)
    Image.fromarray(sheet.astype(np.uint8),'RGB').save(ROOT/'assets/thermal-gradient-grid-phase-render.png')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
