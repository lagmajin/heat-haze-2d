#!/usr/bin/env python3
"""Measure low-resolution noise-field error and the protection from its scale floor."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import subprocess

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import mask_morphology_tile_study as morph
import noise_resolution_quality_sweep as render

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
FPS,DURATION=60,.5
SCALES=(3.0,6.0,12.0,28.0)
FACTORS=(1,2,4,8,16)
MINIMUMS=(.45,.1)
STRENGTH=18.0
DEPTH_WEIGHT,LENS_MIX,LENS_GAIN=.65,.5,36.0
FIXED_TIME=.25


def gradient(mask8):
    f=mask8.astype(np.float32)/255; gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def sample_grid(field,xp,yp):
    return render.sample_bilinear(field,np.asarray(xp,dtype=np.float32),np.asarray(yp,dtype=np.float32))


def noise(x,y,heat,mask,scale,t,minimum):
    scale_factor=max(minimum,scale/28.0)
    phase=t*1.25; flow=t*34*heat
    nx=x/scale_factor; ny=y-flow
    sx=np.sin(nx*.017+ny*.011+phase)+.55*np.sin(nx*.043-ny*.019-phase*.72)+.27*np.sin(nx*.009+ny*.038+phase*1.31)
    dx=np.clip(sx*mask,-1,1); dy=np.clip(np.sin(x*.025+t*1.8)*.12*mask,-1,1)
    return dx.astype(np.float32),dy.astype(np.float32)


def field_for(heat,depth,gx,gy,scale,t,minimum,factor):
    dscale=1-DEPTH_WEIGHT*(1-(.34+.66*depth)); mask=heat*dscale
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    if factor==1:
      nx,ny=noise(xx,yy,heat,mask,scale,t,minimum)
    else:
      lw,lh=W//factor,H//factor; offset=(factor-1)*.5
      lx=offset+factor*np.arange(lw,dtype=np.float32); ly=offset+factor*np.arange(lh,dtype=np.float32)
      low_heat=sample_grid(heat,lx,ly); low_mask=sample_grid(mask,lx,ly)
      lygrid,lxgrid=np.meshgrid(ly,lx,indexing='ij')
      lnx,lny=noise(lxgrid,lygrid,low_heat,low_mask,scale,t,minimum)
      ox=(np.arange(W,dtype=np.float32)-offset)/factor; oy=(np.arange(H,dtype=np.float32)-offset)/factor
      nx=sample_grid(lnx,ox,oy); ny=sample_grid(lny,ox,oy)
      nx=np.where(heat>0,nx,0); ny=np.where(heat>0,ny,0)
    dxg,dyg=gx*dscale,gy*dscale; length=np.hypot(dxg,dyg); amp=np.clip(length*LENS_GAIN,0,1)
    lx=np.divide(dxg,length,out=np.zeros_like(dxg),where=length>1e-8)*amp
    ly=np.divide(dyg,length,out=np.zeros_like(dyg),where=length>1e-8)*amp
    dx=STRENGTH*((1-LENS_MIX)*nx+LENS_MIX*lx); dy=STRENGTH*((1-LENS_MIX)*ny+LENS_MIX*ly)
    return dx.astype(np.float32),dy.astype(np.float32)


def summarize(a):
    a=np.asarray(a,dtype=np.float64)
    return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'max':float(a.max())}


def compile_shaders():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC missing'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    outdir=ROOT/'assets/noise-frequency-shader-variants'; outdir.mkdir(exist_ok=True); rows=[]
    for floor in MINIMUMS:
      tag=str(floor).replace('.','p')
      for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        name=f'heat_haze_tile_composite-minscale{tag}{suffix}'; out=outdir/name; asm=outdir/(name+'.ll')
        cmd=[str(dxc),*opts,'-D','HEAT_TILE_EDGE=16','-D',f'HEAT_HAZE_MIN_NOISE_SCALE={floor}',
             '-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),f'shaders/heat_haze_tile_composite.hlsl']
        if backend=='dxil': cmd+=['-Fc',str(asm)]
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator=None; ops=None
        if backend=='dxil':
          validator='not available'
          if dxv.exists(): subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True); validator='passed'
          ops=dict(sorted(Counter(re.findall(r'call[^\n]*; ([A-Za-z0-9_]+)\(',asm.read_text())).items()))
        data=out.read_bytes(); rows.append({'minimumNoiseScale':floor,'backend':backend,'bytes':len(data),
          'sha256':hashlib.sha256(data).hexdigest(),'dxilValidator':validator,'dxilOperationCallsites':ops,
          'path':str(out.relative_to(ROOT))})
        if asm.exists(): asm.unlink()
    return rows,version


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    morph.WIDTH,morph.HEIGHT=W,H; masks=morph.morphology_masks(); results=[]; temporal=[]; panels={}
    for name in ('road','thin_waves'):
        heat,gx,gy=gradient(masks[name]); active=heat>0; core=heat>.8
        for minimum in MINIMUMS:
            for scale in SCALES:
                if name=='road' and scale in (3.0,12.0):
                    time_errors={f:[] for f in FACTORS[1:]}; temporal_errors={f:[] for f in FACTORS[1:]}
                    prev_exact=prev_low={}
                    for frame in range(int(FPS*DURATION)+1):
                        t=frame/FPS; exact=field_for(heat,depth,gx,gy,scale,t,minimum,1); current={1:exact}
                        for factor in FACTORS[1:]:
                            low=field_for(heat,depth,gx,gy,scale,t,minimum,factor); current[factor]=low
                            err=np.hypot(low[0]-exact[0],low[1]-exact[1])
                            time_errors[factor].append({'activeP95':float(np.percentile(err[active],95)),
                              'activeMax':float(err[active].max()),'coreP95':float(np.percentile(err[core],95)),
                              'coreMax':float(err[core].max())})
                            if frame>0:
                                edx=exact[0]-prev_exact[0]; edy=exact[1]-prev_exact[1]
                                ldx=low[0]-prev_low[factor][0]; ldy=low[1]-prev_low[factor][1]
                                e=np.hypot(ldx-edx,ldy-edy)[active]
                                temporal_errors[factor].append({'p95':float(np.percentile(e,95)),'max':float(e.max())})
                        prev_exact=exact; prev_low={f:current[f] for f in FACTORS[1:]}
                    for factor in FACTORS[1:]:
                        tr=time_errors[factor]; dr=temporal_errors[factor]
                        temporal.append({'mask':name,'minimumNoiseScale':minimum,'noiseScalePixels':scale,'fieldFactor':factor,
                          'fps':FPS,'durationSeconds':DURATION,
                          'displacementErrorActivePx':{'frameP95':summarize([x['activeP95'] for x in tr]),'maxAcrossFrames':max(x['activeMax'] for x in tr)},
                          'displacementErrorCorePx':{'frameP95':summarize([x['coreP95'] for x in tr]),'maxAcrossFrames':max(x['coreMax'] for x in tr)},
                          'frameDeltaErrorPx':{'frameP95':summarize([x['p95'] for x in dr]),'maxAcrossFrames':max(x['max'] for x in dr)}})
                if scale in (3.0,12.0):
                    for factor in FACTORS:
                        dx,dy=field_for(heat,depth,gx,gy,scale,FIXED_TIME,minimum,factor)
                        panels[(name,minimum,scale,factor)]=render.image_sample_linear(bg,dx,dy)
    # Analytic sampling limit for the fastest x/y phase in the 3-component field.
    analytic=[]
    for minimum in MINIMUMS:
      for scale in SCALES:
        sf=max(minimum,scale/28)
        # Bound each sinusoidal carrier's spatial phase vector separately.
        carriers=[(.017/sf,.011),(.043/sf,-.019),(.009/sf,.038),(.025,0.0)]
        omega=max(float(np.hypot(ax,ay)) for ax,ay in carriers)
        analytic.append({'minimumNoiseScale':minimum,'scalePixels':scale,'scaleFactor':sf,
          'highestAngularFrequencyRadiansPerOutputPixel':omega,'wavelengthPixels':float(2*np.pi/omega),
          'includesMaskModulation':False,
          'factors':{str(f):{'samplesPerCycle':float(2*np.pi/(omega*f)),
             'nyquistSafe':bool(omega*f < np.pi)} for f in FACTORS}})
    builds,compiler=compile_shaders()
    report={'study':'heat-haze-noise-frequency-and-aliasing','resolution':[W,H],
      'parameters':{'fps':FPS,'durationSeconds':DURATION,'scalesPixels':SCALES,'fieldFactors':FACTORS,
        'minimumNoiseScales':MINIMUMS,'strengthPixels':STRENGTH,'fixedRenderTime':FIXED_TIME},
      'analyticFrequencyLimits':analytic,'temporalResults':temporal,
      'shaderBuild':{'compiler':compiler,'variants':builds},
      'limits':['CPU NumPy model, low-resolution mask sampling and synthetic backgrounds; no GPU performance measurement.',
        'Nyquist analysis covers procedural sinusoid phases only; sampled heat/depth mask edges can contain higher spatial frequencies.',
        'Temporal image stability results are not a perceptual anti-aliasing score.']}
    (ROOT/'assets/noise-frequency-alias-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(4,5,figsize=(15,10),constrained_layout=True)
    for ri,(name,minimum,scale) in enumerate((('road',.45,3.0),('road',.1,3.0),('thin_waves',.45,12.0),('thin_waves',.1,12.0))):
      for ci,factor in enumerate(FACTORS):
        axes[ri,ci].imshow(panels[(name,minimum,scale,factor)]); axes[ri,ci].set_title(f'{name} · floor {minimum:g} · 1/{factor}'); axes[ri,ci].axis('off')
    fig.savefig(ROOT/'assets/noise-frequency-alias-render-comparison.png',dpi=140)
    fig2,axes2=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,metric,title in ((axes2[0],'displacementErrorActivePx','Field error p95'),(axes2[1],'frameDeltaErrorPx','Frame-delta error p95')):
      for minimum in MINIMUMS:
        rows=[r for r in temporal if r['mask']=='road' and r['noiseScalePixels']==3 and r['minimumNoiseScale']==minimum]
        ax.plot([r['fieldFactor'] for r in rows],[r[metric]['frameP95']['p95'] for r in rows],marker='o',label=f'min scale {minimum:g}')
      ax.set_xscale('log',base=2); ax.set_xticks(FACTORS,labels=[str(f) for f in FACTORS]); ax.set_xlabel('Field factor'); ax.set_ylabel('pixels'); ax.set_title(title); ax.grid(True,alpha=.3); ax.legend(frameon=False)
    fig2.savefig(ROOT/'assets/noise-frequency-alias-temporal-study.png',dpi=150)
    print(json.dumps({'analyticFrequencyLimits':analytic,'selectedTemporal':[r for r in temporal if r['mask']=='road' and r['noiseScalePixels']==3],
      'shaderBuild':builds},indent=2))


if __name__=='__main__': main()
