#!/usr/bin/env python3
"""Measure phase continuity and frame-boundary behavior for periodic heat haze."""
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
FPS=60
PERIODS=(2.0,4.0,8.0)
SCALES=(12.0,28.0,50.0)
STRENGTH=18.0
DEPTH_WEIGHT,LENS_MIX,LENS_GAIN=.65,.5,36.0


def gradient(mask8):
    f=mask8.astype(np.float32)/255; gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def mapped_time(t,period):
    if t == period or t % period == 0: return 0.0
    return period/(2*np.pi)*np.sin(2*np.pi*(t % period)/period)


def field(heat,depth,gx,gy,scale,strength,t,periodic,period=2.0):
    if periodic: t=mapped_time(t,period)
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    dscale=1-DEPTH_WEIGHT*(1-(.34+.66*depth)); mask=heat*dscale
    ns=max(.45,scale/28.0); phase=t*1.25; flow=t*34.0*heat
    nx=xx/ns; ny=yy-flow
    smooth=np.sin(nx*.017+ny*.011+phase)+.55*np.sin(nx*.043-ny*.019-phase*.72)+.27*np.sin(nx*.009+ny*.038+phase*1.31)
    noise_x=np.clip(smooth*mask,-1,1); noise_y=np.clip(np.sin(xx*.025+t*1.8)*.12*mask,-1,1)
    dxg,dyg=gx*dscale,gy*dscale; length=np.hypot(dxg,dyg); amp=np.clip(length*LENS_GAIN,0,1)
    lx=np.divide(dxg,length,out=np.zeros_like(dxg),where=length>1e-8)*amp
    ly=np.divide(dyg,length,out=np.zeros_like(dyg),where=length>1e-8)*amp
    return (strength*((1-LENS_MIX)*noise_x+LENS_MIX*lx)).astype(np.float32), (strength*((1-LENS_MIX)*noise_y+LENS_MIX*ly)).astype(np.float32)


def compile_shaders():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC missing'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    outdir=ROOT/'assets/periodic-time-shader-variants'; outdir.mkdir(exist_ok=True); rows=[]
    for periodic in (0,1):
      for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        name=f'heat_haze_tile_composite-periodic{periodic}{suffix}'; out=outdir/name; asm=outdir/(name+'.ll')
        cmd=[str(dxc),*opts,'-D','HEAT_TILE_EDGE=16','-D',f'HEAT_HAZE_PERIODIC_TIME={periodic}',
             '-D','HEAT_HAZE_LOOP_SECONDS=2.0','-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),f'shaders/heat_haze_tile_composite.hlsl']
        if backend=='dxil': cmd+=['-Fc',str(asm)]
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator=None; ops=None
        if backend=='dxil':
          validator='not available'
          if dxv.exists(): subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True); validator='passed'
          ops=dict(sorted(Counter(re.findall(r'call[^\n]*; ([A-Za-z0-9_]+)\(',asm.read_text())).items()))
        data=out.read_bytes(); rows.append({'periodicTime':bool(periodic),'backend':backend,'bytes':len(data),
          'sha256':hashlib.sha256(data).hexdigest(),'dxilValidator':validator,'dxilOperationCallsites':ops,
          'path':str(out.relative_to(ROOT))})
        if asm.exists(): asm.unlink()
    return rows,version


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    morph.WIDTH,morph.HEIGHT=W,H; masks=morph.morphology_masks(); heat,gx,gy=gradient(masks['road']); hot=heat>0
    temporal=[]; panels={}; linear_images={}; image_comparison=[]
    for period in PERIODS:
        n=int(period*FPS)
        for scale in SCALES:
            base0=base_end=loop0=loop_end=loop_prev=first_step=None
            step_p95=[]; step_max=[]
            for frame in range(n+1):
              t=frame/FPS
              b=field(heat,depth,gx,gy,scale,STRENGTH,t,False)
              lp=field(heat,depth,gx,gy,scale,STRENGTH,t,True,period)
              if frame==0: base0=b; loop0=lp
              if frame>0:
                step=np.hypot(lp[0][hot]-loop_prev[0][hot],lp[1][hot]-loop_prev[1][hot])
                step_p95.append(float(np.percentile(step,95))); step_max.append(float(step.max()))
                if frame==1: first_step=(lp[0][hot]-loop_prev[0][hot],lp[1][hot]-loop_prev[1][hot])
              loop_prev=lp
              if frame==n: base_end=b; loop_end=lp
            # End-to-start closure and first/last frame-step velocity agreement.
            closure=np.hypot(loop_end[0][hot]-loop0[0][hot],loop_end[1][hot]-loop0[1][hot])
            base_closure=np.hypot(base_end[0][hot]-base0[0][hot],base_end[1][hot]-base0[1][hot])
            # loop_prev is the final frame; recover preceding frame for final finite difference.
            tprev=(n-1)/FPS
            prev_end=field(heat,depth,gx,gy,scale,STRENGTH,tprev,True,period)
            last_v=(loop_end[0][hot]-prev_end[0][hot],loop_end[1][hot]-prev_end[1][hot])
            velocity_gap=np.hypot(first_step[0]-last_v[0],first_step[1]-last_v[1])
            temporal.append({'periodSeconds':period,'noiseScalePixels':scale,'frames':n+1,'fps':FPS,
              'periodicClosureDisplacementPx':{'max':float(closure.max()),'mean':float(closure.mean())},
              'linearCutDisplacementPx':{'p95':float(np.percentile(base_closure,95)),'max':float(base_closure.max())},
              'loopSeamFrameVelocityMismatchPx':{'p95':float(np.percentile(velocity_gap,95)),'max':float(velocity_gap.max())},
              'loopFrameStepDisplacementPx':{'p95':float(np.percentile(step_p95,95)),'max':float(np.max(step_max))}})
            if period==2.0 and scale==28.0:
              for frame in (0,n//4,n//2,3*n//4,n):
                t=frame/FPS
                for variant in ('linear','periodic'):
                  dx,dy=field(heat,depth,gx,gy,scale,STRENGTH,t,variant=='periodic',period)
                  panels[(variant,frame)]=render.image_sample_linear(bg,dx,dy)
                  if variant=='linear': linear_images[t]=panels[(variant,frame)]
                  else:
                    ref=linear_images[t]; diff=np.abs(ref.astype(np.int16)-panels[(variant,frame)].astype(np.int16))
                image_comparison.append({'time':t,'changedPixels':int(np.any(diff!=0,axis=2).sum()),'maeRgbCode':float(diff.mean()),'maxRgbDifference':int(diff.max())})
    builds,compiler=compile_shaders()
    report={'study':'heat-haze-periodic-time-loop','resolution':[W,H],
      'parameters':{'fps':FPS,'periodsSeconds':PERIODS,'noiseScalesPixels':SCALES,'strengthPixels':STRENGTH,
        'timeMap':'period/(2*pi) * sin(2*pi*time/period)','periodicShaderLoopSeconds':2.0},
      'temporalResults':temporal,'twoSecondImageComparison':[x for x in image_comparison if isinstance(x,dict)],
      'shaderBuild':{'compiler':compiler,'variants':builds},
      'limits':['The phase-time map reverses flow direction halfway through each loop; it is a loopable clip option, not a model of steady one-way convection.',
        'CPU float32 image/field model and DXIL/SPIR-V compilation do not measure GPU runtime.',
        'Synthetic road and masks only; perceptual quality and real footage remain untested.']}
    (ROOT/'assets/periodic-time-loop-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(2,5,figsize=(17,7),constrained_layout=True)
    frames=(0,30,60,90,120)
    for col,frame in enumerate(frames):
      axes[0,col].imshow(panels[('linear',frame)]); axes[0,col].set_title(f'linear t={frame/FPS:.2f}s'); axes[0,col].axis('off')
      axes[1,col].imshow(panels[('periodic',frame)]); axes[1,col].set_title(f'periodic t={frame/FPS:.2f}s'); axes[1,col].axis('off')
    fig.savefig(ROOT/'assets/periodic-time-loop-render-comparison.png',dpi=140)
    end_diff=np.abs(panels[('periodic',120)].astype(np.int16)-panels[('periodic',0)].astype(np.int16))
    report['twoSecondRenderedEndpointClosure']={'changedPixels':int(np.any(end_diff!=0,axis=2).sum()),
      'maxRgbDifference':int(end_diff.max())}
    (ROOT/'assets/periodic-time-loop-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    for scale in SCALES:
      rows=[r for r in temporal if r['noiseScalePixels']==scale]
      ax.plot(PERIODS,[r['linearCutDisplacementPx']['p95'] for r in rows],marker='o',label=f'{scale:g}px scale')
    ax.set_xlabel('Loop period (s)'); ax.set_ylabel('linear cut displacement p95 (px)'); ax.grid(True,alpha=.3); ax.legend(frameon=False)
    fig.savefig(ROOT/'assets/periodic-time-loop-seam-study.png',dpi=150)
    print(json.dumps({'temporalResults':temporal,'imageComparisons':report['twoSecondImageComparison'],'shaderBuild':builds},indent=2))


if __name__=='__main__': main()
