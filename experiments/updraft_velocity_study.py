#!/usr/bin/env python3
"""Compare heat-weighted and uniform vertical advection for heat haze noise."""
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
FPS,DURATION=60,2.0
SCALES=(12.0,28.0,50.0)
STRENGTHS=(8.0,18.0)
TIME_FINAL=1.2
DEPTH_WEIGHT,LENS_MIX,LENS_GAIN=.65,.5,36.0


def gradient(mask8):
    f=mask8.astype(np.float32)/255
    gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def field(heat,depth,gx,gy,scale,strength,time,uniform):
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    dscale=1-DEPTH_WEIGHT*(1-(.34+.66*depth)); mask=heat*dscale
    ns=max(.45,scale/28.0); phase=time*1.25
    flow=time*34.0 if uniform else time*34.0*heat
    nx=xx/ns; ny=yy-flow
    smooth=(np.sin(nx*.017+ny*.011+phase)+.55*np.sin(nx*.043-ny*.019-phase*.72)+.27*np.sin(nx*.009+ny*.038+phase*1.31))
    noise_x=np.clip(smooth*mask,-1,1)
    noise_y=np.clip(np.sin(xx*.025+time*1.8)*.12*mask,-1,1)
    dxg,dyg=gx*dscale,gy*dscale; length=np.hypot(dxg,dyg)
    amp=np.clip(length*LENS_GAIN,0,1)
    lx=np.divide(dxg,length,out=np.zeros_like(dxg),where=length>1e-8)*amp
    ly=np.divide(dyg,length,out=np.zeros_like(dyg),where=length>1e-8)*amp
    dx=strength*((1-LENS_MIX)*noise_x+LENS_MIX*lx)
    dy=strength*((1-LENS_MIX)*noise_y+LENS_MIX*ly)
    return dx.astype(np.float32),dy.astype(np.float32)


def stats(a):
    a=np.asarray(a,dtype=np.float64)
    return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),
            'p99':float(np.percentile(a,99)),'max':float(a.max())}


def compile_shaders():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC missing'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    outdir=ROOT/'assets/updraft-shader-variants'; outdir.mkdir(exist_ok=True); rows=[]
    for uniform in (0,1):
      for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        name=f'heat_haze_tile_composite-updraft{uniform}{suffix}'; out=outdir/name; asm=outdir/(name+'.ll')
        cmd=[str(dxc),*opts,'-D','HEAT_TILE_EDGE=16','-D',f'HEAT_HAZE_UNIFORM_UPDRAFT={uniform}',
             '-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),f'shaders/heat_haze_tile_composite.hlsl']
        if backend=='dxil': cmd+=['-Fc',str(asm)]
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator=None; ops=None
        if backend=='dxil':
          validator='not available'
          if dxv.exists(): subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True); validator='passed'
          ops=dict(sorted(Counter(re.findall(r'call[^\n]*; ([A-Za-z0-9_]+)\(',asm.read_text())).items()))
        data=out.read_bytes(); rows.append({'uniformUpdraft':bool(uniform),'backend':backend,'bytes':len(data),
          'sha256':hashlib.sha256(data).hexdigest(),'path':str(out.relative_to(ROOT)),
          'dxilValidator':validator,'dxilOperationCallsites':ops})
        if asm.exists(): asm.unlink()
    return rows,version


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    morph.WIDTH,morph.HEIGHT=W,H; masks=morph.morphology_masks()
    image_rows=[]; panels={}; temporal=[]
    heat,gx,gy=gradient(masks['road']); hot=heat>0
    for scale in SCALES:
      for strength in STRENGTHS:
        prev={False:None,True:None}; delta=[]; disp=[]
        for frame in range(int(FPS*DURATION)+1):
          t=frame/FPS; cur={}
          for uniform in (False,True):
            dx,dy=field(heat,depth,gx,gy,scale,strength,t,uniform); cur[uniform]=(dx[hot],dy[hot])
            if uniform:
              a=np.hypot(dx[hot]-cur[False][0],dy[hot]-cur[False][1])
              disp.append(a)
              if prev[True] is not None:
                dcx=dx[hot]-prev[True][0]; dcy=dy[hot]-prev[True][1]
                dbx=cur[False][0]-prev[False][0]; dby=cur[False][1]-prev[False][1]
                delta.append(np.hypot(dcx-dbx,dcy-dby))
          prev=cur
        temporal.append({'mask':'road','noiseScalePixels':scale,'strengthPixels':strength,
          'frames':int(FPS*DURATION)+1,'advectionDifferencePx':stats(np.concatenate(disp)),
          'frameDeltaDifferencePx':stats(np.concatenate(delta))})
    for name,mask8 in masks.items():
      heat,gx,gy=gradient(mask8)
      for scale in SCALES:
       for strength in STRENGTHS:
        imgs={}
        for uniform in (False,True):
          dx,dy=field(heat,depth,gx,gy,scale,strength,TIME_FINAL,uniform)
          imgs[uniform]=render.image_sample_linear(bg,dx,dy)
          if scale==28 and strength==18: panels[(name,uniform)]=imgs[uniform]
        diff=np.abs(imgs[False].astype(np.int16)-imgs[True].astype(np.int16)); changed=np.any(diff!=0,axis=2)
        image_rows.append({'mask':name,'noiseScalePixels':scale,'strengthPixels':strength,'timeSeconds':TIME_FINAL,
          'changedPixels':int(changed.sum()),'changedPixelPercent':float(changed.mean()*100),
          'maeRgbCode':float(diff.mean()),'maxRgbDifference':int(diff.max())})
    builds,compiler=compile_shaders()
    report={'study':'heat-haze-updraft-velocity','resolution':[W,H],
      'parameters':{'fps':FPS,'durationSeconds':DURATION,'scalesPixels':SCALES,'strengthsPixels':STRENGTHS,
        'depthWeight':DEPTH_WEIGHT,'lensMix':LENS_MIX,'finalTimeSeconds':TIME_FINAL},
      'variants':{'heatWeighted':'flowY = time * 34 * heat','uniform':'flowY = time * 34'},
      'temporalResults':temporal,'imageResults':image_rows,'shaderBuild':{'compiler':compiler,'variants':builds},
      'computeModel':{'heatWeightedPerPixelFlowMultiply':1,'uniformPerPixelFlowMultiply':0,
        'note':'One float multiply removed in flowY per active composite pixel; no GPU timing available.'},
      'limits':['Synthetic masks and road image; metrics describe pixel field differences, not subjective quality.',
        'Uniform flow changes the phase motion throughout the mask and may look less tied to local heat strength.',
        'Static DXIL operation counts and binary size do not predict GPU runtime; hardware timestamps remain required.']}
    (ROOT/'assets/updraft-velocity-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(6,2,figsize=(8,15),constrained_layout=True)
    for row,name in enumerate(masks):
      for col,uniform in enumerate((False,True)):
        axes[row,col].imshow(panels[(name,uniform)]); axes[row,col].set_title(f'{name} · '+('uniform' if uniform else 'heat-weighted')); axes[row,col].axis('off')
    fig.savefig(ROOT/'assets/updraft-velocity-render-comparison.png',dpi=140)
    print(json.dumps({'temporal':temporal,'shaderBuild':builds,
      'maxChangedPixels':max(r['changedPixels'] for r in image_rows)},indent=2))


if __name__=='__main__': main()
