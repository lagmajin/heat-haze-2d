#!/usr/bin/env python3
"""Compare raw, smoothstep and uniform heat weighting for vertical noise advection."""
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
SCALE,STRENGTH,TIME_FINAL=28.0,18.0,1.2
DEPTH_WEIGHT,LENS_MIX,LENS_GAIN=.65,.5,36.0
PROFILES=('raw_heat','smoothstep_heat','uniform')


def gradient(mask8):
    f=mask8.astype(np.float32)/255; gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def field(heat,depth,gx,gy,time,profile,scale=SCALE,strength=STRENGTH):
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    dscale=1-DEPTH_WEIGHT*(1-(.34+.66*depth)); mask=heat*dscale
    if profile=='raw_heat': flow_weight=heat
    elif profile=='smoothstep_heat': flow_weight=heat*heat*(3-2*heat)
    else: flow_weight=np.ones_like(heat)
    flow_y=time*34*flow_weight; phase=time*1.25; ns=max(.45,scale/28)
    nx=xx/ns; ny=yy-flow_y
    smooth=np.sin(nx*.017+ny*.011+phase)+.55*np.sin(nx*.043-ny*.019-phase*.72)+.27*np.sin(nx*.009+ny*.038+phase*1.31)
    noise_x=np.clip(smooth*mask,-1,1); noise_y=np.clip(np.sin(xx*.025+time*1.8)*.12*mask,-1,1)
    dxg,dyg=gx*dscale,gy*dscale; length=np.hypot(dxg,dyg); amp=np.clip(length*LENS_GAIN,0,1)
    lx=np.divide(dxg,length,out=np.zeros_like(dxg),where=length>1e-8)*amp
    ly=np.divide(dyg,length,out=np.zeros_like(dyg),where=length>1e-8)*amp
    dx=strength*((1-LENS_MIX)*noise_x+LENS_MIX*lx); dy=strength*((1-LENS_MIX)*noise_y+LENS_MIX*ly)
    return dx.astype(np.float32),dy.astype(np.float32),flow_weight


def stats(a):
    a=np.asarray(a,dtype=np.float64)
    return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),'max':float(a.max())}


def image_metrics(a,b):
    d=np.abs(a.astype(np.int16)-b.astype(np.int16))
    return {'changedPixels':int(np.any(d!=0,axis=2).sum()),'maeRgbCode':float(d.mean()),'maxRgbDifference':int(d.max())}


def spatial_gradient(dx,dy,selection):
    gx=np.zeros_like(dx); gy=np.zeros_like(dx); hx=np.zeros_like(dy); hy=np.zeros_like(dy)
    gx[:,1:-1]=(dx[:,2:]-dx[:,:-2])*.5; gx[:,0]=dx[:,1]-dx[:,0]; gx[:,-1]=dx[:,-1]-dx[:,-2]
    gy[1:-1]=(dx[2:]-dx[:-2])*.5; gy[0]=dx[1]-dx[0]; gy[-1]=dx[-1]-dx[-2]
    hx[:,1:-1]=(dy[:,2:]-dy[:,:-2])*.5; hx[:,0]=dy[:,1]-dy[:,0]; hx[:,-1]=dy[:,-1]-dy[:,-2]
    hy[1:-1]=(dy[2:]-dy[:-2])*.5; hy[0]=dy[1]-dy[0]; hy[-1]=dy[-1]-dy[-2]
    return np.hypot(np.hypot(gx,gy),np.hypot(hx,hy))[selection]


def compile_shaders():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC missing'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    outdir=ROOT/'assets/updraft-profile-shader-variants'; outdir.mkdir(exist_ok=True); rows=[]
    for profile in PROFILES:
      uniform=int(profile=='uniform'); smooth=int(profile=='smoothstep_heat')
      for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        name=f'heat_haze_tile_composite-{profile}{suffix}'; out=outdir/name; asm=outdir/(name+'.ll')
        cmd=[str(dxc),*opts,'-D','HEAT_TILE_EDGE=16','-D',f'HEAT_HAZE_UNIFORM_UPDRAFT={uniform}',
          '-D',f'HEAT_HAZE_UPDRAFT_SMOOTHSTEP={smooth}','-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),
          f'shaders/heat_haze_tile_composite.hlsl']
        if backend=='dxil': cmd+=['-Fc',str(asm)]
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator=None; ops=None
        if backend=='dxil':
          validator='not available'
          if dxv.exists(): subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True); validator='passed'
          ops=dict(sorted(Counter(re.findall(r'call[^\n]*; ([A-Za-z0-9_]+)\(',asm.read_text())).items()))
        data=out.read_bytes(); rows.append({'profile':profile,'backend':backend,'bytes':len(data),
          'sha256':hashlib.sha256(data).hexdigest(),'dxilValidator':validator,'dxilOperationCallsites':ops,
          'path':str(out.relative_to(ROOT))})
        if asm.exists(): asm.unlink()
    return rows,version


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    morph.WIDTH,morph.HEIGHT=W,H; masks=morph.morphology_masks(); images=[]; temporal=[]; panels={}; spatial=[]
    for name in ('road','thin_waves'):
      heat,gx,gy=gradient(masks[name]); active=heat>0; edge=(heat>0)&(heat<.1); core=heat>.8
      fields={}
      for profile in PROFILES:
        dx,dy,flow_weight=field(heat,depth,gx,gy,TIME_FINAL,profile)
        fields[profile]=(dx,dy)
        img=render.image_sample_linear(bg,dx,dy); panels[(name,profile)]=img
        spatial.append({'mask':name,'profile':profile,
          'flowWeightGradientActivePx':stats(np.hypot(np.gradient(flow_weight,axis=1),np.gradient(flow_weight,axis=0))[active]),
          'displacementGradientEdge':stats(spatial_gradient(dx,dy,edge if edge.any() else active)),
          'displacementGradientCore':stats(spatial_gradient(dx,dy,core))})
      ref=panels[(name,'raw_heat')]
      for profile in PROFILES:
        if profile!='raw_heat': images.append({'mask':name,'profile':profile,**image_metrics(ref,panels[(name,profile)])})
    # Temporal behavior and frame-delta differences on the road mask.
    heat,gx,gy=gradient(masks['road']); active=heat>0
    prev={p:None for p in PROFILES}; frame_errors={p:[] for p in PROFILES if p!='raw_heat'}; delta_errors={p:[] for p in PROFILES if p!='raw_heat'}
    for frame in range(int(FPS*DURATION)+1):
      t=frame/FPS; cur={p:field(heat,depth,gx,gy,t,p)[:2] for p in PROFILES}
      ref=cur['raw_heat']
      for p in PROFILES:
        if p=='raw_heat': continue
        e=np.hypot(cur[p][0][active]-ref[0][active],cur[p][1][active]-ref[1][active]); frame_errors[p].append(e)
        if prev[p] is not None:
          d=np.hypot((cur[p][0]-prev[p][0]-ref[0]+prev['raw_heat'][0])[active],
                     (cur[p][1]-prev[p][1]-ref[1]+prev['raw_heat'][1])[active]); delta_errors[p].append(d)
      prev=cur
    for p in ('smoothstep_heat','uniform'):
      temporal.append({'profile':p,'fps':FPS,'durationSeconds':DURATION,
        'displacementErrorVsRawPx':stats(np.concatenate(frame_errors[p])),
        'frameDeltaErrorVsRawPx':stats(np.concatenate(delta_errors[p]))})
    builds,compiler=compile_shaders()
    report={'study':'heat-haze-updraft-profile-smoothness','resolution':[W,H],
      'parameters':{'timeSeconds':TIME_FINAL,'temporalFps':FPS,'temporalDurationSeconds':DURATION,
        'noiseScalePixels':SCALE,'strengthPixels':STRENGTH,'depthWeight':DEPTH_WEIGHT,'lensMix':LENS_MIX},
      'profiles':{'raw_heat':'flow velocity proportional to heat value','smoothstep_heat':'cubic smoothstep(heat) used only for flow phase speed',
        'uniform':'constant phase speed inside nonzero output mask'},
      'imageResults':images,'temporalResults':temporal,'spatialSmoothness':spatial,
      'computeModel':{'raw_heat':'one per-pixel multiply for flow speed','smoothstep_heat':'two multiply and one subtract/add sequence for cubic weight, then flow multiply',
        'uniform':'no heat-dependent flow multiply'},
      'shaderBuild':{'compiler':compiler,'variants':builds},
      'limits':['The smoothstep profile changes flow speed nonlinearly and is not a physical velocity field.',
        'Synthetic road and thin-wave masks; spatial derivative metrics are not a perceptual naturalness score.',
        'Static DXIL callsites and binary size do not establish runtime performance; no GPU device is available.']}
    (ROOT/'assets/updraft-profile-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(2,3,figsize=(13,6),constrained_layout=True)
    for r,name in enumerate(('road','thin_waves')):
      for c,p in enumerate(PROFILES):
        axes[r,c].imshow(panels[(name,p)]); axes[r,c].set_title(f'{name} · {p}'); axes[r,c].axis('off')
    fig.savefig(ROOT/'assets/updraft-profile-render-comparison.png',dpi=145)
    fig2,axes2=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,key,title in ((axes2[0],'displacementErrorVsRawPx','Displacement error p95'),(axes2[1],'frameDeltaErrorVsRawPx','Frame-delta error p95')):
      ax.bar([x['profile'] for x in temporal],[x[key]['p95'] for x in temporal]); ax.set_title(title); ax.set_ylabel('pixels'); ax.grid(True,axis='y',alpha=.3)
    fig2.savefig(ROOT/'assets/updraft-profile-temporal-study.png',dpi=150)
    print(json.dumps({'imageResults':images,'temporalResults':temporal,'shaderBuild':builds},indent=2))


if __name__=='__main__': main()
