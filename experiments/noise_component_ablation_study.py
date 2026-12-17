#!/usr/bin/env python3
"""Ablate heat-haze noise octaves and vertical wobble; compare quality and DXIL."""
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
SCALE,STRENGTH,TIME_FINAL=28.0,18.0,.25
DEPTH_WEIGHT,LENS_MIX,LENS_GAIN=.65,.5,36.0
VARIANTS=[(o,v) for o in (1,2,3) for v in (0,1)]


def gradient(mask8):
    f=mask8.astype(np.float32)/255; gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def field(heat,depth,gx,gy,scale,strength,t,octaves,vertical):
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    dscale=1-DEPTH_WEIGHT*(1-(.34+.66*depth)); mask=heat*dscale
    ns=max(.45,scale/28); phase=t*1.25; ny=yy-t*34*heat; nx=xx/ns
    parts=[np.sin(nx*.017+ny*.011+phase)]
    if octaves>=2: parts.append(.55*np.sin(nx*.043-ny*.019-phase*.72))
    if octaves>=3: parts.append(.27*np.sin(nx*.009+ny*.038+phase*1.31))
    noise_x=np.clip(sum(parts)*mask,-1,1)
    noise_y=np.clip(np.sin(xx*.025+t*1.8)*.12*mask,-1,1) if vertical else np.zeros_like(mask)
    dxg,dyg=gx*dscale,gy*dscale; length=np.hypot(dxg,dyg); amp=np.clip(length*LENS_GAIN,0,1)
    lx=np.divide(dxg,length,out=np.zeros_like(dxg),where=length>1e-8)*amp
    ly=np.divide(dyg,length,out=np.zeros_like(dyg),where=length>1e-8)*amp
    dx=strength*((1-LENS_MIX)*noise_x+LENS_MIX*lx)
    dy=strength*((1-LENS_MIX)*noise_y+LENS_MIX*ly)
    return dx.astype(np.float32),dy.astype(np.float32),noise_x,noise_y


def summarize(a):
    a=np.asarray(a,dtype=np.float64)
    return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),'max':float(a.max())}


def compile_shaders():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC missing'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    outdir=ROOT/'assets/noise-ablation-shader-variants'; outdir.mkdir(exist_ok=True); rows=[]
    for octaves,vertical in VARIANTS:
      for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        tag=f'o{octaves}-v{vertical}'; name=f'heat_haze_tile_composite-{tag}{suffix}'; out=outdir/name; asm=outdir/(name+'.ll')
        cmd=[str(dxc),*opts,'-D','HEAT_TILE_EDGE=16','-D',f'HEAT_HAZE_NOISE_OCTAVES={octaves}',
             '-D',f'HEAT_HAZE_VERTICAL_WAVE={vertical}','-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),
             f'shaders/heat_haze_tile_composite.hlsl']
        if backend=='dxil': cmd+=['-Fc',str(asm)]
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator=None; ops=None
        if backend=='dxil':
          validator='not available'
          if dxv.exists(): subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True); validator='passed'
          ops=dict(sorted(Counter(re.findall(r'call[^\n]*; ([A-Za-z0-9_]+)\(',asm.read_text())).items()))
        data=out.read_bytes(); rows.append({'octaves':octaves,'verticalWave':bool(vertical),'backend':backend,
          'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'dxilValidator':validator,
          'dxilOperationCallsites':ops,'path':str(out.relative_to(ROOT))})
        if asm.exists(): asm.unlink()
    return rows,version


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    morph.WIDTH,morph.HEIGHT=W,H; masks=morph.morphology_masks(); images=[]; temporal=[]; panels={}; noise_energy=[]
    heat,gx,gy=gradient(masks['road']); active=heat>0; reference_prev=None; candidate_prev={v:None for v in VARIANTS}
    frame_metrics={v:{'field':[],'frameDelta':[]} for v in VARIANTS if v!=(3,1)}
    for frame in range(int(FPS*DURATION)+1):
      t=frame/FPS; current={}
      for variant in VARIANTS:
        current[variant]=field(heat,depth,gx,gy,SCALE,STRENGTH,t,*variant)
      ref=current[(3,1)]
      for variant in VARIANTS:
        dx,dy,nx,ny=current[variant]
        rms=float(np.sqrt(np.mean((nx[active]**2+ny[active]**2))))
        if variant!=(3,1):
          ferr=np.hypot(dx[active]-ref[0][active],dy[active]-ref[1][active])
          frame_metrics[variant]['field'].append({'p95':float(np.percentile(ferr,95)),'max':float(ferr.max())})
          if reference_prev is not None:
            ex=(ref[0]-reference_prev[0])[active]; ey=(ref[1]-reference_prev[1])[active]
            cx=(dx-candidate_prev[variant][0])[active]; cy=(dy-candidate_prev[variant][1])[active]
            terr=np.hypot(cx-ex,cy-ey)
            frame_metrics[variant]['frameDelta'].append({'p95':float(np.percentile(terr,95)),'max':float(terr.max())})
        if frame==int(TIME_FINAL*FPS):
          img=render.image_sample_linear(bg,dx,dy); panels[(variant,'road')]=img
          noise_energy.append({'mask':'road','octaves':variant[0],'verticalWave':bool(variant[1]),'componentRms':rms})
        candidate_prev[variant]=(dx,dy)
      reference_prev=(ref[0],ref[1])
    # Thin-wave image comparisons at the same fixed time.
    heat,gx,gy=gradient(masks['thin_waves'])
    for variant in VARIANTS:
      dx,dy,nx,ny=field(heat,depth,gx,gy,SCALE,STRENGTH,TIME_FINAL,*variant)
      img=render.image_sample_linear(bg,dx,dy); panels[(variant,'thin_waves')]=img
      noise_energy.append({'mask':'thin_waves','octaves':variant[0],'verticalWave':bool(variant[1]),
        'componentRms':float(np.sqrt(np.mean((nx[heat>0]**2+ny[heat>0]**2))))})
    for name in ('road','thin_waves'):
      ref_image=panels[((3,1),name)]
      for variant in VARIANTS:
        if variant==(3,1): continue
        d=np.abs(panels[(variant,name)].astype(np.int16)-ref_image.astype(np.int16))
        images.append({'mask':name,'octaves':variant[0],'verticalWave':bool(variant[1]),
          'changedPixels':int(np.any(d!=0,axis=2).sum()),'maeRgbCode':float(d.mean()),'maxRgbDifference':int(d.max())})
    for variant in VARIANTS:
      if variant==(3,1): continue
      f=frame_metrics[variant]
      temporal.append({'octaves':variant[0],'verticalWave':bool(variant[1]),'fps':FPS,'durationSeconds':DURATION,
        'displacementErrorVsFullPx':{'frameP95':summarize([r['p95'] for r in f['field']]),'maxAcrossFrames':max(r['max'] for r in f['field'])},
        'frameDeltaErrorVsFullPx':{'frameP95':summarize([r['p95'] for r in f['frameDelta']]),'maxAcrossFrames':max(r['max'] for r in f['frameDelta'])}})
    builds,compiler=compile_shaders()
    report={'study':'heat-haze-noise-component-ablation','resolution':[W,H],
      'parameters':{'timeSeconds':TIME_FINAL,'noiseScalePixels':SCALE,'strengthPixels':STRENGTH,
        'depthWeight':DEPTH_WEIGHT,'lensMix':LENS_MIX,'variants':[{'octaves':o,'verticalWave':bool(v)} for o,v in VARIANTS]},
      'imageResults':images,'noiseEnergy':noise_energy,'temporalResults':temporal,'shaderBuild':{'compiler':compiler,'variants':builds},
      'limits':['Variants do not renormalize retained octave weights; some loss reflects reduced noise amplitude as well as lost spatial frequencies.',
        'Synthetic road and thin-wave masks/background; metrics are pixel differences, not subjective naturalness scores.',
        'Static Sin callsites and binary size do not establish GPU execution time.']}
    (ROOT/'assets/noise-component-ablation-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(2,6,figsize=(18,7),constrained_layout=True)
    for row,name in enumerate(('road','thin_waves')):
      for col,variant in enumerate(VARIANTS):
        axes[row,col].imshow(panels[(variant,name)]); axes[row,col].set_title(f'{name} · {variant[0]} octave · '+('Y on' if variant[1] else 'Y off')); axes[row,col].axis('off')
    fig.savefig(ROOT/'assets/noise-component-ablation-render-comparison.png',dpi=140)
    fig2,axes2=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,key,title in ((axes2[0],'displacementErrorVsFullPx','Displacement error p95'),(axes2[1],'frameDeltaErrorVsFullPx','Frame-delta error p95')):
      for v in (0,1):
        rows=[r for r in temporal if r['verticalWave']==bool(v)]
        ax.plot([r['octaves'] for r in rows],[r[key]['frameP95']['p95'] for r in rows],marker='o',label=f'vertical wave {"on" if v else "off"}')
      ax.set_xticks((1,2,3)); ax.set_xlabel('Retained horizontal octaves'); ax.set_ylabel('pixels'); ax.set_title(title); ax.grid(True,alpha=.3); ax.legend(frameon=False)
    fig2.savefig(ROOT/'assets/noise-component-ablation-temporal-study.png',dpi=150)
    print(json.dumps({'imageResults':images,'temporalResults':temporal,'shaderBuild':builds},indent=2))


if __name__=='__main__': main()
