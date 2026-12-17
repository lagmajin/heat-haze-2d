#!/usr/bin/env python3
"""Measure texture-edge sampling and compare three UV boundary policies."""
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
import output_roi_safety_study as roi

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
TIME,SCALE=1.2,28.0
STRENGTHS=(18.0,32.0,64.0)
MODES=('clamp','fade_to_edge','zero_offset_if_outside')


def gradient(mask8):
    f=mask8.astype(np.float32)/255; gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def output_for(bg,dx,dy,mode):
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    sx,sy=xx+dx,yy+dy
    outside=(sx<0)|(sx>W-1)|(sy<0)|(sy>H-1)
    if mode=='fade_to_edge':
      room_x=np.where(dx>=0,W-1-xx,xx); room_y=np.where(dy>=0,H-1-yy,yy)
      fx=np.divide(room_x,np.maximum(np.abs(dx),1e-6)); fy=np.divide(room_y,np.maximum(np.abs(dy),1e-6))
      fade=np.clip(np.minimum(fx,fy),0,1).astype(np.float32)
      dx,dy=dx*fade,dy*fade
    elif mode=='zero_offset_if_outside':
      dx=np.where(outside,0,dx); dy=np.where(outside,0,dy)
    return render.image_sample_linear(bg,dx,dy),outside


def image_metrics(reference,candidate):
    d=np.abs(reference.astype(np.int16)-candidate.astype(np.int16))
    return {'changedPixels':int(np.any(d!=0,axis=2).sum()),'maeRgbCode':float(d.mean()),
            'maxRgbDifference':int(d.max())}


def compile_shaders():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC missing'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    outdir=ROOT/'assets/uv-boundary-shader-variants'; outdir.mkdir(exist_ok=True); rows=[]
    for mode in range(3):
      for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        name=f'heat_haze_tile_composite-uvmode{mode}{suffix}'; out=outdir/name; asm=outdir/(name+'.ll')
        cmd=[str(dxc),*opts,'-D','HEAT_TILE_EDGE=16','-D',f'HEAT_HAZE_UV_BOUNDARY_MODE={mode}',
             '-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),f'shaders/heat_haze_tile_composite.hlsl']
        if backend=='dxil': cmd+=['-Fc',str(asm)]
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator=None; ops=None
        if backend=='dxil':
          validator='not available'
          if dxv.exists(): subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True); validator='passed'
          ops=dict(sorted(Counter(re.findall(r'call[^\n]*; ([A-Za-z0-9_]+)\(',asm.read_text())).items()))
        data=out.read_bytes(); rows.append({'mode':MODES[mode],'backend':backend,'bytes':len(data),
          'sha256':hashlib.sha256(data).hexdigest(),'dxilValidator':validator,'dxilOperationCallsites':ops,
          'path':str(out.relative_to(ROOT))})
        if asm.exists(): asm.unlink()
    return rows,version


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    morph.WIDTH,morph.HEIGHT=W,H; masks=morph.morphology_masks()
    image_rows=[]; panels={}; boundary_rows=[]
    for name,mask8 in masks.items():
      heat,gx,gy=gradient(mask8); depth_scale=np.ones_like(heat)
      active=roi.support(heat,gx,gy); yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
      for strength in STRENGTHS:
        dx,dy=roi.displacements(heat,depth_scale,gx,gy,strength,SCALE,TIME)
        outputs={}; outside_ref=None
        for mode in MODES:
          out,outside=output_for(bg,dx,dy,mode); outputs[mode]=out
          if outside_ref is None: outside_ref=outside
          image_rows.append({'mask':name,'strengthPixels':strength,'mode':mode,
            'differenceVsClamp':image_metrics(outputs['clamp'] if mode=='clamp' else outputs['clamp'],out),
            'outsideUvPixels':int(outside.sum()),'outsideUvActivePixels':int((outside&active).sum()),
            'outsideUvActivePercent':float((outside&active).sum()/max(1,active.sum())*100)})
          # A 16px frame band captures visible boundary behavior.
          edge=np.zeros((H,W),dtype=bool); edge[:16]=1; edge[-16:]=1; edge[:,:16]=1; edge[:,-16:]=1
          edge_delta=np.abs(out.astype(np.int16)-bg[...,:3].astype(np.int16))
          boundary_rows.append({'mask':name,'strengthPixels':strength,'mode':mode,
            'edgeBand16MaeFromInput':float(edge_delta[edge].mean()),
            'edgeBand16ChangedPercent':float(np.any(edge_delta!=0,axis=2)[edge].mean()*100),
            'edgeBandClampedActivePixels':int((outside&active&edge).sum())})
          if name=='road' and strength==64: panels[mode]=out
        # Store pairwise differences vs clamp per policy without confusing the reference row.
        for row in image_rows[-len(MODES):]:
          row['differenceVsClamp']=image_metrics(outputs['clamp'],outputs[row['mode']])
    builds,compiler=compile_shaders()
    report={'study':'heat-haze-uv-boundary-policies','resolution':[W,H],
      'parameters':{'timeSeconds':TIME,'noiseScalePixels':SCALE,'strengthsPixels':STRENGTHS,
        'edgeBandPixels':16,'masks':list(masks)},
      'modes':{'clamp':'current saturated UV and linear clamp sampler','fade_to_edge':'componentwise fade displacement to zero at output boundaries',
        'zero_offset_if_outside':'replace displacement with zero when unclamped source coordinate leaves the image'},
      'imageResults':image_rows,'boundaryResults':boundary_rows,
      'uvOutsideSummary':[{'mask':name,'strengthPixels':s,'activePixels':int(roi.support(gradient(masks[name])[0],gradient(masks[name])[1],gradient(masks[name])[2]).sum()),
        'outsidePixels':next(r['outsideUvActivePixels'] for r in image_rows if r['mask']==name and r['strengthPixels']==s and r['mode']=='clamp')}
        for name in masks for s in STRENGTHS],
      'shaderBuild':{'compiler':compiler,'variants':builds},
      'computeModel':{'clamp':'UV saturate + sampler clamp','fade_to_edge':'2 directional room ratios, min, saturate, scale displacement','zero_offset_if_outside':'outside test and conditional zero offset'},
      'limits':['Software uses the project bilinear image model and synthetic masks/background; hardware sampler edge rules can differ by half a texel.',
        'Boundary fade alters the effect near all four frame edges; no-op fallback can create a sharp transition at the out-of-range threshold.',
        'Shader compile and static callsite counts do not measure GPU runtime.']}
    (ROOT/'assets/uv-boundary-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    for ax,mode in zip(axes,MODES):
      ax.imshow(panels[mode]); ax.set_title(f'road · strength 64 · {mode}'); ax.set_xlim(380,580); ax.set_ylim(H, H-180); ax.axis('off')
    fig.savefig(ROOT/'assets/uv-boundary-render-comparison.png',dpi=150)
    print(json.dumps({'uvOutside':report['uvOutsideSummary'],'shaderBuild':builds},indent=2))


if __name__=='__main__': main()
