#!/usr/bin/env python3
"""Measure active-tile savings and missed heat support from cull thresholds."""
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
TILES=(8,16,32)
THRESHOLDS=(0,1,2,4,8)
STRENGTH=18.0
SCALE,TIME=28.0,1.2


def gradient(mask8):
    f=mask8.astype(np.float32)/255; gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def tile_cover(support,edge):
    h,w=support.shape; rows=(h+edge-1)//edge; cols=(w+edge-1)//edge
    padded=np.zeros((rows*edge,cols*edge),bool); padded[:h,:w]=support
    tiles=padded.reshape(rows,edge,cols,edge).transpose(0,2,1,3).any(axis=(2,3))
    cover=np.repeat(np.repeat(tiles,edge,axis=0),edge,axis=1)[:h,:w]
    return cover,tiles


def compile_shaders():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC missing'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    outdir=ROOT/'assets/tile-cull-threshold-shader-variants'; outdir.mkdir(exist_ok=True); rows=[]
    for threshold in THRESHOLDS:
      for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        name=f'heat_haze_tile_cull-e{threshold}{suffix}'; out=outdir/name; asm=outdir/(name+'.ll')
        cmd=[str(dxc),*opts,'-D','HEAT_TILE_EDGE=16','-D',f'HEAT_HAZE_CULL_MIN_CODE={threshold}',
             '-D','HEAT_HAZE_SHARED_GRADIENT=1','-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),f'shaders/heat_haze_tile_cull.hlsl']
        if backend=='dxil': cmd+=['-Fc',str(asm)]
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator=None; ops=None
        if backend=='dxil':
          validator='not available'
          if dxv.exists(): subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True); validator='passed'
          ops=dict(sorted(Counter(re.findall(r'call[^\n]*; ([A-Za-z0-9_]+)\(',asm.read_text())).items()))
        data=out.read_bytes(); rows.append({'thresholdCodes':threshold,'tileEdge':16,'backend':backend,
          'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'dxilValidator':validator,
          'dxilOperationCallsites':ops,'path':str(out.relative_to(ROOT))})
        if asm.exists(): asm.unlink()
    return rows,version


def image_metrics(reference,candidate):
    d=np.abs(reference.astype(np.int16)-candidate.astype(np.int16))
    return {'changedPixels':int(np.any(d!=0,axis=2).sum()),'maeRgbCode':float(d.mean()),'maxRgbDifference':int(d.max())}


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    depth_scale=1-.65*(1-(.34+.66*depth))
    morph.WIDTH,morph.HEIGHT=W,H; masks=morph.morphology_masks(); rows=[]; panels={}; renders=[]
    for name,mask8 in masks.items():
      heat,gx,gy=gradient(mask8); exact=(heat>0)| (gx!=0)|(gy!=0)
      dx,dy=roi.displacements(heat,depth_scale,gx,gy,STRENGTH,SCALE,TIME)
      full=render.image_sample_linear(bg,dx,dy)
      for edge in TILES:
       for threshold in THRESHOLDS:
        candidate=(heat>threshold/255)| (np.abs(gx)>threshold/255)|(np.abs(gy)>threshold/255)
        covered,tiles=tile_cover(candidate,edge)
        missed=exact&~covered
        # Culling a tile means those output pixels retain their original background.
        image=full.copy(); image[~covered]=bg[...,:3][~covered]
        lost_heat=float(heat[missed].sum()); lost_gradient=float((np.abs(gx[missed])+np.abs(gy[missed])).sum())
        rows.append({'mask':name,'tileEdge':edge,'thresholdCodes':threshold,
          'totalTiles':int(tiles.size),'activeTiles':int(tiles.sum()),'activeTilePercent':float(tiles.mean()*100),
          'tileCoveragePixels':int(covered.sum()),'coveragePercent':float(covered.mean()*100),
          'missedSupportPixels':int(missed.sum()),'missedSupportPercent':float(missed.sum()/max(1,exact.sum())*100),
          'lostHeatCodeSum':lost_heat*255,'lostGradientMagnitudeCodeSum':lost_gradient*255,
          'imageDifferenceVsFull':image_metrics(full,image),
          'noThresholdCoverageContainsSupport':bool(np.all(covered|~exact))})
        if edge==16 and name in ('road','thin_waves') and threshold in (0,1,4,8):
          panels[(name,threshold)]=(mask8,covered)
        if edge==16 and threshold==0:
          renders.append({'mask':name,'tileEdge':edge,'thresholdCodes':threshold,**image_metrics(full,image)})
    builds,compiler=compile_shaders()
    report={'study':'heat-haze-tile-cull-threshold','resolution':[W,H],
      'parameters':{'tileEdgesPixels':TILES,'thresholdCodes':THRESHOLDS,'strengthPixels':STRENGTH,
        'noiseScalePixels':SCALE,'timeSeconds':TIME,'maskCount':len(masks)},
      'results':rows,'zeroThresholdParity':renders,'shaderBuild':{'compiler':compiler,'variants':builds},
      'limits':['CPU support and image model; does not execute group atomics or indirect dispatch.',
        'Heat mask gradients are from 8-bit input; threshold epsilon applies per component and can suppress very small but nonzero optical contributions.',
        'Static DXIL size and callsites do not measure GPU cull time or complete cull+composite pipeline.']}
    (ROOT/'assets/tile-cull-threshold-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
    for r,name in enumerate(('road','thin_waves')):
      for c,threshold in enumerate((0,1,4,8)):
        mask,coverage=panels[(name,threshold)]
        overlay=np.zeros((H,W,3),dtype=np.uint8); overlay[...,0]=mask; overlay[...,1]=np.where(coverage,80,0)
        axes[r,c].imshow(overlay); axes[r,c].set_title(f'{name} · threshold {threshold}/255'); axes[r,c].axis('off')
    fig.savefig(ROOT/'assets/tile-cull-threshold-coverage.png',dpi=150)
    fig2,axes2=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,name in zip(axes2,('road','thin_waves')):
      for edge in TILES:
        sel=[x for x in rows if x['mask']==name and x['tileEdge']==edge]
        ax.plot([x['thresholdCodes'] for x in sel],[x['activeTiles'] for x in sel],marker='o',label=f'{edge}px tiles')
      ax.set_xlabel('Cull threshold (8-bit codes)'); ax.set_ylabel('Active tiles'); ax.set_title(name); ax.grid(True,alpha=.3); ax.legend(frameon=False)
    fig2.savefig(ROOT/'assets/tile-cull-threshold-sweep.png',dpi=150)
    print(json.dumps({'selected':[x for x in rows if x['tileEdge']==16 and x['mask'] in ('road','thin_waves')],
      'shaderBuild':builds},indent=2))


if __name__=='__main__': main()
