#!/usr/bin/env python3
"""Validate halo-tile gradients and model shared-memory load tradeoffs."""
from pathlib import Path
import hashlib
import json
import math
import subprocess
import re
import tempfile
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mask_morphology_tile_study as morph

ROOT=Path(__file__).resolve().parents[1]
EDGES=(8,16,32)
BOUNDARY_SIZES=(1,2,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129)


def cpu_gradient(mask):
    f=mask.astype(np.float32)/255
    gx=np.zeros_like(f); gy=np.zeros_like(f)
    if f.shape[1]>1:
        gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5
        gx[:,0]=(f[:,1]-f[:,0])*.5
        gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    if f.shape[0]>1:
        gy[1:-1]=(f[2:]-f[:-2])*.5
        gy[0]=(f[1]-f[0])*.5
        gy[-1]=(f[-1]-f[-2])*.5
    return gx,gy


def halo_gradient(mask,edge):
    h,w=mask.shape; outx=np.zeros((h,w),np.float32); outy=np.zeros((h,w),np.float32)
    cols=(w+edge-1)//edge; rows=(h+edge-1)//edge
    for ty in range(rows):
      for tx in range(cols):
        ox,oy=tx*edge,ty*edge
        xs=np.clip(np.arange(edge+2)+ox-1,0,w-1)
        ys=np.clip(np.arange(edge+2)+oy-1,0,h-1)
        tile=mask[np.ix_(ys,xs)].astype(np.float32)/255
        cw,ch=min(edge,w-ox),min(edge,h-oy)
        outx[oy:oy+ch,ox:ox+cw]=(tile[1:ch+1,2:cw+2]-tile[1:ch+1,0:cw])*.5
        outy[oy:oy+ch,ox:ox+cw]=(tile[2:ch+2,1:cw+1]-tile[0:ch,1:cw+1])*.5
    return outx,outy


def halo_support(mask,edge):
    h,w=mask.shape; support=np.zeros((h,w),bool)
    rows=(h+edge-1)//edge; cols=(w+edge-1)//edge
    for ty in range(rows):
      for tx in range(cols):
        ox,oy=tx*edge,ty*edge
        xs=np.clip(np.arange(edge+2)+ox-1,0,w-1)
        ys=np.clip(np.arange(edge+2)+oy-1,0,h-1)
        tile=mask[np.ix_(ys,xs)].astype(np.float32)/255
        cw,ch=min(edge,w-ox),min(edge,h-oy)
        center=tile[1:ch+1,1:cw+1]
        differs=(tile[1:ch+1,2:cw+2] != tile[1:ch+1,0:cw]) | (tile[2:ch+2,1:cw+1] != tile[0:ch,1:cw+1])
        support[oy:oy+ch,ox:ox+cw]=(center>0)|differs
    return support


def compile_variants():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC not present; shader build omitted.'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    folder=ROOT/'assets/shared-gradient-shader-variants'; folder.mkdir(exist_ok=True)
    rows=[]
    for edge in EDGES:
      for shader in ('heat_haze_tile_cull','heat_haze_tile_composite'):
       for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        out=folder/f'{shader}-e{edge}{suffix}'
        cmd=[str(dxc),*opts,'-D',f'HEAT_TILE_EDGE={edge}','-D','HEAT_HAZE_SHARED_GRADIENT=1',
             '-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),f'shaders/{shader}.hlsl']
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator='not available'
        if backend=='dxil' and dxv.exists():
            subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True)
            validator='passed'
        b=out.read_bytes()
        rows.append({'edgePixels':edge,'shader':shader,'backend':backend,'bytes':len(b),
           'sha256':hashlib.sha256(b).hexdigest(),'path':str(out.relative_to(ROOT)),
           'dxilValidator':validator if backend=='dxil' else None})
    return rows,version


def count_cull_ops(source_text,source_name,edge=16):
    dxc=ROOT/'.tools/dxc/bin/dxc'
    with tempfile.TemporaryDirectory(prefix='heat-haze-cull-op-') as td:
      folder=Path(td); src=folder/'cull.hlsl'; asm=folder/'cull.ll'; binary=folder/'cull.dxil'
      src.write_text(source_text)
      cmd=[str(dxc),'-D',f'HEAT_TILE_EDGE={edge}','-D','HEAT_HAZE_SHARED_GRADIENT=1',
           '-T','cs_6_0','-E','CSMain','-O3','-Fo',str(binary),'-Fc',str(asm),str(src)]
      subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
      text=asm.read_text()
      ops={name:len(re.findall(r'=\s*'+name+r'\b',text)) for name in ('fsub','fmul','fcmp')}
      ops['textureLoadCallsites']=len(re.findall(r'call\s+[^\n]*?@dx\.op\.textureLoad\.[A-Za-z0-9_]+\(',text))
      ops['dxilBytes']=binary.stat().st_size
      ops['source']=source_name
      return ops


def compare_cull_support_ops():
    baseline='27dbeb0'
    old=subprocess.run(['git','show',f'{baseline}:shaders/heat_haze_tile_cull.hlsl'],
        cwd=ROOT,check=True,capture_output=True,text=True).stdout
    new=(ROOT/'shaders/heat_haze_tile_cull.hlsl').read_text()
    return {'baselineCommit':baseline,'edgePixels':16,
       'beforeRawGradientForCullSupport':count_cull_ops(old,'pre-optimization shared-halo shader'),
       'afterNeighborEqualityPredicate':count_cull_ops(new,'optimized shared-halo shader')}


def main():
    # Exhaust boundary dimensions with deterministic arbitrary 8-bit mask values.
    rng=np.random.default_rng(1337); geometry_checks=[]; failures=[]
    for edge in EDGES:
      for w in BOUNDARY_SIZES:
       for h in BOUNDARY_SIZES:
        mask=rng.integers(0,256,size=(h,w),dtype=np.uint8)
        ref=cpu_gradient(mask); cand=halo_gradient(mask,edge)
        equal=bool(np.array_equal(ref[0],cand[0]) and np.array_equal(ref[1],cand[1]))
        ref_support=(mask>0)|(ref[0]!=0)|(ref[1]!=0)
        support_equal=bool(np.array_equal(ref_support,halo_support(mask,edge)))
        geometry_checks.append({'edge':edge,'width':w,'height':h,'gradientExact':equal,'supportExact':support_equal})
        if not equal or not support_equal: failures.append({'edge':edge,'width':w,'height':h})
    # Full-resolution morphology samples verify realistic shapes, including tile tails.
    morph.WIDTH,morph.HEIGHT=960,540
    morphology_checks=[]
    for name,mask in morph.morphology_masks().items():
      gx,gy=cpu_gradient(mask)
      for edge in EDGES:
       sx,sy=halo_gradient(mask,edge)
       gradient_exact=bool(np.array_equal(gx,sx) and np.array_equal(gy,sy))
       reference_support=(mask>0)|(gx!=0)|(gy!=0)
       support_exact=bool(np.array_equal(reference_support,halo_support(mask,edge)))
       morphology_checks.append({'mask':name,'edge':edge,'gradientExact':gradient_exact,'supportExact':support_exact})
       if not gradient_exact or not support_exact: failures.append({'mask':name,'edge':edge})
    source=json.loads((ROOT/'assets/mask-morphology-tile-study.json').read_text())
    model=[]
    for row in source['results']:
      edge=row['tileSize']
      if edge not in EDGES: continue
      side=edge+2; groups=row['totalTiles']; active=row['activeTiles']; coverage=row['tileCoveragePixels']
      halo_loads_per_group=side*side
      full_halo_loads=groups*halo_loads_per_group
      active_halo_loads=active*halo_loads_per_group
      direct_cull=960*540*5
      direct_comp=coverage*5
      model.append({'mask':row['maskName'],'edgePixels':edge,'activeTiles':active,'coveragePixels':coverage,
        'fullDispatchGroups':groups,'haloLoadsPerGroup':halo_loads_per_group,
        'cullR8LoadsShared':full_halo_loads,'cullR8LoadsDirect':direct_cull,
        'cullSharedOverDirectLoadRatio':full_halo_loads/direct_cull,
        'compositeR8LoadsShared':active_halo_loads,'compositeR8LoadsDirect':direct_comp,
        'compositeSharedOverDirectLoadRatio':active_halo_loads/direct_comp if direct_comp else 0,
        'sharedMemoryBytesPerGroup':side*side*4,'cullBarriersShared':3,'cullBarriersDirect':2,
        'compositeBarriersShared':1,'compositeBarriersDirect':0})
    compiled,compiler=compile_variants()
    report={'study':'shared-memory-halo-gradient-tile-study','resolution':{'width':960,'height':540},
      'tileEdgesPixels':list(EDGES),'haloPixels':1,'sharedElement':'float (4 bytes)',
      'geometryValidation':{'cases':len(geometry_checks),'gradientAllExact':all(v['gradientExact'] for v in geometry_checks),'supportComparatorAllExact':all(v['supportExact'] for v in geometry_checks),'allExact':not failures,
         'widthAndHeightValues':list(BOUNDARY_SIZES),'seed':1337,'failures':failures,
         'morphologyCases':morphology_checks},
      'modelMethod':'Shared tile loads (edge+2)^2 R8 mask texels per group, then computes gradients from 4 groupshared values per output pixel. Direct path logically loads center mask plus four neighboring R8 samples per valid output pixel. Composite counts only active tiles.',
      'modelResults':model,'shaderBuild':{'compiler':compiler,'variants':compiled},
      'cullSupportOpcodeComparison':compare_cull_support_ops(),
      'limits':['Exact CPU central-difference geometry; HLSL was compile-validated but not executed on GPU.',
        'Global load counts are logical loads, not DRAM transactions; cache reuse may reduce direct-neighbor traffic.',
        'Model omits loop/predicate overhead, groupshared read operations, address arithmetic, atomics, texture-cache behavior, bandwidth, occupancy, barriers latency, and register pressure.',
        'Shared memory uses float staging (4 bytes per mask texel); storing normalized R8 in groupshared scalar arrays is not byte-addressable on HLSL group shared memory.',
        'One-pixel halo is sufficient for central differences; any wider filter requires a wider halo.']}
    (ROOT/'assets/shared-gradient-tile-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),constrained_layout=True)
    for ax,maskname in zip(axes,('road','thin_waves','dispersed_dots')):
      selected=[r for r in model if r['mask']==maskname]
      ax.plot([r['edgePixels'] for r in selected],[r['cullSharedOverDirectLoadRatio'] for r in selected],marker='o',label='cull shared/direct')
      ax.plot([r['edgePixels'] for r in selected],[r['compositeSharedOverDirectLoadRatio'] for r in selected],marker='s',label='composite shared/direct')
      ax.axhline(1,color='black',linestyle='--',linewidth=1); ax.set_xticks(EDGES); ax.set_title(maskname); ax.set_xlabel('Tile edge (px)'); ax.grid(True,alpha=.25)
    axes[0].set_ylabel('Logical R8 global loads ratio'); axes[-1].legend(fontsize=8,frameon=False)
    fig.savefig(ROOT/'assets/shared-gradient-tile-model.png',dpi=160)
    print(json.dumps({'cullSupportOpcodeComparison':report['cullSupportOpcodeComparison'],'geometryCases':len(geometry_checks),'allExact':not failures,'supportExact':all(v['supportExact'] for v in geometry_checks),'morphologyExact':all(r['gradientExact'] and r['supportExact'] for r in morphology_checks),
       'compileVariants':len(compiled),'summary':[{k:r[k] for k in ('mask','edgePixels','cullSharedOverDirectLoadRatio','compositeSharedOverDirectLoadRatio','sharedMemoryBytesPerGroup')} for r in model if r['mask'] in ('road','thin_waves','dispersed_dots')]},indent=2))
    if failures: raise SystemExit(1)

if __name__=='__main__':main()
