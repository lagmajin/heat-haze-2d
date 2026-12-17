#!/usr/bin/env python3
"""Compile and compare uint2 versus linear uint active-tile list shaders."""
from pathlib import Path
import hashlib
import json
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DXC=ROOT/'.tools/dxc/bin/dxc'
DXV=ROOT/'.tools/dxc/bin/dxv'
EDGES=(8,16,32)
MODES={'uint2_xy':0,'linear_uint':1}
SHADERS=('heat_haze_tile_cull','heat_haze_tile_composite')
BACKENDS=('dxil','spirv')

def main():
    outdir=ROOT/'assets/tile-linear-index-variants'; outdir.mkdir(parents=True,exist_ok=True)
    records=[]
    for edge in EDGES:
      for mode,define in MODES.items():
       for shader in SHADERS:
        for backend in BACKENDS:
          suffix='dxil' if backend=='dxil' else 'spv'
          out=outdir/f'{shader}-e{edge}-{mode}.{suffix}'
          command=[str(DXC),'-D',f'HEAT_TILE_EDGE={edge}','-D',f'HEAT_TILE_LIST_LINEAR_INDEX={define}',
              '-T','cs_6_0','-E','CSMain','-O3']
          if backend=='spirv': command += ['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1']
          command += ['-Fo',str(out),f'shaders/{shader}.hlsl']
          subprocess.run(command,cwd=ROOT,check=True,capture_output=True,text=True)
          validation='not-applicable'
          if backend=='dxil':
            subprocess.run([str(DXV),str(out)],cwd=ROOT,check=True,capture_output=True,text=True)
            validation='DXIL validator passed'
          data=out.read_bytes()
          records.append({'shader':shader,'tileEdgePixels':edge,'listMode':mode,'backend':backend,
            'path':str(out.relative_to(ROOT)),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
            'validation':validation,'compileCommand':' '.join(command)})
    tile_counts={str(e):((960+e-1)//e)*((540+e-1)//e) for e in EDGES}
    report={'study':'linear-index-active-tile-shader-compile','compiler':subprocess.run(
        [str(DXC),'--version'],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip(),
      'tileEdgesPixels':list(EDGES),'modes':{
        'uint2_xy':'Append uint2(x,y); 8 bytes/entry.','linear_uint':'Append row-major uint index y*ceil(width/edge)+x; 4 bytes/entry; consumer derives x=index%tileColumns and y=index/tileColumns.'},
      'worstCaseCapacityAt960x540':{str(e):{'tiles':tile_counts[str(e)],
        'uint2BufferBytes':tile_counts[str(e)]*8,'linearIndexBufferBytes':tile_counts[str(e)]*4} for e in EDGES},
      'variants':records,'limits':['DXIL compile and validator plus Vulkan 1.2 SPIR-V compile only; no shader execution or image parity.',
        'Linear-index consumer adds integer quotient/remainder by runtime tileColumns; compiler output size does not predict runtime cost.',
        'Host API must bind identical tile edge, output width, mode macro, and matching 4-byte or 8-byte structured-buffer stride/capacity in both passes.',
        'Indirect active group count and counter initialization/barriers are unchanged. Atomic append order remains nondeterministic.',
        'GPU timestamps and resource binding validation remain required before choosing a format.']}
    (ROOT/'assets/tile-linear-index-shader-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    x=range(len(EDGES)); width=.36
    axes[0].bar([i-width/2 for i in x],[tile_counts[str(e)]*8 for e in EDGES],width,label='uint2 coordinates')
    axes[0].bar([i+width/2 for i in x],[tile_counts[str(e)]*4 for e in EDGES],width,label='linear uint index')
    axes[0].set_xticks(list(x),labels=[str(e) for e in EDGES]); axes[0].set_xlabel('Tile edge (px)')
    axes[0].set_ylabel('Worst-case list capacity (bytes)'); axes[0].set_title('Active-tile list memory · 960×540'); axes[0].legend(frameon=False)
    for backend,style in (('dxil','o-'),('spirv','s--')):
      for shader in SHADERS:
        base=[next(r['bytes'] for r in records if r['shader']==shader and r['tileEdgePixels']==e and r['listMode']=='uint2_xy' and r['backend']==backend) for e in EDGES]
        compact=[next(r['bytes'] for r in records if r['shader']==shader and r['tileEdgePixels']==e and r['listMode']=='linear_uint' and r['backend']==backend) for e in EDGES]
        delta=[c-b for c,b in zip(compact,base)]
        axes[1].plot(EDGES,delta,style,label=f'{shader} · {backend}')
    axes[1].axhline(0,color='black',linewidth=1); axes[1].set_xticks(EDGES); axes[1].set_xlabel('Tile edge (px)')
    axes[1].set_ylabel('Linear index − uint2 shader bytes'); axes[1].set_title('Compiled binary size delta'); axes[1].grid(alpha=.25); axes[1].legend(frameon=False,fontsize=8)
    fig.savefig(ROOT/'assets/tile-linear-index-shader-study.png',dpi=160)
    for edge in EDGES:
      print('edge',edge)
      for shader in SHADERS:
       for backend in BACKENDS:
        baseline=next(r for r in records if r['shader']==shader and r['tileEdgePixels']==edge and r['listMode']=='uint2_xy' and r['backend']==backend)
        compact=next(r for r in records if r['shader']==shader and r['tileEdgePixels']==edge and r['listMode']=='linear_uint' and r['backend']==backend)
        print(shader,backend,baseline['bytes'],compact['bytes'],'delta',compact['bytes']-baseline['bytes'])

if __name__=='__main__': main()
