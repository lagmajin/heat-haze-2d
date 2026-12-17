#!/usr/bin/env python3
"""Inspect DXC output when constant per-layer projection ratios are precomputed."""
from pathlib import Path
import json,re,subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DXC=ROOT/'.tools/dxc/bin/dxc';SHADER=ROOT/'shaders/thermal_layered_refraction.hlsl'
W,H=960,540

def main():
    build=ROOT/'.layer-factor-study-build';build.mkdir(exist_ok=True)
    variants=[('runtime_depth_ratio',None),('host_precomputed_factor','HEAT_PRECOMPUTED_LAYER_FACTORS=1')]
    results=[]
    for name,define in variants:
      for target,args in [('dxil',['-T','cs_6_0']),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-T','cs_6_0'])]:
        out=build/f'{name}.{target}';asm=build/f'{name}.asm' if target=='dxil' else None
        cmd=[str(DXC),*args,'-E','CSMain']
        if define:cmd+=['-D'+define]
        if asm:cmd+=['-Fc',str(asm)]
        cmd+=['-Fo',str(out),str(SHADER)]
        p=subprocess.run(cmd,text=True,capture_output=True)
        if p.returncode:raise RuntimeError(p.stderr)
        row={'variant':name,'target':target,'binaryBytes':out.stat().st_size,'returnCode':p.returncode,'stderr':p.stderr}
        if asm:
          text=asm.read_text()
          row['dxilIrCounts']={'fdivInstructions':len(re.findall(r'\bfdiv\b',text)),
            'sampleLevelCalls':text.count('; SampleLevel('),'sqrtCalls':text.count('; Sqrt(')}
        results.append(row)
    rows=[]
    for variant in ('runtime_depth_ratio','host_precomputed_factor'):
      rows.append({'variant':variant,'depthFactorDivisionsPerOutputPixel':2 if variant=='runtime_depth_ratio' else 0,
        'hostDepthFactorCalculationsPerFrame':0 if variant=='runtime_depth_ratio' else 2,
        'potentialDivisionLanesRemovedAt960x540':2*W*H if variant=='host_precomputed_factor' else 0})
    report={'study':'layer-projection-factor-precompute-dxc-inspection','resolution':[W,H],
      'projection':'factor=max(0,1-heatLayerDepth/layerDepth); constant during a frame for fixed planes.',
      'parametersExample':{'heatLayerDepthM':8,'backgroundDepthM':80,'backgroundFactor':.9,'foregroundDepthM':20,'foregroundFactor':.6},
      'compileResults':results,'workModel':rows,
      'limitations':['DXIL IR division count is a compiler intermediate representation count, not final ISA or cycle count.','SPIR-V/DXIL byte sizes do not predict GPU speed.','Precomputed mode changes LayerDepths.xy cbuffer semantics from depths to projection factors.','No GPU dispatch, runtime, or visual difference capture was available.']}
    (ROOT/'assets/thermal-layer-factor-precompute-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(9,4.2),constrained_layout=True)
    dx=[r for r in results if r['target']=='dxil']
    axes[0].bar(['Runtime depth ratio','Host precomputed'],[r['binaryBytes'] for r in dx],color=['#477a9e','#c5783a'])
    axes[0].set_ylabel('DXIL bytes');axes[0].set_title('Compiled binary size')
    axes[1].bar(['Runtime depth ratio','Host precomputed'],[r['dxilIrCounts']['fdivInstructions'] for r in dx],color=['#477a9e','#c5783a'])
    axes[1].set_ylabel('DXIL IR fdiv instructions');axes[1].set_title('Compiler IR count, not timing')
    fig.savefig(ROOT/'assets/thermal-layer-factor-precompute-study.png',dpi=160)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
