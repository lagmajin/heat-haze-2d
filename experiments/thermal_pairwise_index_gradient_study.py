#!/usr/bin/env python3
"""Inspect exact reciprocal-difference factoring in thermal gradient HLSL."""
from pathlib import Path
import json,re,subprocess
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import metrics
from thermal_index_linearization_study import W,H,AMBIENT,NREF,FOCAL,PATH,PX_WORLD,PROJ,fields

ROOT=Path(__file__).resolve().parents[1]
DXC=ROOT/'.tools/dxc/bin/dxc';SHADER=ROOT/'shaders/thermal_layered_refraction.hlsl'
RISES=(20.,80.,150.,240.)

def main():
    build=ROOT/'.thermal-pairwise-build';build.mkdir(exist_ok=True)
    compile_rows=[]
    variants=[('four_index_evaluations',0,0),('pairwise_exact',0,1),
              ('precomputed_factors',1,0),('pairwise_plus_precomputed',1,1)]
    for name,precomputed,pairwise in variants:
      for target,args in [('dxil',['-T','cs_6_0']),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-T','cs_6_0'])]:
        out=build/f'{name}.{target}';asm=build/f'{name}.asm' if target=='dxil' else None
        cmd=[str(DXC),*args,'-E','CSMain']
        cmd+=['-DHEAT_PRECOMPUTED_LAYER_FACTORS='+str(precomputed),
              '-DHEAT_PAIRWISE_INDEX_DIFFERENCE='+str(pairwise)]
        if asm:cmd+=['-Fc',str(asm)]
        cmd+=['-Fo',str(out),str(SHADER)]
        p=subprocess.run(cmd,text=True,capture_output=True)
        if p.returncode:raise RuntimeError(p.stderr)
        row={'variant':name,'target':target,'binaryBytes':out.stat().st_size,'returnCode':p.returncode}
        if asm:
          a=asm.read_text()
          row['dxilIrCounts']={'fdivInstructions':len(re.findall(r'\bfdiv\b',a)),
            'sampleLevelCalls':a.count('; SampleLevel('),'sqrtCalls':a.count('; Sqrt(')}
        compile_rows.append(row)

    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    cpu_rows=[];render_panels=[];error_panels=[]
    for maxrise in RISES:
      rise=fields(maxrise).astype(np.float32)
      temp=(AMBIENT+rise).astype(np.float32)
      n=(1+NREF*AMBIENT/temp).astype(np.float32)
      # Existing shader form: four index samples with clamp-to-edge central differences.
      n_l=np.concatenate((n[:,:1],n[:,:-1]),axis=1);n_r=np.concatenate((n[:,1:],n[:,-1:]),axis=1)
      n_u=np.concatenate((n[:1,:],n[:-1,:]),axis=0);n_d=np.concatenate((n[1:,:],n[-1:,:]),axis=0)
      gx=.5*(n_r-n_l)/PX_WORLD;gy=.5*(n_d-n_u)/PX_WORLD
      exact_dx=gx*FOCAL*PROJ*PATH;exact_dy=gy*FOCAL*PROJ*PATH
      # Pairwise exact identity: nR-nL = Nref*T0*(TL-TR)/(TL*TR).
      temp_l=np.concatenate((temp[:,:1],temp[:,:-1]),axis=1);temp_r=np.concatenate((temp[:,1:],temp[:,-1:]),axis=1)
      temp_u=np.concatenate((temp[:1,:],temp[:-1,:]),axis=0);temp_d=np.concatenate((temp[1:,:],temp[-1:,:]),axis=0)
      grad_x=.5*NREF*AMBIENT*(temp_l-temp_r)/np.maximum(temp_l*temp_r,1.)/PX_WORLD
      grad_y=.5*NREF*AMBIENT*(temp_u-temp_d)/np.maximum(temp_u*temp_d,1.)/PX_WORLD
      pair_dx=grad_x*FOCAL*PROJ*PATH;pair_dy=grad_y*FOCAL*PROJ*PATH
      support=rise>.01*maxrise
      err=np.hypot(pair_dx-exact_dx,pair_dy-exact_dy)[support]
      ref=render.image_sample_linear(bg,exact_dx,exact_dy)
      candidate=render.image_sample_linear(bg,pair_dx,pair_dy)
      cpu_rows.append({'maximumRiseK':maxrise,'displacementDifferencePx':{'mean':float(err.mean()),
        'p95':float(np.percentile(err,95)),'p99':float(np.percentile(err,99)),'max':float(err.max())},
        'imageDifference':metrics(ref,candidate)})
      if maxrise in (80.,240.):
        render_panels.extend((ref,candidate))
        error_panels.append(np.repeat(np.clip(np.hypot(pair_dx-exact_dx,pair_dy-exact_dy)/1e-4*255,0,255).astype(np.uint8)[...,None],3,axis=2))
    report={'study':'thermal-exact-pairwise-refractive-index-gradient','resolution':[W,H],
      'identity':'1/T_R - 1/T_L = (T_L - T_R)/(T_L*T_R), preserving exact ideal-gas index difference.',
      'compileVariants':[{'name':n,'HEAT_PRECOMPUTED_LAYER_FACTORS':p,'HEAT_PAIRWISE_INDEX_DIFFERENCE':q} for n,p,q in variants],
      'compileResults':compile_rows,'cpuCases':cpu_rows,
      'limitations':['DXIL IR counts and binary sizes are not final ISA or GPU timing.','CPU float32 differences do not emulate shader execution precision exactly.','Pairwise identity can have different rounding and denominator conditioning; temperature is constrained positive here.','Synthetic plume and background only; no GPU dispatch.']}
    (ROOT/'assets/thermal-pairwise-index-gradient-study.json').write_text(json.dumps(report,indent=2)+'\n')
    dx=[r for r in compile_rows if r['target']=='dxil']
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
    axes[0].bar([r['variant'].replace('_','\n') for r in dx],[r['dxilIrCounts']['fdivInstructions'] for r in dx],color='#4d7e9c')
    axes[0].set_ylabel('DXIL IR fdiv count');axes[0].set_title('Compiler IR only')
    axes[1].bar([r['variant'].replace('_','\n') for r in dx],[r['binaryBytes'] for r in dx],color='#bf793d')
    axes[1].set_ylabel('DXIL bytes');axes[1].set_title('Compiled binary size')
    fig.savefig(ROOT/'assets/thermal-pairwise-index-gradient-study.png',dpi=160)
    Image.fromarray(np.concatenate(render_panels,axis=1).astype(np.uint8),'RGB').save(ROOT/'assets/thermal-pairwise-index-gradient-render.png')
    Image.fromarray(np.concatenate(error_panels,axis=1),'RGB').save(ROOT/'assets/thermal-pairwise-index-gradient-error.png')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
