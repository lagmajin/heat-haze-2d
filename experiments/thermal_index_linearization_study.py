#!/usr/bin/env python3
"""Compare exact ideal-gas index with its ambient first-order approximation."""
from pathlib import Path
import json,subprocess
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import metrics

ROOT=Path(__file__).resolve().parents[1]
DXC=ROOT/'.tools/dxc/bin/dxc';SHADER=ROOT/'shaders/thermal_temperature_refraction.hlsl'
W,H=960,540;AMBIENT=300.;NREF=2.77e-4;FOCAL=1200.;PATH=5.;PX_WORLD=8/FOCAL;PROJ=.9
RISES=(20.,80.,150.,240.)

def fields(maxrise):
    x=(np.arange(W)-W*.5)*PX_WORLD;y=(430-np.arange(H))*PX_WORLD
    xx,yy=np.meshgrid(x,y);t=np.clip(yy/.08,0,1);ramp=t*t*(3-2*t)
    rise=maxrise*np.exp(-.5*(xx/.20)**2)*ramp*np.exp(-np.maximum(yy,0)/.8)
    return rise

def projected(n):
    # x derivative is metres to right; screen y derivative is positive downward.
    gyd,gxd=np.gradient(n,PX_WORLD,PX_WORLD)
    return gxd*FOCAL*PROJ*PATH,gyd*FOCAL*PROJ*PATH

def main():
    build=ROOT/'.thermal-index-build';build.mkdir(exist_ok=True)
    compiles=[]
    for name,define in [('exact',None),('linearized','HEAT_INDEX_LINEARIZED=1')]:
      for target,args in [('dxil',['-T','cs_6_0']),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-T','cs_6_0'])]:
        out=build/f'{name}.{target}'
        cmd=[str(DXC),*args,'-E','CSMain']
        if define:cmd+=['-D'+define]
        cmd+=['-Fo',str(out),str(SHADER)]
        p=subprocess.run(cmd,text=True,capture_output=True)
        compiles.append({'indexModel':name,'target':target,'returnCode':p.returncode,
          'binaryBytes':out.stat().st_size if p.returncode==0 else None,'stderr':p.stderr})
        if p.returncode:raise RuntimeError(p.stderr)
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    rows=[];images={}
    for rise_max in RISES:
      rise=fields(rise_max);temp=AMBIENT+rise
      exact_n=1+NREF*AMBIENT/temp
      linear_n=1+NREF-NREF*rise/AMBIENT
      ex_dx,ex_dy=projected(exact_n);lin_dx,lin_dy=projected(linear_n)
      ex_len=np.hypot(ex_dx,ex_dy);lin_len=np.hypot(lin_dx,lin_dy)
      cap=np.minimum(1,18/np.maximum(ex_len,1e-8));ex_dx*=cap;ex_dy*=cap
      cap=np.minimum(1,18/np.maximum(lin_len,1e-8));lin_dx*=cap;lin_dy*=cap
      support=rise>.01*rise_max
      error=np.hypot(lin_dx-ex_dx,lin_dy-ex_dy)[support]
      ex_img=render.image_sample_linear(bg,ex_dx,ex_dy);lin_img=render.image_sample_linear(bg,lin_dx,lin_dy)
      rows.append({'maximumTemperatureRiseK':rise_max,'peakTemperatureK':AMBIENT+rise_max,
        'exactMaxDisplacementPx':float(ex_len.max()),'linearizedMaxDisplacementPx':float(lin_len.max()),
        'displacementErrorPx':{'mean':float(error.mean()),'p95':float(np.percentile(error,95)),'p99':float(np.percentile(error,99)),'max':float(error.max())},
        'imageDifferenceVsExact':metrics(ex_img,lin_img),
        'peakIndexChangeRelativePercent':float((linear_n.min()-exact_n.min())/abs(exact_n.min()-1)*100) if exact_n.min()!=1 else 0.0})
      if rise_max in (80.,240.):images[rise_max]=(ex_img,lin_img)
    report={'study':'thermal-index-exact-vs-ambient-linearized','resolution':[W,H],
      'exact':'n-1=Nref*T_ambient/(T_ambient+deltaT), constant-pressure ideal-gas Gladstone-Dale.',
      'linearized':'n-1=Nref-(Nref/T_ambient)*deltaT, first-order Taylor expansion at ambient.',
      'parameters':{'ambientK':AMBIENT,'referenceRefractivity':NREF,'pathM':PATH,'focalPixels':FOCAL,'maximumPixelDisplacement':18},
      'cases':rows,'shaderCompile':compiles,
      'limitations':['Synthetic smooth plume and single background; no measured temperature/pressure data.','DXC binary sizes do not predict execution time; GPU dispatch is unavailable.','The linear model is a Taylor approximation and its slope error grows as temperature departs from ambient.','Metrics use the exact model as reference; perception and temporal stability are not measured.']}
    (ROOT/'assets/thermal-index-linearization-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    axes[0].plot([r['maximumTemperatureRiseK'] for r in rows],[r['displacementErrorPx']['p99'] for r in rows],marker='o')
    axes[0].set_xlabel('Maximum temperature rise (K)');axes[0].set_ylabel('Displacement error p99 (px)');axes[0].set_title('Ambient linearization error');axes[0].grid(alpha=.25)
    dx=[r for r in compiles if r['target']=='dxil'];sp=[r for r in compiles if r['target']=='spirv']
    labels=['Exact','Linearized'];axes[1].bar(labels,[dx[0]['binaryBytes'],dx[1]['binaryBytes']],label='DXIL')
    axes[1].set_ylabel('Compiled binary bytes');axes[1].set_title('DXIL size (not runtime)')
    fig.savefig(ROOT/'assets/thermal-index-linearization-study.png',dpi=160)
    panels=[]
    for key in (80.,240.):panels.extend(images[key])
    Image.fromarray(np.concatenate(panels,axis=1).astype(np.uint8),'RGB').save(ROOT/'assets/thermal-index-linearization-render.png')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
