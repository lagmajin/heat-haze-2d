#!/usr/bin/env python3
"""Compile the two-plane HLSL path and produce its CPU formula reference."""
from pathlib import Path
import json,subprocess
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render
from thermal_depth_edge_sampling_study import make_scene,bilinear

ROOT=Path(__file__).resolve().parents[1]
DXC=ROOT/'.tools/dxc/bin/dxc';SHADER=ROOT/'shaders/thermal_layered_refraction.hlsl'
W,H=960,540;AMBIENT=300.;MAX_RISE=80.;NREF=2.77e-4
FOCAL=1200.;PATH=5.;HEAT_DEPTH=8.;BG_DEPTH=80.;FG_DEPTH=20.;PX_WORLD=8/FOCAL
MAX_SHIFT=18.

def main():
    build=ROOT/'.thermal-layered-build';build.mkdir(exist_ok=True)
    compiles=[]
    for name,args in [('dxil',['-T','cs_6_0']),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-T','cs_6_0'])]:
        out=build/f'thermal_layered_refraction.{name}'
        cmd=[str(DXC),*args,'-E','CSMain','-Fo',str(out),str(SHADER)]
        p=subprocess.run(cmd,text=True,capture_output=True)
        compiles.append({'target':name,'returnCode':p.returncode,'binaryBytes':out.stat().st_size if p.returncode==0 else None,'stderr':p.stderr})
        if p.returncode:raise RuntimeError(p.stderr)

    bg,fg,mask,scene=make_scene()
    x=(np.arange(W)-W*.5)*PX_WORLD;y=(430-np.arange(H))*PX_WORLD
    xx,yy=np.meshgrid(x,y);t=np.clip(yy/.08,0,1);ramp=t*t*(3-2*t)
    rise=MAX_RISE*np.exp(-.5*(xx/.20)**2)*ramp*np.exp(-np.maximum(yy,0)/.8)
    temp=AMBIENT+rise;n=1+NREF*AMBIENT/temp
    gy,gx=np.gradient(n,PX_WORLD,PX_WORLD)
    def offset(depth):
        factor=max(0.,1-HEAT_DEPTH/max(depth,HEAT_DEPTH+1e-4))
        dx=gx*FOCAL*PATH*factor;dy=gy*FOCAL*PATH*factor
        mag=np.hypot(dx,dy);s=np.minimum(1,MAX_SHIFT/np.maximum(mag,1e-8))
        return dx*s,dy*s
    bgdx,bgdy=offset(BG_DEPTH);fgdx,fgdy=offset(FG_DEPTH)
    bg_out,_=bilinear(bg,bgdx,bgdy)
    fg_out,_=bilinear(fg,fgdx,fgdy)
    alpha,_=bilinear(mask[...,None],fgdx,fgdy)
    alpha=alpha[...,0].clip(0,1)
    out=bg_out*(1-alpha[...,None])+fg_out*alpha[...,None]
    # Baseline: warp the already-composited image with the background displacement.
    naive,_=bilinear(scene,bgdx,bgdy)
    rgb=np.concatenate((naive,out),axis=1).clip(0,255).astype(np.uint8)
    Image.fromarray(rgb,'RGB').save(ROOT/'assets/thermal-layered-hlsl-cpu-reference.png')
    support=rise>.01*MAX_RISE
    report={'study':'thermal-layered-refraction-hlsl-compile-and-cpu-reference','resolution':[W,H],
      'shader':'shaders/thermal_layered_refraction.hlsl','dispatch':'8x8 threads per group',
      'resources':{'t0':'background linear-sampled sRGB SRV','t1':'foreground linear-sampled sRGB SRV','t2':'foreground alpha/depth-plane mask','t3':'normalized deltaT/maxRise field','u0':'RGBA8 UNORM with explicit sRGB encode'},
      'parameters':{'ambientK':AMBIENT,'maxRiseK':MAX_RISE,'pathM':PATH,'heatLayerDepthM':HEAT_DEPTH,
        'foregroundDepthM':FG_DEPTH,'backgroundDepthM':BG_DEPTH,'focalPixels':FOCAL,'worldMetersPerPixel':PX_WORLD,'maximumShiftPx':MAX_SHIFT},
      'cpuReference':{'maxBackgroundShiftPx':float(np.hypot(bgdx,bgdy).max()),'maxForegroundShiftPx':float(np.hypot(fgdx,fgdy).max()),
        'thermalSupportPercent':float(support.mean()*100),'layeredVsNaiveMaeRgbCode':float(np.abs(out-naive).mean()),
        'layeredVsNaiveMaxRgbDifference':float(np.abs(out-naive).max())},
      'compiles':compiles,'logicalSamplesPerOutputPixel':{'temperatureRise':4,'backgroundColor':1,'foregroundColor':1,'foregroundMask':1},
      'limitations':['DXIL/SPIR-V compile success is not GPU dispatch or image parity.','CPU formula reference uses synthetic sign and hidden per-layer colors; not real depth reconstruction.','Projection factor is an illustrative layer-depth mapping; full camera calibration and occlusion validation are absent.','No GPU timestamp; seven logical sampler operations per output pixel exclude filtering/cache details.','Host binding, resource formats, barriers, and the 64-byte constant buffer must be implemented and checked.']}
    (ROOT/'assets/thermal-layered-hlsl-reference.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    axes[0].imshow(scene.astype(np.uint8));axes[0].set_title('Composited source');axes[1].imshow(naive.astype(np.uint8));axes[1].set_title('Single composite warp');axes[2].imshow(out.astype(np.uint8));axes[2].set_title('Per-layer warp + composite')
    for ax in axes:ax.axis('off')
    fig.savefig(ROOT/'assets/thermal-layered-hlsl-reference.png',dpi=160)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
