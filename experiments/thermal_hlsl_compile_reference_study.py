#!/usr/bin/env python3
"""Compile the temperature-to-refraction HLSL and render a CPU model reference."""
from pathlib import Path
import json, subprocess
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render

ROOT=Path(__file__).resolve().parents[1]
DXC=ROOT/'.tools/dxc/bin/dxc'
SHADER=ROOT/'shaders/thermal_temperature_refraction.hlsl'
W,H=960,540
AMBIENT=300.;MAX_RISE=80.;NREF=2.77e-4
FOCAL=1200.;PATH=5.;WORLD_PER_PIXEL=8./FOCAL
PROJECTIVE=1.-8./80.
MAX_SHIFT=18.

def main():
    build=ROOT/'.thermal-hlsl-build';build.mkdir(exist_ok=True)
    outputs=[]
    for name,args in [('dxil',['-T','cs_6_0']),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-T','cs_6_0'])]:
        target=build/f'thermal_temperature_refraction.{name}'
        cmd=[str(DXC),*args,'-E','CSMain','-Fo',str(target),str(SHADER)]
        result=subprocess.run(cmd,text=True,capture_output=True)
        outputs.append({'target':name,'command':cmd,'returnCode':result.returncode,
          'stdout':result.stdout,'stderr':result.stderr,'binaryBytes':target.stat().st_size if target.exists() and result.returncode==0 else None})
        if result.returncode: raise RuntimeError(f'{name} compile failed: {result.stderr}')

    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    x=(np.arange(W,dtype=np.float32)-W*.5)*WORLD_PER_PIXEL
    y=(430-np.arange(H,dtype=np.float32))*WORLD_PER_PIXEL
    xx,yy=np.meshgrid(x,y)
    t=np.clip(yy/.08,0,1);ramp=t*t*(3-2*t)
    rise=(MAX_RISE*np.exp(-.5*(xx/.20)**2)*ramp*np.exp(-np.maximum(yy,0)/.8)).astype(np.float32)
    encoded=rise/MAX_RISE
    temp=AMBIENT+encoded*MAX_RISE
    n=1+NREF*AMBIENT/temp
    gy,gx=np.gradient(n,WORLD_PER_PIXEL,WORLD_PER_PIXEL)
    dx=gx*FOCAL*PROJECTIVE*PATH;dy=gy*FOCAL*PROJECTIVE*PATH
    length=np.hypot(dx,dy);scale=np.minimum(1,MAX_SHIFT/np.maximum(length,1e-8));dx*=scale;dy*=scale
    image=render.image_sample_linear(bg,dx,dy)
    # Compact diagnostics: encode normalized temperature, vector magnitude, rendered RGB.
    temp_u8=np.rint(encoded*255).clip(0,255).astype(np.uint8)
    displacement_u8=np.rint(np.clip(np.hypot(dx,dy)/MAX_SHIFT,0,1)*255).astype(np.uint8)
    panels=[Image.fromarray(temp_u8,'L').convert('RGB'),Image.fromarray(displacement_u8,'L').convert('RGB'),Image.fromarray(image,'RGB')]
    sheet=np.concatenate([np.asarray(p) for p in panels],axis=1)
    Image.fromarray(sheet,'RGB').save(ROOT/'assets/thermal-hlsl-cpu-reference.png')
    report={'study':'thermal-temperature-refraction-hlsl-compile-and-cpu-reference','resolution':[W,H],
      'shader':'shaders/thermal_temperature_refraction.hlsl','dispatch':'8x8 threads per group',
      'textureInputs':{'t0':'sRGB SourceColor SRV, linear sampled RGB','t1':'TemperatureRise normalized deltaT/maxRise; bilinear LinearClamp'},
      'output':'RWTexture2D RGBA8_UNORM with explicit linear-to-sRGB conversion',
      'modelParameters':{'ambientK':AMBIENT,'maxRiseK':MAX_RISE,'ambientRefractivity':NREF,
        'pathLengthM':PATH,'focalPixels':FOCAL,'worldMetersPerOutputPixel':WORLD_PER_PIXEL,
        'projectiveFactor':PROJECTIVE,'maximumDisplacementPixels':MAX_SHIFT},
      'cpuReferenceMetrics':{'maxDisplacementPx':float(length.max()),'activeSupportPercent':float((rise>.01*MAX_RISE).mean()*100)},
      'compiles':outputs,'limitations':['DXIL/SPIR-V compilation and validation are not GPU execution or timing.','CPU render is a matching formula-level reference, not a capture of shader output.','Single synthetic plume/background, thin-screen straight-ray model; no temporal or measured-camera validation.','Sampler behavior, resource formats, UAV synchronization, and binding compatibility require API/device integration.']}
    (ROOT/'assets/thermal-hlsl-compile-reference.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
