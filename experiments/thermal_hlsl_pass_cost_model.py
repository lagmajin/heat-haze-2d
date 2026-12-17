#!/usr/bin/env python3
"""Nominal sampling/storage traffic model for direct vs reusable gradients."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
RESOLUTIONS={'960x540':(960,540),'1920x1080':(1920,1080),'3840x2160':(3840,2160)}
FORMATS={'R8_UNORM':1,'R16F_or_R16_UNORM':2,'R32F':4}
GRADIENT_FORMATS={'RG8':2,'RG16F':4,'RG32F':8}
SOURCE_BYTES=4;OUTPUT_BYTES=4;BILINEAR_TEXELS=4

def model(temp_bytes,gradient_bytes,consumers,pixels):
    # Each pass uses 4 bilinear sampler operations for the field, a background
    # bilinear sample, and an output store. Cache effects are deliberately absent.
    direct_per_pixel=4*BILINEAR_TEXELS*temp_bytes+BILINEAR_TEXELS*SOURCE_BYTES+OUTPUT_BYTES
    gradient_build_per_pixel=4*BILINEAR_TEXELS*temp_bytes+gradient_bytes
    consumer_per_pixel=BILINEAR_TEXELS*gradient_bytes+BILINEAR_TEXELS*SOURCE_BYTES+OUTPUT_BYTES
    direct=consumers*direct_per_pixel*pixels
    precomputed=(gradient_build_per_pixel+consumers*consumer_per_pixel)*pixels
    return {'directWorstCaseBytes':direct,'precomputedWorstCaseBytes':precomputed,
      'directBytesPerPixelPerConsumer':direct_per_pixel,
      'gradientBuildBytesPerPixel':gradient_build_per_pixel,
      'precomputedConsumerBytesPerPixel':consumer_per_pixel,
      'precomputedRelativeBytes':precomputed/direct,
      'directLogicalSamplerOpsPerPixel':5*consumers,
      'precomputedLogicalSamplerOpsPerPixel':4+2*consumers,
      'includesBilinear4TexelWorstCase':True}

def main():
    rows=[]
    for resolution,(w,h) in RESOLUTIONS.items():
      for tf,tb in FORMATS.items():
       for gf,gb in GRADIENT_FORMATS.items():
        for consumers in range(1,7):
          rows.append({'resolution':resolution,'pixels':w*h,'temperatureFormat':tf,
            'temperatureBytesPerTexel':tb,'gradientFormat':gf,'gradientBytesPerTexel':gb,
            'gradientConsumers':consumers,**model(tb,gb,consumers,w*h)})
    report={'study':'thermal-hlsl-direct-vs-precomputed-gradient-payload-model',
      'resources':{'temperature':FORMATS,'gradient':GRADIENT_FORMATS,'sourceRGBA8':SOURCE_BYTES,'outputRGBA8':OUTPUT_BYTES},
      'resolutions':{name:{'dimensions':list(size),'pixels':size[0]*size[1]} for name,size in RESOLUTIONS.items()},
      'assumptions':['Direct shader performs four bilinear temperature-neighbor SampleLevel operations, one bilinear source sample, one output write per consumer pixel.','Precompute pass performs four bilinear temperature-neighbor SampleLevel operations and writes one gradient texel; each consumer reads one bilinear gradient sample, one bilinear source sample, and writes one output.','Worst-case byte model counts four source texels per bilinear operation, with no texture cache/reuse; logical sampler operation count is also reported.','No fixed dispatch, barrier, resource transition, culling, cache, compression, or GPU runtime costs are modeled.'],
      'rows':rows}
    (ROOT/'assets/thermal-hlsl-pass-cost-model.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
    for gf,gb in GRADIENT_FORMATS.items():
      ys=[]
      for consumers in range(1,7):
        r=model(2,gb,consumers,960*540)
        ys.append(r['precomputedRelativeBytes']*100)
      ax.plot(range(1,7),ys,marker='o',label=f'{gf} gradient')
    ax.axhline(100,color='black',linewidth=1,linestyle='--',label='direct pass = 100%')
    ax.set_xticks(range(1,7));ax.set_xlabel('Consumers reusing one gradient field');ax.set_ylabel('Worst-case nominal bytes vs direct (%)');ax.set_title('FP16 temperature, 960×540');ax.grid(alpha=.25);ax.legend()
    fig.savefig(ROOT/'assets/thermal-hlsl-pass-cost-model.png',dpi=160)
    print(json.dumps({'fp16_960p_cases':[r for r in rows if r['resolution']=='960x540' and r['temperatureFormat']=='R16F_or_R16_UNORM']},indent=2))

if __name__=='__main__':main()
