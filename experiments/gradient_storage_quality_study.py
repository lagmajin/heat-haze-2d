#!/usr/bin/env python3
"""Compare heat-mask gradient storage precision, bytes, and direct mask derivatives."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mask_morphology_tile_study as morph
import output_roi_safety_study as roi
import noise_resolution_quality_sweep as render

ROOT=Path(__file__).resolve().parents[1]
STRENGTHS=(8.0,18.0); SCALE,TIME=28.0,1.2
DEPTH_WEIGHT,LENS_MIX=.65,.5
VARIANTS=('rg32f_reference','rg16f','rg8_snorm','rg8_unorm_half_bias','rg8_unorm_zero_centered','derive_from_r8_mask')


def gradient(mask):
    f=mask.astype(np.float32)/255
    gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def metrics(a,b):
    d=np.abs(a.astype(np.int16)-b.astype(np.int16)); changed=np.any(d!=0,axis=2)
    return {'changedPixels':int(changed.sum()),'changedPixelPercent':float(changed.mean()*100),
            'maeRgbCode':float(d.mean()),'rmseRgbCode':float(np.sqrt(np.mean(d.astype(np.float64)**2))),
            'maxRgbDifference':int(d.max())}


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    dep=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    depth_scale=1-DEPTH_WEIGHT*(1-(.34+.66*dep))
    w,h=bg.shape[1],bg.shape[0]; morph.WIDTH,morph.HEIGHT=w,h
    rows=[]; image_cases={}
    for name,mask8 in morph.morphology_masks().items():
        heat,gx,gy=gradient(mask8)
        reference_grad=np.stack((gx,gy),axis=-1)
        support=(heat>0)|(gx!=0)|(gy!=0)
        packed16=reference_grad.astype(np.float16).astype(np.float32)
        packed8=(np.rint(np.clip(reference_grad,-1,1)*127).astype(np.int8).astype(np.float32)/127)
        packed8_half_bias=(np.rint(np.clip(reference_grad+0.5,0,1)*255).astype(np.uint8).astype(np.float32)/255-0.5)
        packed8_bias=(np.clip(np.rint(reference_grad*255).astype(np.int16)+128,0,255).astype(np.uint8).astype(np.float32)-128)/255
        for strength in STRENGTHS:
            ref_dx,ref_dy=roi.displacements(heat,depth_scale,gx,gy,strength,SCALE,TIME)
            ref_image=render.image_sample_linear(bg,ref_dx,ref_dy)
            for variant in VARIANTS:
                if variant=='rg32f_reference': vx,vy=gx,gy
                elif variant=='rg16f': vx,vy=packed16[...,0],packed16[...,1]
                elif variant=='rg8_snorm': vx,vy=packed8[...,0],packed8[...,1]
                elif variant=='rg8_unorm_half_bias': vx,vy=packed8_half_bias[...,0],packed8_half_bias[...,1]
                elif variant=='rg8_unorm_zero_centered': vx,vy=packed8_bias[...,0],packed8_bias[...,1]
                else:
                    # This is mathematically identical to precomputed central differences;
                    # it represents four neighboring R8 mask loads in the composite.
                    vx,vy=gradient(mask8)[1:]
                dx,dy=roi.displacements(heat,depth_scale,vx,vy,strength,SCALE,TIME)
                image=render.image_sample_linear(bg,dx,dy)
                motion_error=np.hypot(dx-ref_dx,dy-ref_dy)[support]
                rows.append({'maskName':name,'strengthPixels':strength,'variant':variant,
                    'supportPixels':int(support.sum()),'gradientBytesPerPixel':{'rg32f_reference':8,'rg16f':4,'rg8_snorm':2,'rg8_unorm_half_bias':2,'rg8_unorm_zero_centered':2,'derive_from_r8_mask':0}[variant],
                    'additionalR8NeighborLoadsPerCompositePixel':4 if variant=='derive_from_r8_mask' else 0,
                    'displacementErrorPx':{'mean':float(motion_error.mean()),'p95':float(np.percentile(motion_error,95)),
                        'p99':float(np.percentile(motion_error,99)),'max':float(motion_error.max())},
                    'imageDifferenceVsRg32f':metrics(ref_image,image)})
                if name in ('road','thin_waves') and strength==18.0:
                    image_cases[(name,variant)]=(ref_image,image)
    report={'study':'heat-mask-gradient-storage-quality-sweep','resolution':{'width':w,'height':h},
        'masks':list(morph.morphology_masks().keys()),'strengthsPixels':list(STRENGTHS),
        'noiseScalePixels':SCALE,'fixedTimeSeconds':TIME,'depthWeight':DEPTH_WEIGHT,'lensMix':LENS_MIX,
        'gradientRule':'Central difference from 8-bit R8 heat mask; clamped neighbor coordinates at image edges.',
        'variants':[
            {'name':'rg32f_reference','gradientStorageBpp':8,'description':'Two float32 gradient channels.'},
            {'name':'rg16f','gradientStorageBpp':4,'description':'Two float16 gradient channels, cast back to float32 for CPU model.'},
            {'name':'rg8_snorm','gradientStorageBpp':2,'description':'Two signed normalized 8-bit channels, quantized to [-127,127] over [-1,1].'},
            {'name':'rg8_unorm_half_bias','gradientStorageBpp':2,'description':'Naive UNORM8 encode g+0.5/decode q-0.5; code128 yields a nonzero residual and biases zero gradients.'},
            {'name':'rg8_unorm_zero_centered','gradientStorageBpp':2,'description':'Two UNORM8 channels encode round(gradient*255)+128; decode subtracts exact neutral code 128 and divides by 255. This preserves zero exactly; the representable range is slightly asymmetric.'},
            {'name':'derive_from_r8_mask','gradientStorageBpp':0,'description':'Recompute exact central difference from four neighboring R8 mask texels; adds four neighbor reads where composite evaluates gradient.'}],
        'results':rows,
        'limits':['CPU float32 model; no GPU format support, sampler precision, memory bandwidth, or timing measured.',
          'Per-pixel storage bytes omit cull/precompute writes and cache behavior.',
          'Direct derivative requires neighbor loads and identical edge addressing; it is not free just because it removes the gradient texture.',
          'Synthetic masks and the sample road are diagnostic scenes, not a production content distribution.']}
    (ROOT/'assets/gradient-storage-quality-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    names=list(morph.morphology_masks().keys())
    for strength,ax in zip(STRENGTHS,(axes[0,0],axes[1,0])):
        for variant in VARIANTS[1:]:
            selected=[r for r in rows if r['strengthPixels']==strength and r['variant']==variant]
            ax.plot([r['maskName'] for r in selected],[r['imageDifferenceVsRg32f']['maeRgbCode'] for r in selected],marker='o',label=variant)
        ax.set_title(f'Final image MAE vs RG32F · strength {strength:g}px'); ax.set_ylabel('RGB code value'); ax.tick_params(axis='x',rotation=35); ax.grid(True,alpha=.25); ax.legend(fontsize=7)
    selected=[r for r in rows if r['strengthPixels']==18 and r['maskName']=='road']
    axes[0,1].bar([r['variant'] for r in selected],[r['imageDifferenceVsRg32f']['changedPixelPercent'] for r in selected]); axes[0,1].set_title('Road · 18px changed pixels'); axes[0,1].tick_params(axis='x',rotation=30)
    axes[1,1].bar(['RG32F','RG16F','RG8 SNORM','UNORM half','UNORM zero','derive R8'],[8,4,2,2,2,0],color=['#476b8e','#5d9c78','#d4a64a','#b57db5','#7b64aa','#a55a56']); axes[1,1].set_title('Gradient texture storage B/pixel'); axes[1,1].set_ylabel('bytes / pixel')
    fig.savefig(ROOT/'assets/gradient-storage-quality-study.png',dpi=150)
    # Render reference + compact variant comparison for road and thin-wave masks.
    fig,axes=plt.subplots(2,6,figsize=(19,6),constrained_layout=True)
    for i,name in enumerate(('road','thin_waves')):
        for j,variant in enumerate(VARIANTS):
            ref,image=image_cases[(name,variant)]
            axes[i,j].imshow(image); axes[i,j].set_title(f'{name}: {variant}'); axes[i,j].axis('off')
    fig.savefig(ROOT/'assets/gradient-storage-render-comparison.png',dpi=150)
    print(json.dumps([r for r in rows if r['maskName']=='road' and r['strengthPixels']==18],indent=2))

if __name__=='__main__': main()
