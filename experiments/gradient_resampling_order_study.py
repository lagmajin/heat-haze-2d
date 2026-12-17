#!/usr/bin/env python3
"""Compare heat-gradient resampling order for reduced-resolution mask textures."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
import mask_morphology_tile_study as morph
import output_roi_safety_study as roi
import noise_resolution_quality_sweep as render

ROOT=Path(__file__).resolve().parents[1]
FACTORS=(1,2,4,8)
STRENGTHS=(8.0,18.0)
TIME,SCALE,DEPTH_WEIGHT,LENS_MIX=1.2,28.0,.65,.5

def resize_linear(image, width, height):
    """Pixel-center-aligned clamp bilinear resize; supports HxW or HxWxC arrays."""
    a=np.asarray(image,dtype=np.float32)
    src_h,src_w=a.shape[:2]
    x=np.clip((np.arange(width,dtype=np.float32)+.5)*(src_w/width)-.5,0,src_w-1)
    y=np.clip((np.arange(height,dtype=np.float32)+.5)*(src_h/height)-.5,0,src_h-1)
    x0=np.floor(x).astype(np.int32); y0=np.floor(y).astype(np.int32)
    x1=np.minimum(x0+1,src_w-1); y1=np.minimum(y0+1,src_h-1)
    fx=(x-x0).reshape((1,width)+((1,) if a.ndim==3 else ()))
    fy=(y-y0).reshape((height,1)+((1,) if a.ndim==3 else ()))
    top=a[y0[:,None],x0[None,:]]*(1-fx)+a[y0[:,None],x1[None,:]]*fx
    bottom=a[y1[:,None],x0[None,:]]*(1-fx)+a[y1[:,None],x1[None,:]]*fx
    return top*(1-fy)+bottom*fy

def gradient(field, spacing=1.0):
    gx=np.empty_like(field,dtype=np.float32); gy=np.empty_like(field,dtype=np.float32)
    gx[:,1:-1]=(field[:,2:]-field[:,:-2])*.5/spacing
    gx[:,0]=(field[:,1]-field[:,0])/spacing; gx[:,-1]=(field[:,-1]-field[:,-2])/spacing
    gy[1:-1]=(field[2:]-field[:-2])*.5/spacing
    gy[0]=(field[1]-field[0])/spacing; gy[-1]=(field[-1]-field[-2])/spacing
    return gx,gy

def boundary_metrics(reference, candidate):
    rb=reference>0.5; cb=candidate>0.5
    def boundary(m):
      return m & ~(np.roll(m,1,0)&np.roll(m,-1,0)&np.roll(m,1,1)&np.roll(m,-1,1))
    re,ce=boundary(rb),boundary(cb)
    to_ref=distance_transform_edt(~re)[ce] if ce.any() else np.array([0.0])
    to_candidate=distance_transform_edt(~ce)[re] if re.any() else np.array([0.0])
    dist=np.concatenate((to_ref,to_candidate))
    inter=np.logical_and(rb,cb).sum(); union=np.logical_or(rb,cb).sum()
    return {'threshold':0.5,'maskIoU':float(inter/union) if union else 1.0,
      'symmetricBoundaryDistancePx':{'mean':float(dist.mean()),'p95':float(np.percentile(dist,95)),'max':float(dist.max())}}

def metrics(a,b):
    d=np.abs(a.astype(np.int16)-b.astype(np.int16)); changed=np.any(d>0,axis=2)
    return {'changedPixels':int(changed.sum()),'changedPercent':float(changed.mean()*100),
      'maeRgbCode':float(d.mean()),'rmseRgbCode':float(np.sqrt(np.mean(d.astype(np.float64)**2))),
      'maxRgbDifference':int(d.max())}

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    dep=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    depth_scale=1-DEPTH_WEIGHT*(1-(.34+.66*dep))
    h,w=bg.shape[:2]; morph.WIDTH,morph.HEIGHT=w,h
    masks=morph.morphology_masks(); rows=[]; images={}
    for name,mask8 in masks.items():
      heat=mask8.astype(np.float32)/255
      gx,gy=gradient(heat)
      support=(heat>0)|(gx!=0)|(gy!=0)
      for factor in FACTORS:
        lw,lh=w//factor,h//factor
        low_heat=resize_linear(heat,lw,lh)
        reconstructed_heat=resize_linear(low_heat,w,h)
        low_gx,low_gy=gradient(low_heat,spacing=float(factor))
        grad_after=np.stack((resize_linear(low_gx,w,h),resize_linear(low_gy,w,h)),axis=-1)
        low_full_gx=resize_linear(gx,lw,lh)
        low_full_gy=resize_linear(gy,lw,lh)
        grad_before=np.stack((resize_linear(low_full_gx,w,h),resize_linear(low_full_gy,w,h)),axis=-1)
        ref_img_dx={}; ref_dy={}
        for strength in STRENGTHS:
          ref_dx,ref_dy=roi.displacements(heat,depth_scale,gx,gy,strength,SCALE,TIME)
          ref_img=render.image_sample_linear(bg,ref_dx,ref_dy)
          for method,grad in (('downsample_heat_then_derive',grad_after),('derive_then_downsample_gradient',grad_before)):
            dx,dy=roi.displacements(reconstructed_heat,depth_scale,grad[...,0],grad[...,1],strength,SCALE,TIME)
            out=render.image_sample_linear(bg,dx,dy)
            err=np.hypot(dx-ref_dx,dy-ref_dy)[support]
            # Translate a 0.5 mask threshold into signed edge displacement from the original mask.
            rows.append({'maskName':name,'factor':factor,'strengthPixels':strength,'method':method,
              'inputResolution':[lw,lh],'supportPixels':int(support.sum()),
              'displacementErrorPx':{'mean':float(err.mean()),'p95':float(np.percentile(err,95)),'p99':float(np.percentile(err,99)),'max':float(err.max())},
              'imageDifferenceVsFullResolution':metrics(ref_img,out),
              'gradientMeanAbsError':float(np.mean(np.abs(grad-np.stack((gx,gy),axis=-1)))),
              'heatMaskBoundaryVsSource':boundary_metrics(heat,reconstructed_heat),
              'nominalHeatGradientBytesAtInputResolution':lw*lh*(1+8)})
            if name in ('road','thin_waves') and strength==18 and factor in (2,4,8):
              images[(name,factor,method)]=out
    report={'study':'heat-mask-gradient-resampling-order','resolution':[w,h],
      'factors':list(FACTORS),'strengthsPixels':list(STRENGTHS),'fixedTimeSeconds':TIME,
      'noiseScalePixels':SCALE,'depthWeight':DEPTH_WEIGHT,'lensMix':LENS_MIX,
      'methods':{
        'downsample_heat_then_derive':'Bilinearly resample mask to reduced dimensions, compute central difference there divided by scale factor to express gradient per output pixel, then bilinearly reconstruct heat and gradient.',
        'derive_then_downsample_gradient':'Compute source-resolution central difference, bilinearly resample heat and gradient independently to reduced dimensions, then reconstruct both. Gradient remains in source/output pixel units.'},
      'resampling':'Pixel-center aligned clamp bilinear interpolation in float32; no R8 re-quantization after resize.',
      'results':rows,
      'limits':['CPU image model with one background/depth scene; synthetic masks are diagnostic morphologies.','No GPU sampler precision, hardware texture filtering, aliasing, or timestamp measured.','Upsampling heat and gradients independently approximates texture sampling; actual SRV coordinate conventions and mip selection must match.','Storage bytes count R8-equivalent heat plus RG32F gradient at reduced resolution; do not include source, depth, output, or filtering costs.']}
    (ROOT/'assets/gradient-resampling-order-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    for ax,name in zip(axes,('road','thin_waves')):
      for method in ('downsample_heat_then_derive','derive_then_downsample_gradient'):
        selected=[r for r in rows if r['maskName']==name and r['strengthPixels']==18 and r['method']==method]
        ax.plot([r['factor'] for r in selected],[r['displacementErrorPx']['p95'] for r in selected],marker='o',label=method)
      ax.set_title(name); ax.set_xscale('log',base=2); ax.set_xticks(FACTORS,labels=[str(x) for x in FACTORS]); ax.set_xlabel('Resolution reduction factor'); ax.set_ylabel('Displacement error p95 (px)'); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.savefig(ROOT/'assets/gradient-resampling-order-study.png',dpi=160)
    fig,axes=plt.subplots(2,7,figsize=(19,6),constrained_layout=True)
    for i,name in enumerate(('road','thin_waves')):
      for j,factor in enumerate((1,2,4,8)):
        if factor==1:
          mask=masks[name].astype(np.float32)/255; xg,yg=gradient(mask)
          dx,dy=roi.displacements(mask,depth_scale,xg,yg,18,SCALE,TIME)
          out=render.image_sample_linear(bg,dx,dy)
        else: out=images[(name,factor,'downsample_heat_then_derive')]
        axes[i,j].imshow(out); axes[i,j].set_title(f'{name} · 1/{factor}'); axes[i,j].axis('off')
      for j,method in enumerate(('downsample_heat_then_derive','derive_then_downsample_gradient'),start=4):
        axes[i,j].imshow(images[(name,4,method)]); axes[i,j].set_title(f'{name} · {method[:12]}'); axes[i,j].axis('off')
      axes[i,6].imshow(masks[name],cmap='gray',vmin=0,vmax=255); axes[i,6].set_title(f'{name} mask'); axes[i,6].axis('off')
    fig.savefig(ROOT/'assets/gradient-resampling-render-comparison.png',dpi=140)
    for name in masks:
      print('\n'+name)
      for factor in (1,2,4,8):
        if factor==1: continue
        pair=[r for r in rows if r['maskName']==name and r['factor']==factor and r['strengthPixels']==18]
        print(factor,[(r['method'],round(r['displacementErrorPx']['p95'],4),round(r['imageDifferenceVsFullResolution']['maeRgbCode'],5),r['imageDifferenceVsFullResolution']['changedPixels']) for r in pair])

if __name__=='__main__': main()
