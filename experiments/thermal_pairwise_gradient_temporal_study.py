#!/usr/bin/env python3
"""Measure temporal rounding differences from exact pairwise index factoring."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import metrics

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540;AMBIENT=300.;NREF=2.77e-4
FOCAL=1200.;PATH=5.;PX_WORLD=8/FOCAL;PROJ=.9
FPS=60;FRAMES=31;SPEED=18.;MAX_RISE=80.

def make_rise(frame):
    shift=frame*SPEED/FPS
    x=(np.arange(W,dtype=np.float32)-W*.5-shift)*PX_WORLD
    y=(430-np.arange(H,dtype=np.float32))*PX_WORLD
    xx,yy=np.meshgrid(x,y);t=np.clip(yy/.08,0,1);ramp=t*t*(3-2*t)
    return (MAX_RISE*np.exp(-.5*(xx/.20)**2)*ramp*np.exp(-np.maximum(yy,0)/.8)).astype(np.float32)

def clamped_neighbors(a):
    left=np.concatenate((a[:,:1],a[:,:-1]),axis=1)
    right=np.concatenate((a[:,1:],a[:,-1:]),axis=1)
    up=np.concatenate((a[:1,:],a[:-1,:]),axis=0)
    down=np.concatenate((a[1:,:],a[-1:,:]),axis=0)
    return left,right,up,down

def direct_and_pairwise(rise):
    t=(AMBIENT+rise).astype(np.float32)
    tl,tr,tu,td=clamped_neighbors(t)
    nl=(1+NREF*AMBIENT/tl).astype(np.float32);nr=(1+NREF*AMBIENT/tr).astype(np.float32)
    nu=(1+NREF*AMBIENT/tu).astype(np.float32);nd=(1+NREF*AMBIENT/td).astype(np.float32)
    gx=.5*(nr-nl)/PX_WORLD;gy=.5*(nd-nu)/PX_WORLD
    a=(gx*FOCAL*PROJ*PATH,gy*FOCAL*PROJ*PATH)
    gx2=.5*NREF*AMBIENT*(tl-tr)/np.maximum(tl*tr,1.)/PX_WORLD
    gy2=.5*NREF*AMBIENT*(tu-td)/np.maximum(tu*td,1.)/PX_WORLD
    b=(gx2*FOCAL*PROJ*PATH,gy2*FOCAL*PROJ*PATH)
    t64=t.astype(np.float64)
    t64l,t64r,t64u,t64d=clamped_neighbors(t64)
    n64=1+float(NREF)*AMBIENT/t64
    n64l,n64r,n64u,n64d=clamped_neighbors(n64)
    gx64=.5*(n64r-n64l)/PX_WORLD;gy64=.5*(n64d-n64u)/PX_WORLD
    ref=(gx64*FOCAL*PROJ*PATH,gy64*FOCAL*PROJ*PATH)
    return a,b,ref

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    tracks={'four_index':[],'pairwise':[],'float64_reference':[]};supports=[];frame_image_metrics=[];direct_float64_image_metrics=[];pairwise_float64_image_metrics=[];mid_images={};mid_error=None
    for f in range(FRAMES):
      rise=make_rise(f);a,b,ref=direct_and_pairwise(rise);supports.append(rise>.01*MAX_RISE)
      tracks['four_index'].append(a);tracks['pairwise'].append(b);tracks['float64_reference'].append(ref)
      ia=render.image_sample_linear(bg,*a);ib=render.image_sample_linear(bg,*b)
      frame_image_metrics.append(metrics(ia,ib))
      ir=render.image_sample_linear(bg,*ref)
      direct_float64_image_metrics.append(metrics(ir,ia));pairwise_float64_image_metrics.append(metrics(ir,ib))
      if f==15:mid_images={'four_index':ia,'pairwise':ib};mid_error=np.hypot(b[0]-a[0],b[1]-a[1])
    absolute=[];increments=[];direct_ref_error=[];pair_ref_error=[];direct_temporal_ref=[];pair_temporal_ref=[]
    for f in range(FRAMES):
      a=tracks['four_index'][f];b=tracks['pairwise'][f]
      e=np.hypot(b[0]-a[0],b[1]-a[1]);absolute.append(e[supports[f]])
      ref=tracks['float64_reference'][f]
      direct_ref_error.append(np.hypot(a[0]-ref[0],a[1]-ref[1])[supports[f]])
      pair_ref_error.append(np.hypot(b[0]-ref[0],b[1]-ref[1])[supports[f]])
      if f:
        adx=a[0]-tracks['four_index'][f-1][0];ady=a[1]-tracks['four_index'][f-1][1]
        bdx=b[0]-tracks['pairwise'][f-1][0];bdy=b[1]-tracks['pairwise'][f-1][1]
        increments.append(np.hypot(bdx-adx,bdy-ady)[supports[f]|supports[f-1]])
        rdx=ref[0]-tracks['float64_reference'][f-1][0];rdy=ref[1]-tracks['float64_reference'][f-1][1]
        union=supports[f]|supports[f-1]
        direct_temporal_ref.append(np.hypot((adx-rdx),(ady-rdy))[union])
        pair_temporal_ref.append(np.hypot((bdx-rdx),(bdy-rdy))[union])
    absolute=np.concatenate(absolute);increments=np.concatenate(increments)
    direct_ref_error=np.concatenate(direct_ref_error);pair_ref_error=np.concatenate(pair_ref_error)
    direct_temporal_ref=np.concatenate(direct_temporal_ref);pair_temporal_ref=np.concatenate(pair_temporal_ref)
    report={'study':'thermal-pairwise-index-gradient-temporal-rounding','resolution':[W,H],
      'motion':{'fps':FPS,'frames':FRAMES,'speedPixelsPerSecond':SPEED,'pixelsPerFrame':SPEED/FPS},
      'highPrecisionReference':'Float64 exact n(T) and central difference, evaluated on the same FP32 temperature samples for each frame.',
      'result':{'displacementDifferencePx':{'p95':float(np.percentile(absolute,95)),'p99':float(np.percentile(absolute,99)),'max':float(absolute.max())},
        'fourIndexVsFloat64ReferencePx':{'p95':float(np.percentile(direct_ref_error,95)),'p99':float(np.percentile(direct_ref_error,99)),'max':float(direct_ref_error.max())},
        'pairwiseVsFloat64ReferencePx':{'p95':float(np.percentile(pair_ref_error,95)),'p99':float(np.percentile(pair_ref_error,99)),'max':float(pair_ref_error.max())},
        'temporalIncrementResidualPx':{'p95':float(np.percentile(increments,95)),'p99':float(np.percentile(increments,99)),'max':float(increments.max())},
        'fourIndexTemporalResidualVsFloat64Px':{'p95':float(np.percentile(direct_temporal_ref,95)),'p99':float(np.percentile(direct_temporal_ref,99)),'max':float(direct_temporal_ref.max())},
        'pairwiseTemporalResidualVsFloat64Px':{'p95':float(np.percentile(pair_temporal_ref,95)),'p99':float(np.percentile(pair_temporal_ref,99)),'max':float(pair_temporal_ref.max())},
        'fourIndexFrameImageMaeVsFloat64P95':float(np.percentile([m['maeRgbCode'] for m in direct_float64_image_metrics],95)),
        'pairwiseFrameImageMaeVsFloat64P95':float(np.percentile([m['maeRgbCode'] for m in pairwise_float64_image_metrics],95)),
        'frameImageMaeCodeP95':float(np.percentile([m['maeRgbCode'] for m in frame_image_metrics],95)),
        'frameImageMaxDifferenceP95':float(np.percentile([m['maxRgbDifference'] for m in frame_image_metrics],95)),
        'midFrameImageDifference':frame_image_metrics[15]},
      'limitations':['Pairwise reciprocal identity is algebraically exact; FP32 pairwise form is compared to a higher-precision evaluator on the same sampled temperatures.','One smooth translating plume/background only; no turbulent evolution or subjective flicker judgment.','CPU float32 arithmetic is not GPU ISA execution or timing.','Active support is deltaT > 1% max rise; temporal error uses union across adjacent frame supports.']}
    (ROOT/'assets/thermal-pairwise-gradient-temporal-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
    labels=['Four-index','Pairwise identity']
    field_p95=[np.percentile(direct_ref_error,95),np.percentile(pair_ref_error,95)]
    time_p95=[np.percentile(direct_temporal_ref,95),np.percentile(pair_temporal_ref,95)]
    axes[0].bar(labels,field_p95,color=['#b87942','#4f7f9d']);axes[0].set_yscale('log');axes[0].set_ylabel('Displacement error p95 (px, log)');axes[0].set_title('Against float64 reference')
    axes[1].bar(labels,time_p95,color=['#b87942','#4f7f9d']);axes[1].set_yscale('log');axes[1].set_ylabel('Temporal increment residual p95 (px, log)');axes[1].set_title('31 frame motion')
    fig.savefig(ROOT/'assets/thermal-pairwise-gradient-temporal-study.png',dpi=160)
    Image.fromarray(np.concatenate([mid_images['four_index'],mid_images['pairwise']],axis=1).astype(np.uint8),'RGB').save(ROOT/'assets/thermal-pairwise-gradient-temporal-render.png')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
