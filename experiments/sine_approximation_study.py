#!/usr/bin/env python3
"""Compare exact HLSL sin with degree-7/9 range-reduced polynomial variants."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import subprocess
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linprog
import mask_morphology_tile_study as morph
import noise_resolution_quality_sweep as render

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540
FPS,DURATION=60,2.0
SCALES=(12.0,28.0,50.0)
STRENGTHS=(8.0,18.0)
TIME_FINAL=1.2
DEPTH_WEIGHT,LENS_MIX,LENS_GAIN=.65,.5,36.0
VARIANTS=(0,7,9)


def sin_variant(x,degree):
    x=np.asarray(x,dtype=np.float32)
    if degree==0: return np.sin(x).astype(np.float32)
    inv=np.float32(0.15915494309189535); twopi=np.float32(6.283185307179586)
    pi=np.float32(3.141592653589793); halfpi=np.float32(1.570796326794897)
    wrapped=x-twopi*np.floor(x*inv+np.float32(.5))
    absolute=np.abs(wrapped)
    folded=np.where(absolute>halfpi,pi-absolute,absolute).astype(np.float32)
    z=folded*folded
    if degree==7:
        p=np.float32(.999996615891125)+z*(np.float32(-.166648283779685)+z*(np.float32(.0083063252003073)-z*np.float32(.000183636534159)))
    else:
        p=np.float32(.999999976466414)+z*(np.float32(-.16666647577746)+z*(np.float32(.00833289904134553)+z*(np.float32(-.000198008569357463)+z*np.float32(.00000259041671721725))))
    sign=np.where(wrapped<0,np.float32(-1),np.float32(1))
    return sign*folded*p


def noise_field(x,y,heat,mask,scale,time,degree):
    ns=max(.45,scale/28.0)
    flow_y=np.float32(time*34.0)*heat
    nx=x/np.float32(ns); ny=y-flow_y; phase=np.float32(time*1.25)
    a1=nx*np.float32(.017)+ny*np.float32(.011)+phase
    a2=nx*np.float32(.043)-ny*np.float32(.019)-phase*np.float32(.72)
    a3=nx*np.float32(.009)+ny*np.float32(.038)+phase*np.float32(1.31)
    ay=x*np.float32(.025)+np.float32(time*1.8)
    s1=sin_variant(a1,degree); s2=sin_variant(a2,degree); s3=sin_variant(a3,degree); sy=sin_variant(ay,degree)
    smooth=s1+np.float32(.55)*s2+np.float32(.27)*s3
    dx=np.clip(smooth*mask,-1,1).astype(np.float32)
    dy=np.clip(sy*np.float32(.12)*mask,-1,1).astype(np.float32)
    return dx,dy,(a1,a2,a3,ay)


def gradient(mask8):
    f=mask8.astype(np.float32)/255
    gx=np.zeros_like(f); gy=np.zeros_like(f)
    gx[:,1:-1]=(f[:,2:]-f[:,:-2])*.5; gx[:,0]=(f[:,1]-f[:,0])*.5; gx[:,-1]=(f[:,-1]-f[:,-2])*.5
    gy[1:-1]=(f[2:]-f[:-2])*.5; gy[0]=(f[1]-f[0])*.5; gy[-1]=(f[-1]-f[-2])*.5
    return f,gx,gy


def make_displacement(heat,depth,gx,gy,background,scale,strength,time,degree):
    y,x=np.mgrid[0:H,0:W].astype(np.float32)
    dscale=1-DEPTH_WEIGHT*(1-(.34+.66*depth))
    mask=heat*dscale
    nxd,nyd,args=noise_field(x,y,heat,mask,scale,time,degree)
    dxg,dyg=gx*dscale,gy*dscale
    length=np.hypot(dxg,dyg)
    amp=np.clip(length*LENS_GAIN,0,1)
    lx=np.divide(dxg,length,out=np.zeros_like(dxg),where=length>1e-8)*amp
    ly=np.divide(dyg,length,out=np.zeros_like(dyg),where=length>1e-8)*amp
    dx=strength*((1-LENS_MIX)*nxd+LENS_MIX*lx)
    dy=strength*((1-LENS_MIX)*nyd+LENS_MIX*ly)
    return dx.astype(np.float32),dy.astype(np.float32),args


def image_metrics(reference,candidate):
    d=np.abs(reference.astype(np.int16)-candidate.astype(np.int16)); changed=np.any(d!=0,axis=2)
    return {'changedPixels':int(changed.sum()),'changedPixelPercent':float(changed.mean()*100),
       'maeRgbCode':float(d.mean()),'rmseRgbCode':float(np.sqrt(np.mean(d.astype(np.float64)**2))),
       'maxRgbDifference':int(d.max())}


def summarize(v):
    a=np.asarray(v,dtype=np.float64)
    return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),
      'p99':float(np.percentile(a,99)),'max':float(a.max())}


def compile_variants():
    dxc=ROOT/'.tools/dxc/bin/dxc'; dxv=ROOT/'.tools/dxc/bin/dxv'
    if not dxc.exists(): return [],'DXC missing; build skipped.'
    version=subprocess.run([str(dxc),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    outdir=ROOT/'assets/sine-approx-shader-variants'; outdir.mkdir(exist_ok=True)
    rows=[]
    for degree in VARIANTS:
      for backend,opts,suffix in (('dxil',[],'.dxil'),('spirv',['-spirv','-fspv-target-env=vulkan1.2','-DHEAT_HAZE_VULKAN=1'],'.spv')):
        out=outdir/f'heat_haze_tile_composite-sin{degree}{suffix}'
        asm=outdir/f'heat_haze_tile_composite-sin{degree}.ll'
        cmd=[str(dxc),*opts,'-D','HEAT_TILE_EDGE=16','-D',f'HEAT_HAZE_FAST_SIN_DEGREE={degree}',
             '-T','cs_6_0','-E','CSMain','-O3','-Fo',str(out),f'shaders/heat_haze_tile_composite.hlsl']
        if backend=='dxil': cmd += ['-Fc',str(asm)]
        subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        validator='not available'; op_counts={}
        if backend=='dxil' and dxv.exists():
          subprocess.run([str(dxv),str(out)],cwd=ROOT,check=True,capture_output=True,text=True)
          validator='passed'
          text=asm.read_text()
          comments=re.findall(r'call[^\n]*; ([A-Za-z0-9_]+)\(',text)
          op_counts=dict(sorted(Counter(comments).items()))
        data=out.read_bytes()
        rows.append({'sinDegree':degree,'backend':backend,'bytes':len(data),
          'sha256':hashlib.sha256(data).hexdigest(),'path':str(out.relative_to(ROOT)),
          'dxilValidator':validator if backend=='dxil' else None,
          'dxilOperationCallsites':op_counts if backend=='dxil' else None})
        if asm.exists(): asm.unlink()
    return rows,version


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    masks=morph.morphology_masks(); morph.WIDTH,morph.HEIGHT=W,H
    mask_rows=[]; temporal_rows=[]; image_panels={}
    # Full frame 0..2s at 60 fps; temporal sensitivity uses the road mask.
    road= masks['road']; heat,gx,gy=gradient(road)
    hot=(heat>0); y,x=np.mgrid[0:H,0:W].astype(np.float32)
    for scale in SCALES:
      for strength in STRENGTHS:
       error_by_degree={7:[],9:[]}; temporal_by_degree={7:[],9:[]}; sin_error_by_degree={7:[],9:[]}
       prev={0:None,7:None,9:None}
       for frame in range(int(DURATION*FPS)+1):
        time=frame/FPS
        current={}
        for degree in VARIANTS:
          dx,dy,args=make_displacement(heat,depth,gx,gy,bg,scale,strength,time,degree)
          current[degree]=(dx[hot],dy[hot])
          if degree in (7,9):
            rx,ry= current[0]
            cx,cy=current[degree]
            error_by_degree[degree].append(np.hypot(cx-rx,cy-ry))
            argerr=np.maximum.reduce([np.abs(sin_variant(a,degree)-np.sin(a).astype(np.float32))[hot] for a in args])
            sin_error_by_degree[degree].append(argerr)
            if prev[degree] is not None and prev[0] is not None:
              p0x,p0y=prev[0]; p1x,p1y=prev[degree]
              temporal_by_degree[degree].append(np.hypot((cx-p1x)-(rx-p0x),(cy-p1y)-(ry-p0y)))
        prev=current.copy()
       if abs(frame/FPS-TIME_FINAL)<1e-6:
        for degree in VARIANTS:
          dx,dy,_=make_displacement(heat,depth,gx,gy,bg,scale,strength,TIME_FINAL,degree)
          img=render.image_sample_linear(bg,dx,dy)
          if scale==28 and strength==18:
           image_panels[(degree,'road')]=img
       for degree in (7,9):
        err=np.concatenate(error_by_degree[degree]); terr=np.concatenate(temporal_by_degree[degree]); serr=np.concatenate(sin_error_by_degree[degree])
        temporal_rows.append({'mask':'road','noiseScalePixels':scale,'strengthPixels':strength,'frames':int(DURATION*FPS)+1,
          'frameRate':FPS,'degree':degree,'sinApproximationError':summarize(serr),
          'displacementErrorPx':summarize(err),'frameToFrameDisplacementErrorPx':summarize(terr)})
    # Final output images for all six mask shapes at the primary 1.2 s condition.
    for name,mask8 in masks.items():
      heat,gx,gy=gradient(mask8)
      for scale in SCALES:
       for strength in STRENGTHS:
        reference=None
        for degree in VARIANTS:
          dx,dy,_=make_displacement(heat,depth,gx,gy,bg,scale,strength,TIME_FINAL,degree)
          image=render.image_sample_linear(bg,dx,dy)
          if degree==0:
            reference=image
          else:
            m=image_metrics(reference,image)
            mask_rows.append({'maskName':name,'noiseScalePixels':scale,'strengthPixels':strength,
               'timeSeconds':TIME_FINAL,'sinDegree':degree,'imageDifferenceVsExact':m})
          if scale==28 and strength==18: image_panels[(degree,name)]=image
    # Per-argument approximation error over 1M values spanning actual phases and extra range.
    # Fit odd polynomials against worst-case absolute error on the folded domain.
    fit_x=np.linspace(0,np.pi/2,100001)
    fitted_coefficients={}
    for degree in (7,9):
      terms=(degree+1)//2
      design=np.stack([fit_x**(2*i+1) for i in range(terms)],axis=1)
      constraints=np.concatenate([np.c_[design,-np.ones(len(fit_x))],np.c_[-design,-np.ones(len(fit_x))]])
      bounds=np.r_[np.sin(fit_x),-np.sin(fit_x)]
      fit=linprog([0]*terms+[1],A_ub=constraints,b_ub=bounds,bounds=[(None,None)]*terms+[(0,None)],
        method='highs',options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
      fitted_coefficients[str(degree)]={'coefficients':fit.x[:-1].tolist(),'sampledMaximumError':float(fit.fun)}
    # HeatHaze's composite phases are unbounded products of user parameters.
    # Check the normal phase envelope and deliberately hostile large arguments.
    argument_errors={}
    for lo,hi,count,label in ((-64,64,1_000_001,'normal'),(-1e4,1e4,1_000_001,'wide'),(-1e6,1e6,1_000_001,'extreme')):
      argument_test=np.linspace(lo,hi,count,dtype=np.float32)
      argument_errors[label]={'radians':[lo,hi],'samples':count,
        'variants':{str(d):summarize(np.abs(sin_variant(argument_test,d)-np.sin(argument_test).astype(np.float32))) for d in (7,9)}}
    shader_build,compiler=compile_variants()
    report={'study':'heat-haze-periodic-sine-approximation','resolution':{'width':W,'height':H},
      'parameters':{'fps':FPS,'durationSeconds':DURATION,'frames':int(DURATION*FPS)+1,
        'scalesPixels':list(SCALES),'strengthsPixels':list(STRENGTHS),'depthWeight':DEPTH_WEIGHT,
        'lensMix':LENS_MIX,'fixedImageTimeSeconds':TIME_FINAL},
      'variants':[{'degree':0,'name':'exact_sin','callsPerActivePixel':4},
        {'degree':7,'name':'range-reduced Taylor polynomial degree 7','callsPerActivePixel':0},
        {'degree':9,'name':'range-reduced Taylor polynomial degree 9','callsPerActivePixel':0}],
      'rangeTests':argument_errors,'minimaxFitsOnFoldedInterval':fitted_coefficients,
      'temporalResults':temporal_rows,'imageResults':mask_rows,
      'shaderBuild':{'compiler':compiler,'variants':shader_build},
      'method':'HLSL formula range-reduces to [-pi,pi], folds to [-pi/2,pi/2], then evaluates odd polynomial coefficients fit by linear-program minimax approximation. CPU float32 field and linear-light image model compared with NumPy sin reference.',
      'limits':['Polynomial removes explicit sin callsites but adds range reduction, floor, abs, selection, and multiply-add operations; instruction count does not establish speed.',
        'No GPU output, SFU utilization, occupancy, compiler lowering, or timestamp measurement.',
        'Synthetic masks and procedural road texture; motion/temporal metrics are not perceptual judgments.',
        'The final comparison uses one fixed road image and 8-bit sRGB output; other assets and larger displacements may reveal different pixel changes.']}
    (ROOT/'assets/sine-approximation-study.json').write_text(json.dumps(report,indent=2)+'\n')
    # Contact sheet for exact and approximate images, road plus thin waves.
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for r,name in enumerate(('road','thin_waves')):
      for c,degree in enumerate(VARIANTS):
       axes[r,c].imshow(image_panels[(degree,name)]); axes[r,c].set_title(f'{name} · degree {degree}' if degree else f'{name} · exact sin'); axes[r,c].axis('off')
    fig.savefig(ROOT/'assets/sine-approximation-render-comparison.png',dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for degree in (7,9):
      rows=[r for r in temporal_rows if r['degree']==degree]
      axes[0].plot([r['noiseScalePixels'] for r in rows],[r['displacementErrorPx']['p95'] for r in rows],marker='o',label=f'degree {degree}')
      axes[1].plot([r['noiseScalePixels'] for r in rows],[r['frameToFrameDisplacementErrorPx']['p95'] for r in rows],marker='o',label=f'degree {degree}')
    axes[0].set_title('Displacement error p95 · 60 fps'); axes[0].set_ylabel('pixels')
    axes[1].set_title('Frame-delta error p95 · 60 fps'); axes[1].set_ylabel('pixels')
    for ax in axes: ax.set_xlabel('Noise scale (px)'); ax.set_xscale('log',base=2); ax.set_xticks(SCALES,labels=[str(x) for x in SCALES]); ax.grid(True,alpha=.25); ax.legend(frameon=False)
    fig.savefig(ROOT/'assets/sine-approximation-temporal-study.png',dpi=160)
    print(json.dumps({'rangeTests':argument_errors,'temporalResults':temporal_rows,
      'worstImageDiff':{str(d):max(r['imageDifferenceVsExact']['maeRgbCode'] for r in mask_rows if r['sinDegree']==d) for d in (7,9)},
      'shaderBuild':shader_build},indent=2))

if __name__=='__main__': main()
