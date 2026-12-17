#!/usr/bin/env python3
"""Study cross-layer color leakage when refracted UVs cross a depth edge."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import noise_resolution_quality_sweep as render
from gradient_resampling_order_study import metrics
from scipy.ndimage import distance_transform_edt

ROOT=Path(__file__).resolve().parents[1]
W,H=960,540

def make_scene():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGB'),dtype=np.float32)
    fg=Image.new('RGB',(W,H),(30,220,235));d=ImageDraw.Draw(fg)
    d.rectangle((420,165,612,375),fill=(245,72,55))
    d.rectangle((443,190,588,350),fill=(250,218,70))
    d.line((420,165,612,165),fill=(255,255,255),width=5)
    fg=np.asarray(fg,dtype=np.float32)
    mask=np.zeros((H,W),dtype=np.float32);mask[165:376,420:613]=1
    mask[:165]=0;mask[376:]=0
    # Interior sign shape approximates a foreground plane; background remains visible outside.
    scene=bg*(1-mask[...,None])+fg*mask[...,None]
    return bg,fg,mask,scene

def bilinear(image,dx,dy,labels=None,target_label=None,filter_cross=False):
    image=np.asarray(image,dtype=np.float32)
    if image.ndim==2:image=image[...,None]
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    sx=np.clip(xx+dx,0,W-1);sy=np.clip(yy+dy,0,H-1)
    x0=np.floor(sx).astype(int);y0=np.floor(sy).astype(int)
    x1=np.minimum(x0+1,W-1);y1=np.minimum(y0+1,H-1)
    fx=sx-x0;fy=sy-y0
    coords=[(y0,x0,(1-fx)*(1-fy)),(y0,x1,fx*(1-fy)),(y1,x0,(1-fx)*fy),(y1,x1,fx*fy)]
    out=np.zeros((H,W,image.shape[2]),dtype=np.float32);ws=np.zeros((H,W),dtype=np.float32)
    cross=np.zeros((H,W),dtype=np.float32)
    for y,x,w in coords:
        valid=np.ones((H,W),dtype=bool) if labels is None else (labels[y,x]==target_label)
        use=w*valid if filter_cross else w
        out+=image[y,x]*use[...,None];ws+=use
        if labels is not None:cross+=w*(~valid)
    out/=np.maximum(ws[...,None],1e-8)
    if filter_cross:
        empty=ws<=1e-8
        out[empty]=image[np.mgrid[0:H,0:W][0][empty],np.mgrid[0:H,0:W][1][empty]]
    return out, cross

def main():
    bg,fg,mask,scene=make_scene()
    yy,xx=np.mgrid[0:H,0:W]
    # Large horizontal atmospheric displacement crossing both vertical silhouette edges.
    envelope=np.exp(-.5*((yy-270)/105)**2)
    results=[];imgs={}
    for bgshift,fgshift in ((4.,1.),(8.,2.),(16.,4.)):
      dx=np.where(mask>0,fgshift,bgshift)*envelope
      dy=np.zeros_like(dx)
      label=mask.astype(np.uint8)
      naive,cross=bilinear(scene,dx,dy,label,label,False)
      # Edge-aware bilinear renormalizes only taps belonging to the current depth layer.
      aware,cross_aware_bg=bilinear(scene,dx,dy,label,0,True)
      # Run the same filter for foreground pixels and paste both layer classes.
      aware_fg,cross_aware_fg=bilinear(scene,dx,dy,label,1,True)
      cross_aware=np.where(mask>0,cross_aware_fg,cross_aware_bg)
      aware=np.where(mask[...,None]>0,aware_fg,aware)
      # Layer-separated reference: warp each plane independently, then composite a warped silhouette.
      bg_warp,_=bilinear(bg,np.full_like(dx,bgshift)*envelope,dy)
      fg_warp,_=bilinear(fg,np.full_like(dx,fgshift)*envelope,dy)
      mask_warp,_=bilinear(mask[...,None],np.full_like(dx,fgshift)*envelope,dy)
      mask_warp=mask_warp[...,0].clip(0,1)
      layered=bg_warp*(1-mask_warp[...,None])+fg_warp*mask_warp[...,None]
      edge=((mask>0)&(distance_transform_edt(mask>0)<=12))|((mask==0)&(distance_transform_edt(mask==0)<=12))
      def diff_stats(a,b):
        diff=np.abs(a-b)
        return {'maeRgbCode':float(diff.mean()),'rmseRgbCode':float(np.sqrt(np.mean(diff**2))),
                'maxRgbDifference':float(diff.max()),'changedPixels':int(np.any(diff>.5,axis=2).sum())}
      # Cross-layer sample weight in edge region; zero means no bilinear tap crossed layer labels.
      leak=float(cross[edge].mean())
      # Foreground/background boundary mismatch against separate-layer warp.
      rows={'backgroundShiftPx':bgshift,'foregroundShiftPx':fgshift,
        'naiveVsLayeredReference':diff_stats(naive,layered),
        'depthAwareBilinearVsLayeredReference':diff_stats(aware,layered),
        'meanCrossLayerBilinearWeightIn12pxEdgeBand':leak,
        'depthAwareRejectedCrossLayerWeight':float(cross_aware[edge].mean()),
        'edgeBandPixels':int(edge.sum())}
      results.append(rows);imgs[bgshift]=(naive,aware,layered)
    sheet=np.concatenate([np.concatenate(imgs[s],axis=1) for s in (4.,8.,16.)],axis=0).clip(0,255).astype(np.uint8)
    Image.fromarray(sheet,'RGB').save(ROOT/'assets/thermal-depth-edge-sampling-render.png')
    # Focus view: scene, current baseline, edge-aware sampler and layer reference at strongest shift.
    fig,axes=plt.subplots(1,4,figsize=(14,4),constrained_layout=True)
    for ax,img,title in zip(axes,[scene,*imgs[16.]],['Source scene','Naive composite warp','Depth-aware taps','Layer-separated reference']):
      ax.imshow(img.astype(np.uint8));ax.set_title(title);ax.axis('off')
    fig.savefig(ROOT/'assets/thermal-depth-edge-sampling-study.png',dpi=160)
    report={'study':'thermal-depth-edge-cross-layer-sampling','resolution':[W,H],
      'scene':'Road background with synthetic opaque sign panel on a separate foreground depth layer.',
      'method':'Displacement varies with target depth; compare direct bilinear sampling of composited RGB, same-label depth-aware bilinear taps, and independent per-layer warp/composite reference.',
      'displacementProfile':'Horizontal Gaussian envelope centered at y=270px, sigma=105px; paired background/foreground peak shifts 4/1, 8/2, and 16/4px.',
      'results':results,'limitations':['Synthetic opaque foreground panel and stylized background; not a calibrated real scene.','Depth-aware same-label filtering cannot synthesize disoccluded pixels; layer-separated reference uses known hidden foreground/background planes.','The tests isolate source-color cross-layer leakage; no GPU timing or shader implementation was measured.','Edge band is fixed at 12px and the displacement is an illustrative stress condition.']}
    (ROOT/'assets/thermal-depth-edge-sampling-study.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
