#!/usr/bin/env python3
"""Render labeled component/depth comparisons and per-region displacement metrics."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import noise_resolution_quality_sweep as render

ROOT=Path(__file__).resolve().parents[1]
TIME, SCALE, STRENGTH, DEPTH_WEIGHT=1.2,28.0,18.0,.65
LENS_GAIN,LENS_MIX=36.0,.5


def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    heat=np.asarray(Image.open(ROOT/'assets/sample-road-heat-mask.png').convert('L'),dtype=np.float32)/255
    depth=np.asarray(Image.open(ROOT/'assets/sample-road-depth.png').convert('L'),dtype=np.float32)/255
    h,w=heat.shape; yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    gx=np.zeros_like(heat); gy=np.zeros_like(heat)
    gx[:,1:-1]=(heat[:,2:]-heat[:,:-2])*.5; gx[:,0]=(heat[:,1]-heat[:,0])*.5; gx[:,-1]=(heat[:,-1]-heat[:,-2])*.5
    gy[1:-1]=(heat[2:]-heat[:-2])*.5; gy[0]=heat[1]-heat[0]; gy[-1]=heat[-1]-heat[-2]
    dscale=1-DEPTH_WEIGHT*(1-(.34+.66*depth)); mask=heat*dscale
    gx*=dscale; gy*=dscale
    gradlen=np.hypot(gx,gy); amp=np.clip(gradlen*LENS_GAIN,0,1)
    lx=np.divide(gx,gradlen,out=np.zeros_like(gx),where=gradlen>1e-8)*amp
    ly=np.divide(gy,gradlen,out=np.zeros_like(gy),where=gradlen>1e-8)*amp
    nx,ny=render.noise_field(xx,yy,heat,np.ones_like(heat),SCALE,TIME)
    noise_dx=STRENGTH*np.clip(nx*mask,-1,1); noise_dy=STRENGTH*np.clip(ny*mask,-1,1)
    lens_dx=STRENGTH*lx; lens_dy=STRENGTH*ly
    combined_dx=(1-LENS_MIX)*noise_dx+LENS_MIX*lens_dx
    combined_dy=(1-LENS_MIX)*noise_dy+LENS_MIX*lens_dy
    layers={
      'Original background':(np.zeros_like(heat),np.zeros_like(heat)),
      'Noise only':(noise_dx,noise_dy),
      'Contour lens only':(lens_dx,lens_dy),
      '50:50 combined':(combined_dx,combined_dy),
    }
    images={name:render.image_sample_linear(bg,dx,dy) for name,(dx,dy) in layers.items()}
    # Depth mask comparison using identical combined field inputs.
    no_depth_scale=np.ones_like(heat)
    no_depth_nx,no_depth_ny=render.noise_field(xx,yy,heat,np.ones_like(heat),SCALE,TIME)
    # Keep gradient direction/gain formulation consistent while removing depth scaling.
    base_gx=np.zeros_like(heat); base_gy=np.zeros_like(heat)
    base_heat=np.asarray(Image.open(ROOT/'assets/sample-road-heat-mask.png').convert('L'),dtype=np.float32)/255
    base_gx[:,1:-1]=(base_heat[:,2:]-base_heat[:,:-2])*.5; base_gx[:,0]=(base_heat[:,1]-base_heat[:,0])*.5; base_gx[:,-1]=(base_heat[:,-1]-base_heat[:,-2])*.5
    base_gy[1:-1]=(base_heat[2:]-base_heat[:-2])*.5; base_gy[0]=base_heat[1]-base_heat[0]; base_gy[-1]=base_heat[-1]-base_heat[-2]
    base_len=np.hypot(base_gx,base_gy); base_amp=np.clip(base_len*LENS_GAIN,0,1)
    base_lx=np.divide(base_gx,base_len,out=np.zeros_like(base_gx),where=base_len>1e-8)*base_amp
    base_ly=np.divide(base_gy,base_len,out=np.zeros_like(base_gy),where=base_len>1e-8)*base_amp
    no_depth_dx=STRENGTH*((1-LENS_MIX)*np.clip(no_depth_nx*base_heat,-1,1)+LENS_MIX*base_lx)
    no_depth_dy=STRENGTH*((1-LENS_MIX)*np.clip(no_depth_ny*base_heat,-1,1)+LENS_MIX*base_ly)
    images['Depth weight 0%']=render.image_sample_linear(bg,no_depth_dx,no_depth_dy)
    images['Depth weight 65%']=images['50:50 combined']
    displacement_layers=dict(layers)
    displacement_layers['Depth weight 0%']=(no_depth_dx,no_depth_dy)
    displacement_layers['Depth weight 65%']=(combined_dx,combined_dy)
    support=(heat>0)|(base_gx!=0)|(base_gy!=0)
    rows=[]
    ref=images['Original background']
    for name,image in images.items():
      delta=np.abs(image.astype(np.int16)-ref.astype(np.int16))
      dx,dy=displacement_layers.get(name,(np.zeros_like(heat),np.zeros_like(heat)))
      mag=np.hypot(dx,dy)
      rows.append({'variant':name,'changedPixels':int(np.any(delta!=0,axis=2).sum()),
        'maeRgbCode':float(delta.mean()),'maxRgbDifference':int(delta.max()),
        'displacementMagnitudePx':{'meanOnSupport':float(mag[support].mean()),
          'p95OnSupport':float(np.percentile(mag[support],95)),'maxOnSupport':float(mag[support].max())}})
    # labeled 3x2 contact sheet with shared display scale
    try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    except OSError: font=ImageFont.load_default()
    thumb_w,thumb_h=480,270; pad=18; label_h=34
    sheet=Image.new('RGB',(pad+2*(thumb_w+pad),pad+3*(thumb_h+label_h+pad)),(18,22,25))
    draw=ImageDraw.Draw(sheet)
    order=['Original background','Noise only','Contour lens only','50:50 combined','Depth weight 0%','Depth weight 65%']
    for i,name in enumerate(order):
      x=pad+(i%2)*(thumb_w+pad); y=pad+(i//2)*(thumb_h+label_h+pad)
      thumb=Image.fromarray(images[name]).resize((thumb_w,thumb_h),Image.Resampling.LANCZOS)
      sheet.paste(thumb,(x,y)); draw.text((x,y+thumb_h+6),name,font=font,fill=(240,240,240))
    sheet.save(ROOT/'assets/heat-haze-component-render-sheet.png')
    report={'study':'heat-haze-component-render-sheet','resolution':{'width':w,'height':h},
      'parameters':{'timeSeconds':TIME,'noiseScalePixels':SCALE,'strengthPixels':STRENGTH,
        'depthWeight':DEPTH_WEIGHT,'lensGain':LENS_GAIN,'lensMix':LENS_MIX},
      'variants':rows,'renderSheet':'assets/heat-haze-component-render-sheet.png',
      'limits':['CPU float32 displacement and linear-light image model; not GPU execution or timing.',
        'Sample road/depth/mask are procedural study assets rather than captured footage or measured depth.',
        'Changed-pixel and RGB code differences measure output change, not perceptual quality.']}
    (ROOT/'assets/heat-haze-component-render-sheet.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(rows,indent=2))

if __name__=='__main__': main()
