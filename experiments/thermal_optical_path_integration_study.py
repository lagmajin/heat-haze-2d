#!/usr/bin/env python3
"""Thin-screen thermal refraction: line-of-sight quadrature quality vs samples."""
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
W,H=960,540
QUADRATURES=(1,2,4,8,16,32,64)
AMBIENT_K=300.0
N_AIR_MINUS_ONE=2.77e-4
FOCAL_PIXELS=1200.0
LAYER_DEPTH_M=8.0
BACKGROUND_DEPTH_M=80.0
PATH_LENGTH_M=5.0
DELTA_T_MAX_K=80.0
SIGMA_X_M=0.20
VERTICAL_SCALE_M=0.8
CENTER_DRIFT_M=0.12
WIDTH_GROWTH=0.40
DEPTH_AMPLITUDE_DECAY=0.30

def make_fields():
    world_per_pixel=LAYER_DEPTH_M/FOCAL_PIXELS
    x=(np.arange(W,dtype=np.float32)-W*.5)*world_per_pixel
    # The plume rises from y=430; world height is positive upward.
    y=(430-np.arange(H,dtype=np.float32))*world_per_pixel
    xx,yy=np.meshgrid(x,y)
    vertical=np.where(yy>=0,np.exp(-np.maximum(yy,0)/VERTICAL_SCALE_M),0.0).astype(np.float32)
    return xx,yy,vertical,world_per_pixel

def refractive_index(temperature):
    # Ideal-gas density at constant pressure with n-1 proportional to density.
    return 1.0+N_AIR_MINUS_ONE*(AMBIENT_K/temperature)

def integrate_optical_path(samples,xx,yy,vertical):
    dz=PATH_LENGTH_M/samples
    optical_path=np.zeros((H,W),dtype=np.float32)
    for i in range(samples):
        u=(i+.5)/samples
        sigma=SIGMA_X_M*(1+WIDTH_GROWTH*(u-.5))
        center=CENTER_DRIFT_M*(u-.5)
        amplitude=DELTA_T_MAX_K*np.exp(-DEPTH_AMPLITUDE_DECAY*u)
        delta_t=amplitude*vertical*np.exp(-.5*((xx-center)/sigma)**2)
        n=refractive_index(AMBIENT_K+delta_t)
        optical_path+=(n-(1.0+N_AIR_MINUS_ONE))*dz
    return optical_path

def displacement(opl,world_per_pixel):
    d_opl_dy,d_opl_dx=np.gradient(opl,-world_per_pixel,world_per_pixel)
    projective_factor=1.0-LAYER_DEPTH_M/BACKGROUND_DEPTH_M
    scale=FOCAL_PIXELS*projective_factor
    # Screen y increases downward; world y increases upward.
    return scale*d_opl_dx,-scale*d_opl_dy

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    xx,yy,vertical,world_per_pixel=make_fields()
    reference_opl=integrate_optical_path(256,xx,yy,vertical)
    ref_dx,ref_dy=displacement(reference_opl,world_per_pixel)
    reference=render.image_sample_linear(bg,ref_dx,ref_dy)
    rows=[]; images={}; fields={}
    for n in QUADRATURES:
        opl=integrate_optical_path(n,xx,yy,vertical)
        dx,dy=displacement(opl,world_per_pixel)
        output=render.image_sample_linear(bg,dx,dy)
        vector_error=np.hypot(dx-ref_dx,dy-ref_dy)
        active=vertical>0.01
        rows.append({'lineOfSightSamples':n,'fieldEvaluationsPerOutputFrame':n*W*H,
          'fieldEvaluationReductionVs256':1.0-n/256,
          'displacementErrorPx':{'mean':float(vector_error[active].mean()),
             'p95':float(np.percentile(vector_error[active],95)),
             'p99':float(np.percentile(vector_error[active],99)),
             'max':float(vector_error.max())},
          'midpointImageDifferenceVs256':metrics(reference,output),
          'maximumAbsoluteDisplacementPx':float(np.max(np.hypot(dx,dy))),
          'temperatureRangeK':[AMBIENT_K,AMBIENT_K+DELTA_T_MAX_K]})
        images[n]=output; fields[n]=(dx,dy,opl)
    report={'study':'thermal-optical-path-line-integration','resolution':[W,H],
      'physicalModel':{
       'refractiveIndex':'n(T)-1=(n_air,0-1)*T_ambient/T at constant pressure, assuming ideal-gas density and Gladstone-Dale proportionality.',
       'opticalPath':'OPL(x,y)=integral_[0,L](n(x,y,z)-n_ambient) dz.',
       'rayAngle':'small-angle thin-screen approximation alpha ~= gradient_perpendicular(OPL).',
       'pixelShift':'f_pixels*(1-z_layer/z_background)*alpha; y sign converted from world-up to screen-down.'},
      'parameters':{'ambientTemperatureK':AMBIENT_K,'referenceAirRefractivity':N_AIR_MINUS_ONE,
        'maximumTemperatureRiseK':DELTA_T_MAX_K,'lineOfSightPathLengthM':PATH_LENGTH_M,
        'layerDepthM':LAYER_DEPTH_M,'backgroundDepthM':BACKGROUND_DEPTH_M,'focalLengthPixels':FOCAL_PIXELS,
        'plumeSigmaXM':SIGMA_X_M,'plumeVerticalScaleM':VERTICAL_SCALE_M,
        'centerDriftAcrossPathM':CENTER_DRIFT_M,'widthGrowthFractionAcrossPath':WIDTH_GROWTH,
        'depthTemperatureDecayExponent':DEPTH_AMPLITUDE_DECAY},
      'quadratureSamples':list(QUADRATURES),'referenceSamples':256,'results':rows,
      'limits':['This is a first-order straight-ray thin-screen model; it omits ray-path feedback, turbulence, wavelength dispersion, real camera calibration, heat transfer and air motion.',
        'Temperature profile is a synthetic rising Gaussian plume. Physical parameters are illustrative ranges, not measurements of the demo scene.',
        'The 256-sample CPU integration is a numerical reference, not exact continuous integration.',
        'Field evaluation counts are sample count times output pixels; GPU time, memory traffic, texture filtering and shader implementation are not measured.',
        'The final image is linear-light bilinear sampling of the same synthetic road background; image differences are not perceptual scores.']}
    (ROOT/'assets/thermal-optical-path-integration-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    axes[0].plot([r['lineOfSightSamples'] for r in rows],[r['displacementErrorPx']['p95'] for r in rows],marker='o')
    axes[0].set_xscale('log',base=2); axes[0].set_xticks(QUADRATURES,labels=[str(n) for n in QUADRATURES]); axes[0].set_xlabel('Depth samples per output pixel'); axes[0].set_ylabel('Displacement error p95 (px)'); axes[0].set_title('Quadrature error vs 256-sample reference'); axes[0].grid(alpha=.25)
    axes[1].plot([r['lineOfSightSamples'] for r in rows],[r['fieldEvaluationReductionVs256']*100 for r in rows],marker='o',color='#c27628')
    axes[1].set_xscale('log',base=2); axes[1].set_xticks(QUADRATURES,labels=[str(n) for n in QUADRATURES]); axes[1].set_xlabel('Depth samples per output pixel'); axes[1].set_ylabel('Field evaluation reduction (%)'); axes[1].set_title('Nominal integration work'); axes[1].grid(alpha=.25)
    fig.savefig(ROOT/'assets/thermal-optical-path-integration-study.png',dpi=160)
    fig,axes=plt.subplots(2,4,figsize=(16,7),constrained_layout=True)
    for j,n in enumerate((1,2,4,8)):
        axes[0,j].imshow(images[n]); axes[0,j].set_title(f'{n} samples · render'); axes[0,j].axis('off')
        axes[1,j].imshow(np.hypot(fields[n][0]-ref_dx,fields[n][1]-ref_dy),cmap='magma',vmin=0,vmax=max(.05,rows[-1]['displacementErrorPx']['max'])); axes[1,j].set_title(f'{n} samples · displacement error'); axes[1,j].axis('off')
    fig.savefig(ROOT/'assets/thermal-optical-path-integration-render-sheet.png',dpi=145)
    print(json.dumps(rows,indent=2))

if __name__=='__main__': main()
