#!/usr/bin/env python3
"""Compare chromatic refraction and paraxial ray-path integration."""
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
AMBIENT=300.0
N_D_REF=1.000277
LAMBDA_D_NM=587.6
ABBE_V=90.0
FOCAL_PX=1200.0
LAYER_Z=8.0
BACKGROUND_Z=80.0
DZ=.025
DX=8.0/FOCAL_PX
X0=-4.0
Y0=-1.2
X=np.arange(W,dtype=np.float32)*DX+X0
Y=(430-np.arange(H,dtype=np.float32))*DX+Y0

def profile(temp_rise):
    xx,yy=np.meshgrid(X,Y)
    vertical=np.where(yy>=0,np.exp(-np.maximum(yy,0)/.8),0.0)
    plume=np.exp(-.5*(xx/.20)**2)*vertical
    return AMBIENT+temp_rise*plume

def n_air(temp, wavelength_nm):
    # Cauchy fit constrained to N_D_REF and Abbe V; illustrative dry-air dispersion.
    nd_minus_one=N_D_REF-1
    # Abbe number gives n_F-n_C=(n_D-1)/V; solve n-1=A+B/lambda^2.
    spread=nd_minus_one/ABBE_V
    B=spread/(1/486.1**2-1/656.3**2)
    A=nd_minus_one-B/LAMBDA_D_NM**2
    refractivity=A+B/wavelength_nm**2
    return 1.0+refractivity*(AMBIENT/temp)

def integrate(temp, wavelength_nm, path_m, bend=True):
    h,w=temp.shape
    px=np.broadcast_to(np.arange(w,dtype=np.float32)[None,:],(h,w)).copy()
    py=np.broadcast_to(np.arange(h,dtype=np.float32)[:,None],(h,w)).copy()
    total_x=np.zeros_like(px); total_y=np.zeros_like(py)
    steps=int(round(path_m/DZ)); dz=path_m/steps
    n_field=n_air(temp,wavelength_nm)
    grad_y_field,grad_x_field=np.gradient(n_field,-DX,DX)
    # Parallel-axis paraxial march: evaluate transverse index gradient at current ray position.
    for _ in range(steps):
        ix=np.clip(px,0,w-1); iy=np.clip(py,0,h-1)
        i0=np.floor(ix).astype(int); j0=np.floor(iy).astype(int)
        i1=np.minimum(i0+1,w-1); j1=np.minimum(j0+1,h-1)
        fx=ix-i0; fy=iy-j0
        t=(temp[j0,i0]*(1-fx)*(1-fy)+temp[j0,i1]*fx*(1-fy)+temp[j1,i0]*(1-fx)*fy+temp[j1,i1]*fx*fy)
        n=n_air(t,wavelength_nm)
        gx=grad_x_field[j0,i0]*(1-fx)*(1-fy)+grad_x_field[j0,i1]*fx*(1-fy)+grad_x_field[j1,i0]*(1-fx)*fy+grad_x_field[j1,i1]*fx*fy
        gy=grad_y_field[j0,i0]*(1-fx)*(1-fy)+grad_y_field[j0,i1]*fx*(1-fy)+grad_y_field[j1,i0]*(1-fx)*fy+grad_y_field[j1,i1]*fx*fy
        ax=-gx/np.maximum(n,1.0); ay=-gy/np.maximum(n,1.0)
        total_x+=ax*dz; total_y+=ay*dz
        if bend:
            # Accumulate small-angle change and update ray position in pixel units.
            px+=total_x*dz/DX; py-=total_y*dz/DX
    factor=FOCAL_PX*(1-LAYER_Z/BACKGROUND_Z)
    return factor*total_x, -factor*total_y

def main():
    bg=np.asarray(Image.open(ROOT/'assets/sample-road-background.png').convert('RGBA'),dtype=np.uint8)
    wavelengths=[450.0,550.0,650.0]
    cases=[]
    for rise,path in [(20.,1.),(80.,5.),(150.,10.)]:
        temp=profile(rise)
        fields={wl:integrate(temp,wl,path,True) for wl in wavelengths}
        ref={wl:integrate(temp,wl,path,False) for wl in wavelengths}
        rendered={wl:render.image_sample_linear(bg,*fields[wl]) for wl in wavelengths}
        composite=np.stack([rendered[650.][:,:,0],rendered[550.][:,:,1],rendered[450.][:,:,2],bg[:,:,3]],axis=-1)
        sep=np.hypot(fields[450.][0]-fields[650.][0],fields[450.][1]-fields[650.][1])
        path_delta=np.hypot(fields[550.][0]-ref[550.][0],fields[550.][1]-ref[550.][1])
        cases.append({'temperatureRiseK':rise,'pathLengthM':path,'raySteps':int(round(path/DZ)),
           'maxBlueRedSeparationPx':float(sep.max()),'p95BlueRedSeparationPx':float(np.percentile(sep,95)),
           'maxBendVsStraight550nmPx':float(path_delta.max()),'p95BendVsStraight550nmPx':float(np.percentile(path_delta,95)),
           'blueRedImageDifference':metrics(rendered[450.],rendered[650.]),
           'displacements':{str(wl):{'maxPx':float(np.hypot(*fields[wl]).max())} for wl in wavelengths}})
        Image.fromarray(composite.astype(np.uint8),'RGBA').save(ROOT/f'assets/spectral-ray-path-{int(rise)}K-{int(path)}m.png')
    base=cases[1]
    temp=profile(80.)
    spectra={wl:render.image_sample_linear(bg,*integrate(temp,wl,5.,True)) for wl in wavelengths}
    # RGB channel assignment shows exaggerated but correctly wavelength-mapped dispersion.
    out=np.stack((spectra[650.][:,:,0],spectra[550.][:,:,1],spectra[450.][:,:,2],bg[:,:,3]),axis=-1)
    Image.fromarray(out.astype(np.uint8),'RGBA').save(ROOT/'assets/spectral-ray-path-demo.png')
    report={'study':'thermal-spectral-refraction-and-paraxial-ray-path','resolution':[W,H],
      'model':{'airDispersion':'Cauchy n-1=A+B/lambda^2, calibrated to n_D-1=2.77e-4 at 587.6nm and Abbe V=90 (illustrative).','temperature':'constant pressure, ideal gas density proportional to 1/T','rayEquation':'d2x_perp/dz2 ~= -grad_perp(n)/n; paraxial Euler march, straight parallel start rays','wavelengthsNm':wavelengths,'stepM':DZ},
      'cases':cases,'limitations':['Abbe V and reference refractivity are illustrative dry-air values; no humidity, pressure, or measured spectral calibration.','The synthetic plume and paraxial marching are not a validated turbulent atmospheric propagation model.','RGB channel mapping is a visualization of three wavelength samples, not a camera spectral response or physically calibrated color rendering.','CPU integration has no GPU timing; step count is not a runtime estimate.','The 3-channel mapping amplifies any chromatic difference visually; inspect numeric displacement metrics.']}
    (ROOT/'assets/thermal-spectral-ray-path-study.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    axes[0].plot([f"{c['temperatureRiseK']:.0f}K/{c['pathLengthM']:.0f}m" for c in cases],[c['maxBlueRedSeparationPx'] for c in cases],marker='o')
    axes[0].set_ylabel('Max 450–650 nm separation (px)'); axes[0].set_title('Chromatic displacement'); axes[0].grid(alpha=.25)
    axes[1].plot([f"{c['temperatureRiseK']:.0f}K/{c['pathLengthM']:.0f}m" for c in cases],[c['maxBendVsStraight550nmPx'] for c in cases],marker='o',color='#b56a34')
    axes[1].set_ylabel('Max bent vs straight ray (px)'); axes[1].set_title('Straight-screen approximation error'); axes[1].grid(alpha=.25)
    fig.savefig(ROOT/'assets/thermal-spectral-ray-path-study.png',dpi=160)
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
