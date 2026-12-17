#!/usr/bin/env python3
"""Compile and count static DXIL operation callsites for gradient variants."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
DXC=ROOT/'.tools/dxc/bin/dxc'
DXV=ROOT/'.tools/dxc/bin/dxv'
MODES=(0,1)
SHADERS=('heat_haze_tile_cull','heat_haze_tile_composite')


def count_ops(assembly):
    calls=re.findall(r'call\s+[^\n]*?@dx\.op\.([A-Za-z0-9_.]+)\(',assembly)
    return dict(sorted(Counter(name.split('.')[0] for name in calls).items()))


def main():
    if not DXC.exists():
        raise SystemExit(f'DXC not found at {DXC}; update DXC path in script.')
    version=subprocess.run([str(DXC),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    rows=[]
    with tempfile.TemporaryDirectory(prefix='heat-haze-dxil-') as td:
        temp=Path(td)
        for mode in MODES:
            for shader in SHADERS:
                binary=temp/f'{shader}-derive{mode}.dxil'
                assembly=temp/f'{shader}-derive{mode}.ll'
                cmd=[str(DXC),'-T','cs_6_0','-E','CSMain','-O3','-D',
                    f'HEAT_HAZE_DERIVE_GRADIENT={mode}','-Fo',str(binary),'-Fc',str(assembly),
                    f'shaders/{shader}.hlsl']
                subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
                validator='unavailable'
                if DXV.exists():
                    subprocess.run([str(DXV),str(binary)],cwd=ROOT,check=True,capture_output=True,text=True)
                    validator='passed'
                raw=binary.read_bytes(); asm=assembly.read_text()
                rows.append({'gradientMode':'derived_from_R8' if mode else 'precomputed_gradient_texture',
                    'shader':shader,'dxilBytes':len(raw),'dxilSha256':hashlib.sha256(raw).hexdigest(),
                    'staticDxilCallsites':count_ops(asm),'dxilValidator':validator,
                    'compileCommand':'dxc -T cs_6_0 -E CSMain -O3 -D HEAT_HAZE_DERIVE_GRADIENT='+str(mode)+' -Fo <binary.dxil> -Fc <assembly.ll> shaders/'+shader+'.hlsl'})
    report={'study':'dxil-gradient-opcode-callsite-comparison','compiler':version,
        'variants':rows,
        'interpretation':'Counts are static DXIL callsites in optimized compiler assembly, not dynamic executions or timing.',
        'limits':['Branches, thread masks, bounds conditions, and group divergence determine runtime execution and are not represented by static callsite counts.',
          'Texture-cache hits, bandwidth, instruction latency, occupancy, and register allocation are not measured.',
          'DXIL is compiler output; hardware lowering differs by GPU and driver.']}
    (ROOT/'assets/dxil-gradient-opcode-study.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
