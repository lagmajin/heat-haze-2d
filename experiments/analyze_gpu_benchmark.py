#!/usr/bin/env python3
"""Summarize raw GPU timestamp CSV and paired tiled/full-screen speedups."""
import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

REQUIRED=('scene','width','height','variant','tile_edge','threshold_code','octaves','vertical_wave',
          'session','block','sample','warmup','copy_ns','cull_ns','composite_ns','total_ns',
          'active_tiles','changed_pixels','mae_rgb_code','max_rgb_difference')
TIMES=('copy_ns','cull_ns','composite_ns','total_ns')


def truth(value):
    return str(value).strip().lower() in ('1','true','yes','y')


def percentile(values,p):
    a=sorted(values)
    if len(a)==1: return float(a[0])
    x=(len(a)-1)*p/100; lo=math.floor(x); hi=math.ceil(x)
    return float(a[lo]+(a[hi]-a[lo])*(x-lo))


def stats(values):
    return {'count':len(values),'median':statistics.median(values),'p95':percentile(values,95),
            'mad':statistics.median(abs(x-statistics.median(values)) for x in values)}


def bootstrap_median_ci(values,seed=20260605,iterations=10000):
    rng=random.Random(seed); n=len(values); meds=[]
    for _ in range(iterations): meds.append(statistics.median(rng.choices(values,k=n)))
    return [percentile(meds,2.5),percentile(meds,97.5)]


def read_rows(path):
    rows=[]
    with open(path,newline='',encoding='utf-8-sig') as f:
      reader=csv.DictReader(f)
      missing=set(REQUIRED)-set(reader.fieldnames or ())
      if missing: raise ValueError(f'missing CSV columns: {sorted(missing)}')
      for line,row in enumerate(reader,2):
        try:
          item=dict(row)
          for k in ('width','height','tile_edge','threshold_code','octaves','block','sample',
                    'active_tiles','changed_pixels','max_rgb_difference'):
            item[k]=int(row[k])
          item['vertical_wave']=truth(row['vertical_wave']); item['warmup']=truth(row['warmup'])
          for k in ('mae_rgb_code',*TIMES): item[k]=float(row[k])
        except (TypeError,ValueError) as e: raise ValueError(f'bad value on CSV line {line}: {e}') from e
        if any(item[k]<0 for k in TIMES): raise ValueError(f'negative timestamp on CSV line {line}')
        item['line']=line; rows.append(item)
    if not rows: raise ValueError('CSV contains no timing rows')
    return rows


def group_key(r):
    return (r['scene'],r['width'],r['height'],r['variant'],r['tile_edge'],r['threshold_code'],r['octaves'],r['vertical_wave'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path); parser.add_argument('--baseline',default='fullscreen')
    parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    rows=[r for r in read_rows(args.csv) if not r['warmup']]
    groups=defaultdict(list)
    for r in rows: groups[group_key(r)].append(r)
    summaries=[]
    for key,samples in sorted(groups.items()):
      scene,w,h,variant,edge,threshold,octaves,vertical=key
      record={'scene':scene,'width':w,'height':h,'variant':variant,'tileEdge':edge,
        'thresholdCode':threshold,'octaves':octaves,'verticalWave':vertical,
        'timingNs':{k:stats([r[k] for r in samples]) for k in TIMES},
        'activeTiles':stats([r['active_tiles'] for r in samples]),
        'changedPixels':max(r['changed_pixels'] for r in samples),
        'maeRgbCodeMax':max(r['mae_rgb_code'] for r in samples),
        'maxRgbDifferenceMax':max(r['max_rgb_difference'] for r in samples),
        'totalVsPassSumMedianNs':statistics.median(r['total_ns']-r['copy_ns']-r['cull_ns']-r['composite_ns'] for r in samples)}
      summaries.append(record)
    baseline_times={}
    for r in rows:
      if r['variant']==args.baseline:
        baseline_times[(r['scene'],r['width'],r['height'],r['session'],r['block'],r['sample'])]=r['total_ns']
    speedups=defaultdict(list)
    for r in rows:
      if r['variant']==args.baseline or r['total_ns']<=0: continue
      pair=(r['scene'],r['width'],r['height'],r['session'],r['block'],r['sample'])
      if pair not in baseline_times: continue
      config=(r['scene'],r['width'],r['height'],r['tile_edge'],r['threshold_code'],r['octaves'],r['vertical_wave'],r['variant'])
      speedups[config].append(baseline_times[pair]/r['total_ns'])
    speedup_summaries=[]
    for key,values in sorted(speedups.items()):
      speedup_summaries.append({'scene':key[0],'width':key[1],'height':key[2],'tileEdge':key[3],
        'thresholdCode':key[4],'octaves':key[5],'verticalWave':key[6],'variant':key[7],
        'baseline':args.baseline,'pairedSamples':len(values),'medianSpeedup':statistics.median(values),
        'bootstrap95CIForMedianSpeedup':bootstrap_median_ci(values)})
    output={'sourceCsv':str(args.csv),'baseline':args.baseline,'warmupRowsExcluded':sum(r['warmup'] for r in read_rows(args.csv)),
      'sampleRowsIncluded':len(rows),'summaries':summaries,'pairedSpeedups':speedup_summaries,
      'warnings':['Timing summaries are only as valid as the GPU timestamp source and run metadata.',
        'Attach adapter, driver, API, compiler, timestamp frequency, validation state and clock/temperature metadata separately.',
        'A speedup CI crossing 1.0 does not establish a reliable improvement.']}
    args.output.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(args.output),'rows':len(rows),'groups':len(summaries),'pairedComparisons':len(speedup_summaries)},indent=2))


if __name__=='__main__': main()
