"""Aggregate per-image metrics without loading models."""
import math
import numpy as np

def summarize(rows):
    paired=[r for r in rows if 'mse' in r]
    result={'count':len(rows),'paired':len(paired)}
    for key in ['mse','masked_mse','masked_mae','ssim','lpips_alex','outside_input_mae']:
        values=[r[key] for r in rows if r.get(key) is not None]
        result[key]=float(np.mean(values)) if values else None
    for prefix in ['','masked_']:
        value=result[prefix+'mse']
        result[prefix+'psnr_db']=None if value is None else -10*math.log10(max(value,1e-12))
    times=[r['seconds']*1000 for r in rows if r.get('seconds') is not None]
    if times: result['latency_ms']={'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95)),'mean':float(np.mean(times))}
    return result

