"""Paper error-aware bottom-k selection and resampling-frequency estimation.

Public precomputed features are consumed unchanged by the reproduction run.
These helpers expose the paper algorithm for new local feature extraction.
"""
import math


def select_positions(proxy_nll, eligible=None, n=100, delta=1.2, k=10,
                     skip_prefix=20, profile='paper'):
    if n<1 or delta<=0 or k<1:raise ValueError('Invalid selection parameters')
    if profile=='paper': threshold=math.log1p(n*delta**2)
    elif profile=='public_code': threshold=math.log1p(n/(1.96/delta)**2)
    else:raise ValueError('Unknown selection profile')
    eligible=set(range(len(proxy_nll))) if eligible is None else set(eligible)
    candidates=[i for i,v in enumerate(proxy_nll) if i>=skip_prefix and i in eligible
                and math.isfinite(v) and 0<=v<=threshold]
    # Pick the lowest valid probabilities, then restore textual order.
    return sorted(sorted(candidates,key=lambda i:(-proxy_nll[i],i))[:k])


def estimated_nll(target_count,total):
    if total<1 or not 0<=target_count<=total:raise ValueError('Invalid sampling counts')
    # Matches released estimator's zero-count floor 1/N.
    return -math.log(max(target_count,1)/total)
