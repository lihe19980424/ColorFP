"""Deterministic constant-weight maximin codebooks with complement pairing."""
from itertools import combinations
import random


def distance(a,b):return sum(x!=y for x,y in zip(a,b))


def quality(codes):
    distances=[distance(a,b) for i,a in enumerate(codes) for b in codes[i+1:]]
    counts=[sum(int(c[i]) for c in codes) for i in range(len(codes[0]))]
    return (min(distances,default=0),sum(distances),-sum(x*x for x in counts))


def codebooks(k,models,seed=2026):
    if k!=8:raise ValueError('This experiment fixes the total coding width at 8')
    n=len(models);result={}
    for h in range(1,k//2+1):
        pool=[''.join('1' if j in positions else '0' for j in range(k)) for positions in combinations(range(k),h)]
        if n>len(pool):raise ValueError('Too many model identities for this constant weight')
        rng=random.Random(seed+h);best=None
        for _ in range(128):
            order=pool[:];rng.shuffle(order);chosen=[order[0]]
            while len(chosen)<n:
                available=[p for p in order if p not in chosen]
                chosen.append(max(available,key=lambda p:(min(distance(p,c) for c in chosen),quality(chosen+[p]))))
            key=quality(chosen)
            if best is None or key>best[0]:best=(key,chosen)
        result[str(h)]=dict(zip(models,best[1]))
        if h<k//2:result[str(k-h)]={m:''.join('0' if c=='1' else '1' for c in code) for m,code in result[str(h)].items()}
    return result
