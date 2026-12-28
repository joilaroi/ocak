"""Finite two-queue accepted-prefix check, not a Vulkan execution."""
from itertools import product

def schedule(n,splits=(),early=False):
    g={}
    def issue(k):
        if k<n:
            g['C',k]={('M',k-2)} if k>=2 else set()
    issue(0); issue(1)
    for k in range(n):
        if k in splits: g['S',k]=set()
        if early: issue(k+2)
        elif k: issue(k+1)
        g['M',k]={('C',k)}
    return g

def verify(g,n):
    accepted=set()
    for (q,k),deps in g.items():
        # No accepted prefix may require another host submission or signal.
        if not deps<=accepted: raise ValueError('future dependency',(q,k),deps-accepted)
        if q=='C' and k>=2 and ('M',k-2) not in deps: raise ValueError('overwrite')
        if q=='M' and ('C',k) not in deps: raise ValueError('stale')
        accepted.add((q,k))
    assert len(accepted)>=2*n
    return len(accepted)+1

if __name__=='__main__':
    if not __debug__: raise RuntimeError('no -O')
    count=sum(verify(schedule(n,{i for i,v in enumerate(mask) if v}),n)
              for n in range(10) for mask in product((0,1), repeat=n))
    print('model: cancellation prefixes including extra split markers',count)
    for mode in ('old','reuse','read'):
        g=schedule(3,early=mode=='old')
        if mode=='reuse':g['C',2].remove(('M',0))
        if mode=='read':g['M',0].remove(('C',0))
        try: verify(g,3)
        except ValueError as e: print('rejected',mode,e)
        else: raise AssertionError(mode)
