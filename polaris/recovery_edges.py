"""Small specification models. No execution of the Rust locks, driver or server."""
from itertools import permutations

def orders(*chains):
    for p in permutations("".join(chains)):
        if all("".join(c for c in p if c in chain)==chain for chain in chains):
            yield "".join(p)

def retirement(split):
    # D detach A, U unlock, R publish B under same lock.
    for p in orders("UD" if split else "DU","R"):
        if p.index("R")<p.index("U"): continue
        instance="A"
        for op in p:
            if op=="D": instance=None
            if op=="R": instance="B"
        if instance!="B": return p

def worker(split):
    # E enqueue C claim, T take pending requests, F release worker flag.
    for p in orders("EC","TF" if split else "T"):
        running,queued=True,False
        for op in p:
            if op=="E": queued=True
            if op=="C": running=True
            if op=="T": queued=False
            if op=="F" or (op=="T" and not split): running=False
        if queued and not running: return p

def readback(split):
    for p in orders("AB","W"):
        if not split and p=="AWB": continue # one lock, W outside
        source=0
        values=[]
        for op in p:
            if op=="W": source+=1
            else: values.append(source)
        if values[0]!=values[1]: return p

def publication(early):
    for fail in (0,1,2):
        out=[0,0]
        tmp=[]
        for i in range(2):
            if fail==i: break
            tmp.append(1)
            if early: out[i]=1
        else: out[:]=tmp
        if out!=[int(fail==2)]*2: return "failure at index "+str(fail)

def ticket(by_number):
    owner_a,owner_b=object(),object()
    live=(owner_b,1)
    for x in ((owner_a,1),(owner_b,0),live):
        eligible=(x[1]==live[1] if by_number else x==live)
        if eligible!=(x is live): return "foreign ticket with equal counter"

if __name__=="__main__":
    for case in (retirement,worker,readback,publication,ticket):
        reason=case(True)
        if case(False) is not None or not reason: raise AssertionError(case.__name__)
        print(case.__name__,"control OK, mutant rejected:",reason)
