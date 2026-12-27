"""Decode actual GGUF bytes independently of fixture encoder. Synthetic control only."""
from pathlib import Path
import struct, tempfile
import numpy as np
from host import fixtures, CASES
from oracle import inputs, E, FF, NE, NU

def parse(raw):
    pos=0
    def take(fmt):
        nonlocal pos
        s=struct.Struct("<"+fmt)
        y=s.unpack_from(raw,pos)
        pos+=s.size
        return y
    def string():
        return take(str(take("Q")[0])+"s")[0].decode()
    magic, version, nt, nm=take("4sIQQ")
    assert (magic,version)==(b"GGUF",3)
    for _ in range(nm):
        string()
        ty=take("I")[0]
        if ty==8: string()
        else:
            assert ty==4
            take("I")
    tables={}
    for _ in range(nt):
        name=string()
        dims=take(str(take("I")[0])+"Q")
        ty,off=take("IQ")
        tables[name]=(dims,ty,off)
    return (pos+31)&~31,tables

def matrix(raw,off,ty,k,m,experts,stride=None):
    if not min(k,m,experts)>0 or off<0 or off%32 or (ty!=0 and k%32):
        raise ValueError("layout")
    width=k*4 if ty==0 else {2:18,8:34}[ty]*(k//32)
    if off+width*m*experts>len(raw):
        raise ValueError("range")
    if stride is not None and stride!=width:
        raise ValueError("stride")
    result=np.empty((experts,m,k),np.float64)
    for i,row in enumerate(result.reshape(-1,k)):
        base=off+i*width
        if ty==0:
            row[:]=np.frombuffer(raw,"<f4",k,base)
            continue
        for j in range(0,k,32):
            h=struct.unpack_from("<e",raw,base)[0]
            if ty==8:
                vals=np.frombuffer(raw,np.int8,32,base+2).astype(float)
                base+=34
            else:
                q=np.frombuffer(raw,np.uint8,16,base+2)
                vals=np.r_[q%16,q//16].astype(float)-8
                base+=18
            row[j:j+32]=h*vals
    return result

def main(d):
    refs=fixtures(d)
    for case,(gt,ut) in CASES.items():
        raw=(d/(case+".gguf")).read_bytes()
        base,ts=parse(raw)
        def read(name,stride=None):
            dims,t,off=ts["blk.0.ffn_"+name+"_exps.weight"]
            return matrix(raw,base+off,t,*dims,stride)
        gate,up,down=map(read,["gate","up","down"])
        for n in (1,5):
            x,l=inputs(n)
            rank=np.argsort(-l,axis=1,kind="stable")[:,:NU]
            score=np.take_along_axis(l,rank,axis=1).astype(float)
            w=np.exp(score-score[:,0:1]); w/=w.sum(axis=1,keepdims=True)
            a,b=[np.einsum("ntfk,nk->ntf",v[rank],x) for v in (gate,up)]
            y=np.einsum("nt,ntkf,ntf->nk",w,down[rank],a*b/(1+np.exp(-a)))
            np.testing.assert_allclose(y,refs[case,n],rtol=1e-10,atol=1e-11)
            print(case,n,"decoded reference OK")
        if gt!=ut:
            try: read("up", {2:18,8:34}[gt]*(E//32))
            except ValueError as ex: assert str(ex)=="stride"
            else: raise AssertionError("F04a")
            print("F04a rejected in independent layout control",case)
    for args in [(32,2,31,1,1),(32,8,32,1,1),(2,2,32,1,1),(0,2,32,1,2**64),(0,8,0,1,1)]:
        try: matrix(bytes(64),*args)
        except ValueError: pass
        else: raise AssertionError(args)
    print("5 invalid layout boundaries rejected")

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d: main(Path(d))
