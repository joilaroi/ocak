# Adapted from Claude PE-AUD-02. Source retained in the audit package.
"""gen DIR | cmp DIR RESULT_DIR : GGUF sintético qwen4exp (1 camada) e oráculo independente do FFN routed (NumPy, f64)."""
import sys,struct,numpy as np,pathlib
E,NE,NU,FF=64,8,3,32
F32,Q4,Q8=0,2,8
def enc(a,t):  # a: (linhas,k) -> (bytes, valores efetivos decodificados)
    if t==F32: return a.astype('<f4').tobytes(), a.astype(np.float32).astype(np.float64)
    out=bytearray(); dec=np.zeros_like(a,dtype=np.float64)
    for r in range(a.shape[0]):
        for b in range(a.shape[1]//32):
            v=a[r,32*b:32*b+32]; m=np.abs(v).max(); lim=127 if t==Q8 else 7
            h=np.float16(m/lim); q=np.clip(np.rint(v/float(h)),-lim,lim).astype(int)
            out+=np.array(h).tobytes()
            if t==Q8: out+=q.astype(np.int8).tobytes()
            else: out+=bytes(((q[i]+8)&15)|(((q[i+16]+8)&15)<<4) for i in range(16))
            dec[r,32*b:32*b+32]=q*float(h)
    return bytes(out),dec
def s(x): x=x.encode(); return struct.pack('<Q',len(x))+x
def build(path,gt,ut):
    rng=np.random.default_rng(580)
    ts=[]; dec={}
    def add(n,dims,t=F32,keep=False):
        rows=int(np.prod(dims[1:])); a=rng.uniform(-.5,.5,(rows,dims[0])).astype(np.float32)
        raw,d=enc(a,t); ts.append((n,dims,t,raw));
        if keep: dec[n.split('.')[-2]]=d
    add('token_embd.weight',[E,40]); add('output.weight',[E,40])
    for n,d in [('output_hc_norm',[E]),('output_hc_down',[E,4]),('output_hc_up',[4,2*E]),('output_norm',[E])]: add(n+'.weight',d)
    p='blk.0.'
    for n,d in [('attn_q',[E,32]),('attn_k',[E,16]),('attn_v',[E,16]),('attn_output',[32,E]),('attn_q_norm',[16]),('attn_k_norm',[16])]: add(p+n+'.weight',d)
    for h in ('hc_attn','hc_ffn'):
        for n,d in [('norm',[E]),('down_inject',[E,4]),('up',[4,2*E])]: add(p+h+'_'+n+'.weight',d)
    add(p+'ffn_gate_inp.weight',[E,NE]); add(p+'ffn_gate_exps.weight',[E,FF,NE],gt,True); add(p+'ffn_up_exps.weight',[E,FF,NE],ut,True)
    add(p+'ffn_down_exps.weight',[FF,E,NE],F32,True)
    add(p+'ffn_gate_shexp.weight',[E,FF]); add(p+'ffn_up_shexp.weight',[E,FF]); add(p+'ffn_down_shexp.weight',[FF,E]); add(p+'ffn_gate_inp_shexp.weight',[E])
    u=dict(block_count=1,embedding_length=E,expert_count=NE,expert_used_count=NU,expert_shared_feed_forward_length=FF,full_attention_interval=1)
    u.update({'hyper_connection.count':2,'hyper_connection.low_rank':4,'attention.head_count':2,'attention.head_count_kv':1,'attention.key_length':16,'rope.dimension_count':8,'ssm.state_size':4,'ssm.group_count':1,'ssm.time_step_rank':2,'ssm.conv_kernel':4})
    b=bytearray(b'GGUF'+struct.pack('<IQQ',3,len(ts),len(u)+1))
    b+=s('general.architecture')+struct.pack('<I',8)+s('qwen4exp')
    for k,v in u.items(): b+=s('qwen4exp.'+k)+struct.pack('<II',4,v)
    off=0
    for n,dims,t,raw in ts:
        b+=s(n)+struct.pack('<I',len(dims))+struct.pack('<%dQ'%len(dims),*dims)+struct.pack('<IQ',t,off); off+=(len(raw)+31)//32*32
    b+=bytes(-len(b)%32)
    for *_,raw in ts: b+=raw+bytes(-len(raw)%32)
    path.write_bytes(b); return dec
CASES={'gateQ4_upQ8':(Q4,Q8),'gateQ8_upQ4':(Q8,Q4),'controlo_Q8_Q8':(Q8,Q8)}
def inputs(n):
    rng=np.random.default_rng(1000+n)
    return rng.uniform(-1,1,(n,E)).astype(np.float32), rng.uniform(-3,3,(n,NE)).astype(np.float32)
def oracle(dec,x,lg):
    g=dec['ffn_gate_exps' if 'ffn_gate_exps' in dec else 'ffn_gate_exps']; u=dec['ffn_up_exps']; d=dec['ffn_down_exps']
    out=np.zeros((len(x),E))
    for t in range(len(x)):
        ids=sorted(range(NE),key=lambda i:(-float(lg[t,i]),i))[:NU]
        w=np.exp(lg[t,ids].astype(np.float64)-lg[t].max()); w/=w.sum()
        for wi,e in zip(w,ids):
            a=g[e*FF:(e+1)*FF]@x[t].astype(np.float64); c=u[e*FF:(e+1)*FF]@x[t].astype(np.float64)
            mid=(a/(1+np.exp(-a)))*c
            out[t]+=wi*(d[e*E:(e+1)*E]@mid)
    return out
