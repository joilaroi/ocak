#!/usr/bin/env python3
"""Uso: pq_adversarial.py polaris/ -- casos próprios, derivados do texto do contrato, fora dos 76 vetores."""
import sys, json
sys.path.insert(0, sys.argv[1]); from pq import qualify
M=2**63-1
B=dict(schema="pq.summary/1",prompt=2,p=4,d=5,g=3,eos=False,pending=True,elapsed_ns=10,first_publication_ns=1,terminal="success",sent_bytes=3,ack_bytes=2,envelope_changed=False)
def j(**k): return json.dumps({**B,**k}).encode()
raw=json.dumps(B)
cases=[("base",j(),0),("float 3.0",raw.replace('"g": 3','"g": 3.0').encode(),2),("expoente",raw.replace('"g": 3','"g": 3e0').encode(),2),
("bool como int",j(g=True),2),("NaN",j(elapsed_ns=float("nan")),2),("duplicado",raw.replace('"g": 3','"g": 3, "g": 3').encode(),2),
("M+1",j(sent_bytes=M+1),2),("ack>sent",j(ack_bytes=4),2),("F14 null",j(F14=None),2),("terminal lista",j(terminal=[]),2),
("5000 digitos",raw.replace('"g": 3','"g": '+'9'*5000).encode(),2),("aninhamento",b"["*100000,2),("UTF-16",raw.encode("utf-16"),2),("sem duracao",j(elapsed_ns=None),3)]
bad=0
for n,r,e in cases:
    try: c=qualify(r)[0]
    except Exception as x: c=type(x).__name__
    bad+=c!=e; print(f"{n:16s} esperado={e} obtido={c}")
print("divergencias",bad)
if bad: raise SystemExit(1)
