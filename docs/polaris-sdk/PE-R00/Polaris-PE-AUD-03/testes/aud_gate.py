"""PE-AUD-03: o recibo de fecho identifica a execução? Correr em a06/polaris com PYTHONPATH=monitor:."""
from copy import deepcopy
from int1_edges import synthetic, links, receipt, deliveries, close
def run(tag):
    lines=[synthetic('cancelled',7,1),synthetic('length',8,2)]
    if tag=='B': lines=[l.replace(b'"run": "r"',b'"run": "OUTRA"').replace(b'"run":"r"',b'"run":"OUTRA"') for l in lines]
    return lines,links(lines)
a,b=run('A'),run('B')
assert a[0]!=b[0]
rec_b=receipt(2)  # o recibo só tem contagens
print('campos do recibo:', sorted(rec_b['producer'])+sorted(rec_b['writer']))
for name,(l,p) in (('A',a),('B',b)):
    print('o mesmo objeto de recibo fecha a execução',name, close(l,p,rec_b))
r=deepcopy(receipt(2)); r['producer']['unconfirmed']=1
try: print('unconfirmed=1 ->',close(a[0],a[1],r))
except ValueError as e: print('unconfirmed=1 recusado:',e)
r=deepcopy(receipt(2)); r['producer']['failure']='write: Other'
try: print('failure ->',close(a[0],a[1],r))
except ValueError as e: print('failure recusado:',e)
