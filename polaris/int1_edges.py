"""Targeted cross-contract counterexamples. Run with the supplied INT1 monitor/ on PYTHONPATH."""
from pathlib import Path
from copy import deepcopy
import json
from interop.test_engine_host import terminal
from interop import bind_stream
from int1_gate import close

def links(lines):
    return [dict(key=json.loads(row)['key'],link=dict(attempt=f'a{i}',stream='s',ordinal=i,
        receipt=f'{i+1:064x}',plan_sha256='e'*64,origin='synthetic')) for i,row in enumerate(lines)]

def receipt(n):
    return dict(status='finished',writer=dict(producer_dropped=0,received=n,written=n,
        discarded=0,rejected=0,complete=True,finished=True,flushed=True,error=None),
        producer=dict(attempted=n,received=n,complete_lines=n,confirmed=n,channel_drops=0,
                      rejected_keys=0,unconfirmed=0,failure=None))

def refused(label, args, expected):
    try: close(*args)
    except ValueError as ex:
        if str(ex)!=expected: raise
        print(label, 'rejected:', ex)
    else: raise AssertionError(label)

def synthetic(status, epoch, req):
    t=terminal(dict(run='r',model_sha256='b'*64,build='test',session=1,epoch=epoch,request=req))
    t['outcome']=status
    if status in ('reload','device_lost','error','rejected'):
        t.update(timings=None, returned_tokens=None,kv_capacity_after=None)
    return json.dumps(t).encode()+b'\n'

def deliveries(p):
    return [dict(schema="pmon.delivery/1",attempt=b['link']['attempt'],receipt=b['link']['receipt'],
        clock='server',received_ns=0,prompt=6,lost=0,F14=None,events=[
        dict(op='ingested',ns=1,ordinal=0),dict(op='commit',ns=2,ordinal=1,position=6,eos=False),
        dict(op='end',ordinal=2,ns=3,terminal=out)]) for out,b in zip(('cancelled','success'),p)]

if __name__=='__main__':
    if not __debug__: raise RuntimeError('no -O')
    for profile in ('','-polaris'):
        f=Path(bind_stream.__file__).resolve().parents[1]/'corpora'/('host-engine'+profile+'.jsonl')
        lines=f.read_bytes().splitlines(keepends=True)
        assert [json.loads(x)['outcome'] for x in lines]==['length','length','cancelled','reload','length']
        # Synthetic binding and hypothetical all-written receipt. The raw lines remain unchanged.
        refused(f.name,(lines,links(lines),receipt(len(lines))),'retired or duplicate')
    lines=[synthetic('cancelled',7,1),synthetic('length',8,2)]
    p=links(lines)
    args=(lines,p,receipt(2),deliveries(p))
    assert close(*args)==dict(closed=True,terminals=2,qualification=False,delivery_checked=True)
    assert not close(*args[:3])['delivery_checked']
    for state in ('device_lost','reload'):
        other=[synthetic(state,7,1),lines[1]]
        assert close(other,links(other),receipt(2))['qualification'] is False
    print('positive controls: terminal order and fresh epoch, never qualified')
    for part,k,v,msg in [
        ('writer','finished',False,'incomplete writer'),('writer','flushed',False,'incomplete writer'),
        ('writer','written',1,'written'),('writer','discarded',1,'discarded'),
        ('writer','rejected',1,'rejected'),('writer','producer_dropped',1,'producer_dropped'),
        ('producer','attempted',3,'ledger mismatch'),('producer','received',1,'ledger mismatch'),
        ('producer','rejected_keys',1,'unclosed or inconsistent terminal stream'),
        ('producer','confirmed',1,'unclosed or inconsistent terminal stream')]:
        case=deepcopy(args)
        case[2][part][k]=v
        refused(k,case,msg)
    for status in ('timeout','disconnected'):
        case=deepcopy(args)
        case[2]['status']=status
        refused(status,case,'incomplete writer')
    case=deepcopy(args)
    case[3][0]['events'][-1]['terminal']='success'
    refused('cancel/success',case,'host/delivery divergence')
    case=deepcopy(args)
    case[3][0]['receipt']='f'*64
    refused('wrong receipt',case,'delivery identity')
    case=deepcopy(args)
    case[1][1]['key']['session']=True
    refused('bool alias',case,'u64')
    case=deepcopy(args)
    case[1][1]['link']['ordinal']=0
    refused('rewritten plan',case,'plan order')
    other=[lines[0],synthetic('stop',9,2)]
    refused('epoch gap',(other,links(other),receipt(2)),'unclosed or inconsistent terminal stream')
    from int1_gate import close_wire
    wire=[lines]+[json.dumps(x).encode() for x in args[1:]]
    assert close_wire(*wire)==close(*args)
    for i, name in [(1,b'key'), (2,b'writer'), (3,b'receipt')]:
        bad=wire.copy()
        bad[i]=bad[i].replace(b'"'+name+b'":',b'"'+name.upper()+b'":null,"'+name+b'":',1)
        try: close_wire(*bad)
        except ValueError as ex:
            if str(ex)!='duplicate': raise
            print(name.decode(), 'case collision rejected')
        else: raise AssertionError(name)
