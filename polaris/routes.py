"""Offline diagnostic reader. No clock synthesis and no inference about future requests."""
import json
import re
import sys
from pathlib import Path


def require(ok, field):
    if not ok:
        raise ValueError(field)


def uint(v):
    require(type(v) is int and 0 <= v < 1 << 64, 'uint')
    return v


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), 'fields')


def parse(raw):
    def pairs(xs):
        require(len(xs) == len(dict(xs)), 'duplicate key')
        return dict(xs)
    return json.loads(raw, object_pairs_hook=pairs)


def resolve(layer, owners, size):
    ids, mapped, pairs, cap = (layer[k] for k in ('ids','mapped','fills','slots'))
    require(0 < len(ids) <= min(32, cap) and len(ids) == len(mapped), 'capacity')
    assigned = {}
    for expert, slot in zip(ids, mapped):
        require(uint(slot) < cap and assigned.setdefault(expert, slot) == slot, 'map')
    require(len(set(assigned.values())) == len(assigned), 'slot alias')
    missing = {}
    for pair in pairs:
        require(type(pair) is list and len(pair) == 2, 'pair')
        expert, slot = map(uint, pair)
        require(expert not in missing and assigned.get(expert) == slot, 'fill')
        missing[expert] = slot
    require(list(missing) == [e for e in assigned if e in missing], 'fill order')
    # Unknown initial slot owners stay unknown. A known owner cannot vanish without replacement.
    for e, s in assigned.items():
        if e in missing:
            require(e not in owners.values(), 'redundant fill')
        else:
            require(owners.get(s, e) == e and all(t == s or v != e for t,v in owners.items()), 'stale hit')
    if len(owners) == cap:
        require(all(e in owners.values() or e in missing for e in assigned), 'unaccounted')
    owners.update({s:e for e,s in assigned.items()})
    cold = sum(e in missing for e in ids)
    return dict(hits=len(ids)-cold, deduplicated=cold-len(missing), fills=len(missing),
                fill_bytes=uint(size*len(missing)), staged_bytes=0, bypass=0)


def inspect(frames, end, terminal, generation, layers):
    fields(end, 'attempted lost allocation')
    require(uint(end['attempted']) == len(frames) > 0 and uint(end['lost']) == 0, 'coverage')
    require(terminal['polaris'] is True and terminal['outcome'] in ('stop','length') and
            uint(terminal['prior_drops']) == 0, 'terminal')
    plan = terminal['load_plan']
    key = terminal['key']
    fields(key,'run model_sha256 build session epoch request')
    for k in ('session','epoch','request'):
        uint(key[k])
    for k in ('run','build'):
        require(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9._+-]{0,127}',key[k]), k)
    require(re.fullmatch('[0-9a-f]{64}', key['model_sha256']) and int(key['model_sha256'],16), 'model')
    require(uint(layers)>0 and uint(generation)==generation, 'plan')
    owners, geometry, views = {}, {}, []
    last_copy = last_main = 0
    for ordinal, f in enumerate(frames):
        fields(f, 'schema key generation uuid heap ordinal position rows fanout experts head layers')
        require(f['schema']=='pe.routes/1' and uint(f['ordinal'])==ordinal, 'order')
        require(uint(f['generation'])==generation and json.dumps(f['key'],sort_keys=True)==json.dumps(key,sort_keys=True),'identity')
        require(f['uuid']==plan['uuid'] and len(f['uuid'])==16 and any(f['uuid']) and
                all(uint(x)<256 for x in f['uuid']) and f['heap']==plan['heap'], 'device')
        if f['heap'] is not None:
            uint(f['heap'])
        rows, fanout, experts = map(uint,(f['rows'],f['fanout'],f['experts']))
        require(rows and 0 < fanout <= experts <= 256 and type(f['head']) is bool, 'geometry')
        uint(uint(f['position']) + rows)
        require(0 < len(f['layers']) <= layers and (len(f['layers'])==layers or
                (not f['head'] and len(f['layers'])==layers-1)), 'layers')
        require(4*(4*rows*fanout+1)*layers <= uint(end['allocation']), 'extent')
        releases = []
        for i,l in enumerate(f['layers']):
            fields(l,'layer path slots slices dependency ids mapped fills')
            require(uint(l['layer'])==i and uint(l['slots'])<=min(128,experts),'layer')
            require(all(type(l[k]) is list for k in ('ids','slices','mapped','fills')), 'arrays')
            ids, parts, path, dep = l['ids'], l['slices'], l['path'], l['dependency']
            require(len(parts)==3 and all(uint(n)>0 for n in parts), 'stride')
            g = (parts,l['slots'],experts,fanout)
            require(geometry.setdefault(i,g)==g, 'layout drift')
            size = uint(sum(parts))
            require(len(ids)==rows*fanout and all(uint(x)<experts for x in ids),'routes')
            require(all(len(set(ids[j:j+fanout]))==fanout for j in range(0,len(ids),fanout)), 'row duplicate')
            if path=='async':
                require(type(dep) is list and len(dep)==4, 'dependency')
                slot,wait,copy,release = map(uint,dep)
                require(slot==len(releases)%2 and wait==(releases[-2] if len(releases)>=2 else 0)
                        and copy>last_copy and release>last_main, 'ring')
                releases.append(release)
                last_copy,last_main=copy,release
            else:
                require(dep is None, 'unexpected fence')
            if path=='cache':
                stat=resolve(l,owners.setdefault(i,{}),size)
            else:
                require(path in ('stage','async','host','host_grouped','over_limit','resident','resident_grouped')
                        and not l['mapped'] and not l['fills'], 'bypass')
                if path in ('resident','resident_grouped','host'):
                    require(not l['slots'],'placement')
                if path=='over_limit':
                    require(l['slots'] and len(ids)>min(32,l['slots']),'limit')
                stat=dict(hits=0,deduplicated=0,fills=0,fill_bytes=0,
                          staged_bytes=uint(size*experts) if path in ('stage','async') else 0,bypass=len(ids))
            views.append(dict(ordinal=ordinal,layer=i,path=path,requests=len(ids),unique=len(set(ids)),**stat))
    return dict(views=views,physical_bytes=None,qualification=False)


if __name__ == '__main__':
    d = Path(sys.argv[1])
    print(json.dumps(inspect([parse(s) for s in (d/'frames.jsonl').read_bytes().splitlines()],
                             parse((d/'end.json').read_bytes()), parse((d/'terminal.json').read_bytes()),
                             int(sys.argv[2]), int(sys.argv[3])), indent=2))
