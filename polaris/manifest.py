"""Generate conservative source catalogue, optionally reconcile exact build and validate modules."""
import ast, json, re, sys, subprocess
from pathlib import Path
from inventory import inspect, digest, workgroup_payload
from functools import lru_cache

vk=Path('crates/ocak-vk')
build=re.sub('//[^\n]*','',(vk/'build.rs').read_text())
def table(key):
    body=build.split('let '+key,1)[1].split(' = ',1)[1].split('];',1)[0]+']'
    return ast.literal_eval(body.replace('&[','['))

def jobs(pe):
    items=[(n,'shaders/'+n+'.comp',[]) for n in table('shaders')]+table('variants')
    kv=set(table('kv_modules'))
    for n,s,d in items[:]:
        if n in kv:
            for suf,flags in [('q4',['-DKV_K4','-DKV_V4']),('v4',['-DKV_V4']),('k4v2',['-DKV_K4','-DKV_V2'])]:
                items.append((n+'_'+suf,s,d+flags))
    items.append(('mla_attn_row','shaders/mla_attn.comp',['-DROW']))
    for name,q in table('tiled'):
        quant=name not in ('f16','f32','bf16')
        if quant:
            for pre,d in [('qmmqcm',[]),('qmmqgcm',['-DGROUPED'])]:
                items.append((pre+'_'+name,'shaders/qmm_q8_cm.comp',['-D'+q]+d))
        for pre,src in zip(['qmmt','qmmg','qmvm','qmvi'],['qmm_tiled','qmm_tiled','qmv_multi','qmv_id_multi']):
            d=['-D'+q,'-DGROUPED' if pre=='qmmg' else '-DUNGROUPED']
            n=pre+'_'+name
            s='shaders/'+src+'.comp'
            items.append((n,s,d))
            if quant and src=='qmm_tiled':
                items.append((n+'_p16',s,d+['-DPACK16']))
    recipes={}
    for n,s,d in items:
        if n in recipes: raise ValueError(n)
        if pe and s in ('shaders/qmm_tiled.comp','shaders/attn_sparse.comp'):
            d=[x for x in d if x not in ('-DPACK16','-DFDOT2')]+['-DPOLARIS_FP32']
        recipes[n]=(s,d)
    return recipes

@lru_cache(None)
def source(s):
    seen={}
    def visit(p):
        if str(p) in seen: return ''
        seen[str(p)]=digest(vk/p)
        t=(vk/p).read_text()
        return t+'\n'+'\n'.join(visit(p.parent/x) for x in re.findall(r'#\s*include\s*"([^"]+)"',t))
    t=visit(Path(s))
    def find(pattern): return sorted(set(' '.join(x.split()) for x in re.findall(pattern,t)))
    return dict(files=seen,extensions=find(r'#extension\s+\w+\s*:\s*\w+'),
                bindings=find(r'layout\s*\([^)]*binding[^)]*\)[^{;]*'),
                push=find(r'layout\s*\(push_constant\)[^}]+}'),
                workgroup=find(r'layout\s*\(\s*local_size[^)]*\)'),
                shared=find(r'\bshared\s+\w+\s+[^;{}]+;'),subgroups=find(r'\b(?:subgroup\w+|gl_\w*Subgroup\w*)'))
def main(out=None,pe=True):
    recipes=jobs(pe)
    compiler=None
    if out:
        lines=(out/'pe-jobs.tsv').read_text().splitlines()
        real={n:(s,d.split()) for n,s,d in (l.split('\t') for l in lines)}
        if real!=recipes or len(lines)!=len(real): raise ValueError('catalogue mismatch')
        compiler=(out/'pe-compiler.txt').read_text()
    consumers=(vk/'src/pipelines.rs').read_text().splitlines()
    result={}
    for n,(s,d) in sorted(recipes.items()):
        alias=re.sub('_(v4|k4v2|q4)$','',n)
        family=alias.split('_')[0]
        hits=[i for i,l in enumerate(consumers,1) if '"'+alias+'"' in l or '/'+alias+'.spv' in l]
        if not hits: hits=[i for i,l in enumerate(consumers,1) if family in l][:8]
        binary=None
        if out:
            f=out/(n+'.spv')
            argv=list(filter(None,(out/(n+'.cmd')).read_text().split('\t')))
            if s not in argv or [x for x in argv if x.startswith('-D')]!=d or argv[0]!=compiler.splitlines()[0]:
                raise ValueError(n)
            subprocess.run(['spirv-val','--target-env','vulkan1.3',f],check=True)
            meta=inspect(f.read_bytes())
            if pe and '-DPOLARIS_FP32' in d and meta['filtered']: raise ValueError(n)
            binary=dict(sha256=digest(f),argv=argv,validation="vulkan1.3",reflection=meta,lds_payload_bytes=workgroup_payload(f.read_bytes()))
        result[n]=dict(src=s,defines=d,pipeline_candidates=hits,spirv=binary,
                       selection='grouped triplet' if family=='qmmg' else 'type index' if family in ('qmmt','qmvi','qmvm') else 'KV format' if alias!=n else 'pipeline features',
                       lds_bytes=None,device_qualified=False)
    json.dump(dict(profile='polaris-fp32' if pe else 'stock',compiler=compiler,
                   build_sha256=digest(vk/'build.rs'),sources={s:source(s) for s in sorted({s for s,_ in recipes.values()})},
                   jobs=result),sys.stdout,indent=1)
if __name__=='__main__':
    args=[a for a in sys.argv[1:] if a!='--stock']
    main(Path(args[0]) if args else None,'--stock' not in sys.argv)
