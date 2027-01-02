"""Reflect actual SPIR-V descriptors and scalar push constants against routing layouts."""
import pathlib, re, struct

def reflect(path):
    data = path.read_bytes()
    words = struct.unpack('<%dI' % (len(data)//4), data)
    bindings, sets, offsets, types, pointers, blocks = {}, {}, {}, {}, {}, []
    i = 5
    while i < len(words):
        n, op = divmod(words[i], 65536)
        if not n or i+n > len(words):
            raise ValueError(path)
        v = words[i+1:i+n]
        if op == 71 and v[1] in (33,34):
            (bindings if v[1]==33 else sets)[v[0]] = v[2]
        if op == 72 and v[2] == 35:
            offsets[v[0],v[1]] = v[3]
        if op in (21,22,30):
            types[v[0]] = (op,v[1:])
        if op == 32:
            pointers[v[0]] = v[2]
        if op == 59 and v[2] == 9:
            blocks.append(pointers[v[0]])
        i += n
    block, = blocks
    op, fields = types[block]
    assert op == 30
    for j,t in enumerate(fields):
        kind,width = types[t]
        assert kind in (21,22) and width[0] == 32 and offsets[block,j] == 4*j, path
    return sorted((sets[k],b) for k,b in bindings.items()), len(fields)*4

def check(out):
    src = pathlib.Path('crates/ocak-vk/src/pipelines.rs').read_text()
    for name in ('moe_topk','moe_topk_groups','moe_topk_softmax','idx_topk','idx_score','idx_score4','idx_score_f16','idx_score4_f16','idx_topk_signed','idx_score_signed','idx_score4_signed'):
        pattern = r'"/'+name+r'\.spv"\)\),\s*"'+name+r'",\s*(\d+),\s*(\d+)'
        m = re.search(pattern,src)
        assert m, name
        n,size = map(int,m.groups())
        bindings,pc = reflect(out/(name+'.spv'))
        required = range(n)
        if name.startswith('idx_topk'):
            assert n == 5 and size == 32
            required = (2,3,4)
        if name.startswith('idx_score'):
            assert n == 6 and size == 32
            required = (0,1,2,3,5) if name.endswith('_signed') else (0,1,2,5)
        assert all((0,i) in bindings for i in required) and all(k == 0 and b < n for k,b in bindings) and size == pc, (name,n,size,bindings,pc)
        print('ABI',name,n,pc)
    # v0.23 added cnt_off and the optional cold buffer. Check both independently.
    for name, count, size in [('attn_sparse',7,44), ('attn_sparse_rba',8,44), ('rba_resolve',5,36), ('rba_admit',3,4)]:
        bindings, pc = reflect(out/(name+'.spv'))
        assert bindings == [(0,i) for i in range(count)] and pc == size, (name,bindings,pc)
        assert f'"{name}", {count}, {size}' in src
        print('ABI',name,count,size)
    moe = pathlib.Path('crates/ocak-vk/src/recorder/moe.rs').read_text()
    assert re.search(r'dispatch_checked\(\s*&self.ctx.pipelines.moe_topk_groups,',moe)


def no_half(path):
    data = path.read_bytes()
    words = struct.unpack('<%dI' % (len(data)//4),data)
    assert words[0]==0x07230203
    i=5
    while i<len(words):
        n,op=divmod(words[i],65536)
        assert n and i+n<=len(words),path
        if op==17:
            assert words[i+1] not in (8,9,6912),path
        if op==22:
            assert words[i+2]!=16,path
        i+=n
