import struct
from manifest import jobs,workgroup_payload,source
pe,stock=jobs(True),jobs(False)
assert len(pe)==660 and pe.keys()==stock.keys()
changed={n for n in pe if pe[n]!=stock[n]}
assert len(changed)==102
for n in changed:
    s,d=pe[n]
    assert '-DPOLARIS_FP32' in d and not set(d)&{'-DPACK16','-DFDOT2'}
assert 'shaders/pe_route.glsl' in source('shaders/moe_topk_softmax.comp')['files']
def mock(op):
    w=[0x07230203,0,0,0,0]
    for code,args in [(22,[1,32]),(op,[1,2,8192]),(28,[3,1,2]),(32,[4,4,3]),(59,[4,5,4])]:
        w.extend([((len(args)+1)<<16)|code,*args])
    return struct.pack('<%dI'%len(w),*w)
assert workgroup_payload(mock(43))==32768
assert workgroup_payload(mock(50)) is None
print('660 recipes each, 102 changed, shared include tracked, synthetic LDS literal and unknown cases OK')
