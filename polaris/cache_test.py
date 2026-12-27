"""Compile scalar accounting blocks directly from both kernels. No device emulation."""
from pathlib import Path
import tempfile, subprocess

vk=Path('crates/ocak-vk/shaders/moe_cache_resolve.comp').read_text()
hip=Path('crates/ocak-hip/src/moe_ops.rs').read_text()
head="""#include <algorithm>
#include <limits>
using std::min;
using uint=unsigned; using u32=uint;
static_assert(sizeof(uint)==4);
uint state[40]={};
void account(uint requests, uint nm, uint has_dup) {
    uint stp=5, n_slots=16, n_used=requests, duplicates=has_dup;
    struct {uint n_slots,n_used;} pc={16,requests};
"""
run="""
}
int main() {
    account(8,3,2);
    if(state[21]!=3) return 11;
    if(state[22]!=3) return 12;
    if(state[23]!=2) return 13;
    account(4,0,0);
    if(state[21]!=7 || state[22]!=3 || state[23]!=2) return 14;
    state[21]=state[22]=state[23]=~1u;
    account(8,3,2);
    for(uint i=21;i<=23;++i) if(state[i]!=~0u) return 15;
    if(state[20] || state[24]) return 16;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    for label,source,start,dup in [('vk',vk,'uint base = stp + pc.n_slots;', 'has_dup'),
                                    ('hip',hip,'u32 base = stp + n_slots;', 'duplicates')]:
        body=source[source.index(start):].split('}',1)[0]
        for old,new,status in [('', '',0),(' - '+dup,'',11), ('min(nm,','min(0u,',12),
                               ('min('+dup+',','min(0u,',13),('~state[base]', '~0u',15)]:
            if old and body.count(old)!=1: raise ValueError(old)
            exe=Path(tmp)/'scalar'
            subprocess.run(['g++','-std=c++17','-x','c++','-','-o',exe],check=True,
                           input=head+body.replace(old,new)+run,text=True)
            actual=subprocess.run([exe]).returncode
            if actual!=status: raise AssertionError((label,old,status,actual))
            print(label,'baseline OK' if not old else f'KILLED {old!r} => {new!r} exit={actual}')
