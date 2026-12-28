"""Small executable counterexamples. No driver, Rust, shader compiler or performance claims."""
from itertools import permutations, product, combinations
from pathlib import Path
import tempfile, subprocess

def scalar():
    root=Path('crates/ocak-vk/shaders')
    q=(root/'idx_topk.comp').read_text()
    code=(root/'pe_numeric.glsl').read_text()+q[q.index('float pe_relu('):q.index('void main()')]
    source=r'''
#include <bit>
#include <cstdio>
using uint=unsigned int;
uint faults[1];
uint floatBitsToUint(float v){return std::bit_cast<uint>(v);}
float uintBitsToFloat(uint b){return std::bit_cast<float>(b);}
void atomicOr(uint& a,uint b){a|=b;}
float max(float x,float y){return x>y?x:y;}
'''
    check=r'''
int test(){
  faults[0]=0;
  if(floatBitsToUint(pe_score(-0.f))!=0 || pe_score(2.f)!=2.f ||
     floatBitsToUint(pe_score(uintBitsToFloat(1u)))!=1 || pe_relu(-2.f)!=0 || faults[0]) return 1;
  if(pe_score(-1.f)!=0 || faults[0]!=16) return 2;
  for(uint bits : {0x7f800000u,0xff800000u,0x7fc00000u,0xffc00001u}){
     float f=uintBitsToFloat(bits);
     faults[0]=0;
     if(pe_relu(f)!=0 || faults[0]!=8) return 3;
     if(pe_score(f)!=0 || faults[0]!=24) return 4;
     for(uint bit : {1u,2u,4u}) if(pe_checked(f,bit)!=0) return 5;
     if(faults[0]!=31) return 6;
  }
  return 0;
}
'''
    muts=[('control','',''),('infinity','>= 0x7f800000u','> 0x7f800000u'),
          ('minus_zero','return uintBitsToFloat(0u);','return x;'),
          ('before_max','pe_checked(dot_sum, 8u)','dot_sum'),
          ('no_atomic','atomicOr(faults[0], mask);',''),
          ('overwrite','atomicOr(faults[0], mask);','faults[0]=mask;'),
          ('negative','if ((bits >> 31u) != 0u)','if (false)')]
    main='int main(){\n'
    for i,(name,a,b) in enumerate(muts):
        if i: assert code.count(a)==1
        source+='namespace '+name+' {\n'+code.replace(a,b)+check+'}\n'
        main+=f'int r{i}={name}::test(); printf("{name} %d\\n",r{i}); if (r{i}'+('==0' if i else '!=0')+') return 1;\n'
    with tempfile.TemporaryDirectory() as d:
        src=Path(d)/'scalar.cpp'
        src.write_text('#include <initializer_list>\n'+source+main+'}\n')
        subprocess.run(['g++','-std=c++20','-O2','-fno-fast-math',src,'-o',src.with_suffix('')],check=True)
        subprocess.run([src.with_suffix('')],check=True)

def lifetime():
    # Abstract one allocation under a recording, two pending writes, drop
    # and optionally unresolved teardown. Track obligations independently.
    for mutant in ('none','skip-record','skip-half0','skip-half1','ignore-unknown','free-twice'):
        failures=cases=0
        for unknown in (False,True):
            for trace in permutations(['drop','record','half0','half1','idle']):
                if trace.index('idle') < max(trace.index(x) for x in ('record','half0','half1')): continue
                pending={'record','half0','half1'}
                dropped=False
                released=0
                blocked=unknown
                bad=False
                for event in trace:
                    if event=='drop': dropped=True
                    elif event=='idle': blocked=False
                    else: pending.remove(event)
                    pins={x for x in pending if mutant!='skip-'+x}
                    if dropped and (not released or mutant=='free-twice') and not pins and (not blocked or mutant=='ignore-unknown'):
                        released+=1
                        bad |= bool(pending or blocked)
                failures+=int(bad or released!=1)
                cases+=1
        print('release',mutant,failures,'unsafe traces /',cases)
        assert bool(failures)==(mutant!='none')

def server():
    # Already admitted worker with a detached client. A second load attempts
    # entry. Draining shutdown must not leave a later publication alive.
    for mutant in ('none','client-unlock','drain-early','late-admission'):
        failures=cases=0
        for trace in permutations('CFSDN'):
            if trace.index('S')>trace.index('D'): continue
            busy=locked=True
            closing=live=bad=False
            for event in trace:
                if event=='C' and mutant=='client-unlock': locked=False
                if event=='F': busy=locked=False; live=True
                if event=='S': closing=True
                if event=='D':
                    if locked and mutant!='drain-early': break
                    live=False
                if event=='N' and not locked and (not closing or mutant=='late-admission'):
                    bad |= busy or closing
                    live=True
            else:
                cases+=1
                failures+=int(bad or live)
        print('server',mutant,failures,'unsafe traces /',cases)
        assert bool(failures)==(mutant!='none')

def boxes():
    # Exhaustive tiny boxes with endpoints on an integer grid. Lower ID wins.
    intervals=list(combinations([-2,-1,0,1,2],2))+[(0,0)]
    n=miss=0
    for b in product(intervals,repeat=3):
        for k in (1,2):
            order=lambda v:tuple(sorted(range(3),key=lambda i:(-v[i],i))[:k])
            selected=set(order([lo for lo,hi in b]))
            pairs=[(i,j) for i in selected for j in range(3) if j not in selected]
            forced=all((b[i][0],-i)>(b[j][1],-j) for i,j in pairs)
            brute=all(set(order(v))==selected for v in product(*b))
            assert forced==brute
            miss+=int(all(b[i][0]>=b[j][1] for i,j in pairs)!=brute)
            n+=1
    print('top-k corner comparisons',n,'incorrect if tie IDs omitted',miss)
    assert miss

if __name__=='__main__':
    scalar()
    lifetime()
    server()
    boxes()
