"""Compile the production scalar GLSL predicates verbatim. No GPU or subgroup emulation."""
from pathlib import Path
import tempfile, subprocess

prefix = """#include <cmath>
using std::isnan; using std::isinf; using uint=unsigned;
uint aux[2]={}; void atomicOr(uint& a,uint b){a|=b;}
"""
tests = """
int main(){
 if(pe_logit(-2.f)!=-2.f || aux[0] || pe_fault(3,4,0.5f,false)) return 10;
 for(float x : (float[3]){NAN, INFINITY, -INFINITY}){
   aux[0]=0;
   if(pe_logit(x)!=0.f || aux[0]!=1) return 11;
   if(pe_fault(0,4,x,false)!=2) return 12;
 }
 if(pe_fault(4,4,1,false)!=2) return 13;
 if(pe_fault(0,4,1,true)!=4) return 14;
 if(pe_fault(1,4,-1,false)!=2) return 15;
 if(pe_fault(4,4,-1,true)!=6) return 16;
}
"""
source=Path('crates/ocak-vk/shaders/pe_route.glsl').read_text()
with tempfile.TemporaryDirectory() as d:
    for old,new,code in [('','','0'),('atomicOr(aux[0], 1u);','',11),('isinf(value)','false',11),
                         ('isnan(weight)','false',12),('id >= count','id > count',13),
                         ('duplicate ?','false ?',14),('weight < 0.0','false',15)]:
        if old and source.count(old)!=1: raise ValueError(old)
        exe=Path(d)/'control'
        subprocess.run(['g++','-std=c++17','-x','c++','-','-o',exe],input=prefix+source.replace(old,new)+tests,text=True,check=True)
        actual=subprocess.run([exe]).returncode
        if actual!=int(code): raise AssertionError((old,actual))
        print('baseline OK' if not old else f'KILLED {old} => {new!r} exit={actual}')
