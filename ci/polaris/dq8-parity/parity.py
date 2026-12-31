import subprocess, sys, os, array
# uso: parity.py <shaders_base> <shaders_cand> <pasta_vetores>
base, cand, d = sys.argv[1:]
env = dict(os.environ, LP_NATIVE_VECTOR_WIDTH='256', VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/lvp_icd.json')
n = 524032; open(f'{d}/pc','wb').write(bytes(4)); open(f'{d}/zero','wb').write(bytes(n*4))
nan = lambda x: (x & 0x7f800000) == 0x7f800000 and x & 0x7fffff
bad = 0
for t in ['Q8_0','IQ1_S','IQ1_M','IQ2_XXS','IQ2_XS','IQ2_S','IQ3_XXS','IQ3_S']:
    out = {}
    for side, inc in (('base', base), ('cand', cand)):
        spv = f'{d}/{t}-{side}.spv'
        subprocess.run(['glslc','--target-env=vulkan1.3',f'-I{inc}',f'-D{t}',f'{d}/dq8_unit.comp','-o',spv], check=True)
        subprocess.run(['spirv-val','--target-env','vulkan1.3',spv], check=True)
        subprocess.run(['./run',spv,str(n//8),'1','1',f'{d}/pc','1',f'{d}/out',f'{d}/{t}.w',f'{d}/zero',f'{d}/pc',f'{d}/tbl'], check=True, env=env, capture_output=True)
        out[side] = array.array('I', open(f'{d}/out','rb').read()[:n*4])
    ref = array.array('I', open(f'{d}/{t}.ref','rb').read())
    a, b = out['base'], out['cand']
    def cmp(x, y):
        diff = [i for i in range(n) if x[i] != y[i]]
        return len(diff), sum(1 for i in diff if not (nan(x[i]) and nan(y[i])))
    r = (cmp(a,b), cmp(a,ref), cmp(b,ref)); bad += r[0][1] + r[2][1]
    print(f'{t:8} n={n} base/cand={r[0]} base/cpu={r[1]} cand/cpu={r[2]} nan={sum(1 for x in ref if nan(x))} inf={sum(1 for x in ref if x & 0x7fffffff == 0x7f800000)}')
sys.exit(1 if bad else 0)
