"""One isolated mutant per invocation. Use --plan to verify edit sites without Cargo."""
from host import run
from pathlib import Path
import tempfile,sys,shutil
v='crates/ocak-vk/src/'
e='crates/ocak-engine/src/'
cases={
'M01':(v+'context.rs','!cfg!(feature = "polaris-fp32") && vendor','vendor','pe_precision_policy'),
'M02':(v+'context.rs','bool { !cfg!(feature = "polaris-fp32") }','bool { true }','pe_precision_policy'),
'M03':(v+'pipelines.rs','&& !polaris_module_allowed(&code)','&& false','aud_carregamento'),
'M04-control':(e+'qwen4_vk.rs','if status[1] != expected','if false','pe_route_receipt'),
'M05-control':(e+'qwen4_vk.rs','check_route_status(status[0])?;','','pe_route_receipt'),
'M07':(e+'router.rs','top_softmax(x, k, cfg!(feature = "polaris-fp32"))','top_softmax(x, k, false)','pe_router_order'),
'M08a':(e+'placement_cost.rs','self.staging, self.other','0, self.other','pe_heap_contract'),
'M08b':(e+'placement_cost.rs','self.margin, self.reserve','self.margin, 0','pe_heap_contract'),
'M09-control':(e+'qwen4_vk.rs','ty.ggml() != layout.ty','false','pe_gpu_layout'),
'M10':(e+'qwen4_exec.rs','self.invalid = result.is_err();','self.invalid = false;','pe_cpu_rebuild'),
'stride':(e+'qwen4_exec.rs','rows_gu * rb_u','rows_gu * rb_g','aud_strides'),
'slots':(e+'engine.rs','SLOTS_ENABLED && plain','plain','pe_advertise'),
'group':(v+'recorder/moe.rs','&& qmmt_index(ty) < count','','pe_group'),
}
def edit(k):
    f,a,b,s=cases[k]
    data=Path(f).read_text()
    if data.count(a)!=(4 if k=='stride' else 1): raise RuntimeError(k)
    return f,data.replace(a,b),s

if __name__=='__main__':
    k=sys.argv[1]
    if k=='--plan':
        for name in cases: print('EDIT ONLY',name,edit(name)[2])
        sys.exit()
    f,data,s=edit(k)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/'mutant'
        shutil.copytree('.',root,ignore=shutil.ignore_patterns('.git','target','__pycache__'))
        run(root,d,True,s)
        (root/f).write_text(data)
        try: run(root,d,True,s)
        except AssertionError as err: print('DETECTED',k,err)
        else: raise RuntimeError('SURVIVED '+k)
