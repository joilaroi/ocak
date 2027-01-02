"""Host-only checks. Never enumerate adapters or run a model."""
import hashlib, json, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

if not __debug__:
    sys.exit('Python assertions required')
sys.dont_write_bytecode = True
import abi
profile = sys.argv[1]
assert profile in ('normal', 'polaris-fp32')
fp = profile != 'normal'
def run(*args, **kw):
    print('+', *args, flush=True)
    return subprocess.run(args, check=True, **kw)

def features(crate):
    return ['--features', crate+'/polaris-fp32'] if fp else []

run('rustc','-V')
run('glslc','--version')
run('spirv-val','--version')
run('cargo','check','--locked','--workspace','--all-targets',*features('ocak-cli'))
build = run('cargo','build','--locked','-p','ocak-cli','--message-format=json-render-diagnostics',*features('ocak-cli'),stdout=subprocess.PIPE)
dirs = {pathlib.Path(x['out_dir']) for x in map(json.loads,build.stdout.splitlines())
        if x.get('reason')=='build-script-executed' and 'ocak-vk' in x['package_id']}
assert len(dirs)==1, dirs
out = dirs.pop()
abi.check(out)
if fp:
    sparse = sorted(out.glob('attn_sparse*.spv'))
    assert sparse and (out/'attn_sparse.spv') in sparse
    for module in sparse:
        abi.no_half(module)
    print("FP32 sparse modules without Float16:",len(sparse))
modules = (out/'polaris-modules.txt').read_text().splitlines()
assert modules and len(modules)==len(set(modules))
assert set(modules)=={p.stem for p in out.glob('*.spv')}, 'Use clean target directory'
def validate(n):
    p = out/(n+'.spv')
    subprocess.run(['spirv-val','--target-env','vulkan1.3',str(p)],check=True)
    return hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name
with ThreadPoolExecutor(4) as pool:
    hashes=list(pool.map(validate, modules))
print('SPIR-V validated:',len(hashes),flush=True)
if os.environ.get('POLARIS_LOG'):
    pathlib.Path(os.environ['POLARIS_LOG']).write_text('\n'.join(hashes)+'\n')
run('cargo','test','--locked','-p','ocak-vk','--lib',*features('ocak-vk'),'--',
    'optional_storage_does_not_hide_loss_or_retirement', 'transfer_extents_do_not_wrap_or_overlap','::pe_', 'pe_pipelines::', 'transition_debits_', 'shader_limits::','every_pipeline_field_is_destroyed')
run('cargo','test','--locked','-p','ocak-engine','--lib',*features('ocak-engine'),'--',
    'disk_expert_store::tests::sidecar_', 'disk_expert_store::tests::read_shard_chunked_',
    'disk_expert_store::tests::concurrent_overlapped_', 'disk_expert_store::tests::hostile_split_',
    'disk_expert_store::tests::split_backbone_', 'disk_expert_store::tests::deferred_l2_',
    'disk_expert_store::tests::lookahead_', 'cpu_l1_lfu_protects_', 'hc3_lookahead_fold_',
    'cache_aware_l3_prune_', 'mtp_auto_gate_skips_', 'expert_cache::pe_', 'engine::seq_file::', 'engine::kv_file::tests::seq_file_', 'ring_file_',
    'slot_parking_', 'slot_history_never', 'slot_mtp_', 'lookup::tests::', 'linear_snaps::',
    'engine::image_tests::', 'linear_snaps_follow_', 'expert_disk::tests::','disco_review_tests::','polaris_i4_','dflash::ring_tests::',
    'engine::live::', 'qwen4_turn_that_began_in_a_slot_is_resumed','lending_drops_the_fewest_whole_caches',
    'expert_prune_allowed_matches_allowlist','vram_adapt_', 'exec::tests::device_loss_is_recognised', 'router::','placement_cost::','sampler::tests::','alloc_ahead::','plan_picks_disk_cached','qwen4_vk::pe_', 'pe_partial_linear_restore','polaris_i1_')
run('cargo','test','--locked','-p','ocak-cpu','-p','ocak-gguf','-p','ocak-kv','-p','ocak-tok','-p','ocak-sysfs','--lib')
run('cargo','test','--locked','-p','ocak-cpu','--test','fp32_public')
run('node','--test','ci/polaris/metrics.cjs')

run('cargo','test','--locked','-p','ocak-server','--lib',*features('ocak-engine'),'--',
    'pe_reload_policy','routes::realtime::','batch::tests::')
if not fp:
    run('cargo','test','--locked','-p','ocak-engine','--test','hostile_models','--','verify_causality::')
