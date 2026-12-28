"""One real Rust mutation per invocation in an isolated tree. No physical tests."""
from pathlib import Path
import os,shutil,subprocess,sys,tempfile
src = Path("crates/ocak-engine/src")
obs = src/"engine/observe.rs"
gen = src/"engine/generate.rs"
cases = {
    "cause": (src/"exec.rs","Self::Interrupted(Box::new(self))","Self::Rebuild(self.to_string())","pe_cause_survives_retirement_and_drain"),
    "nan": (gen,"Ok(true) => Err(e),","Ok(true) => Err(e.partial()),","pe_nan_cause_survives_and_engine_is_reusable_cpu"),
    "cancel": (gen,"if let Err(cleanup) = self.discard_solo() {","self.retired = true; if let Err(cleanup) = self.discard_solo() {","pe_cancel_keeps_weights_discards_prefix_and_matches_fresh_cpu"),
    "epoch": (obs,'matches!(record.outcome, "cancelled" | "reload" | "device_lost")','matches!(record.outcome, "reload" | "device_lost")',"pe_epoch_closes_even_if_the_terminal_drops"),
    "foreign": (src/"residency.rs","point.owner != self.owner || ","","no_early_reuse"),
    "flush": (Path("polaris/host_sink_accounted.rs"),"if finished && flushed && error.is_none() { written } else { 0 }","written","pe_writer_failure_is_counted_even_at_shutdown"),
}

def change(name):
    path,before,after,test=cases[name]
    data=path.read_text()
    if data.count(before)!=1 or after==before: raise RuntimeError(name)
    return path,data.replace(before,after),test

def run(name,profile):
    path,data,test=change(name)
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)/'source'
        shutil.copytree('.',root,ignore=shutil.ignore_patterns('.git','target','__pycache__'))
        args=['cargo','test','--offline','--locked','-p','ocak-engine']
        args+=['--test','hostile_models'] if test.endswith('_cpu') or name=='flush' else ['--lib']
        if profile=='polaris': args+=['--features','polaris-fp32']
        args += [test,'--','--test-threads=1','--nocapture']
        for mutant in (False,True):
            if mutant: (root/path).write_text(data)
            env=dict(os.environ,CARGO_TARGET_DIR=str(Path(work)/('mutant' if mutant else 'control')),CARGO_INCREMENTAL='0')
            r=subprocess.run(args,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            print(r.stdout,flush=True)
            summary='test result: FAILED. 0 passed; 1 failed;' if mutant else 'test result: ok. 1 passed; 0 failed;'
            if (r.returncode!=0)!=mutant or summary not in r.stdout or (mutant and not any(
                test in line and 'panicked at' in line for line in r.stdout.splitlines())):
                raise RuntimeError('no attributable result for '+name)
        print('DETECTED',name,profile)

if __name__=='__main__':
    if sys.argv[1:]==['--plan']:
        for name in cases: print('EDIT ONLY',name,change(name)[2])
    elif len(sys.argv)==3 and sys.argv[2] in ('normal','polaris'): run(*sys.argv[1:])
    else: raise SystemExit('use --plan or NAME normal|polaris')
