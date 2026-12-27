"""Offline, distinct build output per source identity, profile and mutation. No GPU."""
import hashlib, os, shutil, subprocess as sp, sys, tempfile
from pathlib import Path
import numpy as np
from inventory import inspect, workgroup_payload

def captured(out):
    files=sorted(out.glob("*.mods"))
    if len(files)!=8: raise RuntimeError("missing captures")
    for f in files:
        data=f.read_bytes()
        offset=0
        count=0
        while offset<len(data):
            size=int.from_bytes(data[offset:offset+4],"little")
            offset+=4
            module=data[offset:offset+size]
            if not size or len(module)!=size: raise RuntimeError("bad capture")
            offset+=size
            count+=1
            meta=inspect(module)
            lds=workgroup_payload(module)
            if meta["filtered"] or lds is None or lds>32768:
                raise AssertionError(f"{f.name} module {count} payload={lds} {meta}")
        print(f.name,"checked",count)

from oracle import CASES, build, inputs, oracle, E

def fixtures(d):
    expected = {}
    for c, types in CASES.items():
        decoded = build(d/f"{c}.gguf", *types)
        for n in (1,5):
            x, lg = inputs(n)
            x.tofile(d/f"{c}.{n}.x")
            lg.tofile(d/f"{c}.{n}.l")
            expected[c,n] = oracle(decoded,x,lg)
    return expected

def compare(out, expected, q8):
    # Experimental regression limits for these deterministic synthetic fixtures only.
    limit = 0.01 if q8 else 1e-5
    for (c,n), ref in expected.items():
        got = np.fromfile(out/f"{c}.{n}.out", dtype="<f4").reshape(n,E)
        error = np.max(np.abs(got-ref))/np.max(np.abs(ref))
        print(c,n,q8,error)
        if not np.isfinite(error) or error >= limit:
            raise AssertionError("mixed stride divergence")

def run(root, work, profile, suite, q8=0):
    root,work = Path(root).resolve(),Path(work).resolve()
    src = work/"fixtures"
    src.mkdir(exist_ok=True)
    expected = fixtures(src)
    out = Path(tempfile.mkdtemp(dir=work))
    h = hashlib.sha256()
    for path in sorted((root/"crates").rglob("*"))+[root/"Cargo.lock",root/"Cargo.toml"]:
        if path.is_file():
            h.update(path.relative_to(root).as_posix().encode()+b"\0"+hashlib.sha256(path.read_bytes()).digest())
    target = work/(h.hexdigest()+("-pe" if profile else "-stock"))
    env = dict(os.environ, AUD_IN=str(src), AUD_OUT=str(out), OCAK_CPU_Q8=str(q8),
               CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0")
    crate = "ocak-vk" if suite in ("aud_carregamento","pe_precision_policy","pe_interface_limits","pe_group") else "ocak-engine"
    crate = {"pe_layout":"ocak-gguf","pe_existing_digest":"ocak-cli"}.get(suite,crate)
    target_args = ["--bin","ocak"] if crate=="ocak-cli" else ["--lib"]
    flags = ["--features","polaris-fp32"] if profile and crate!="ocak-gguf" else []
    extra = ["--ignored"] if suite in ("aud_carregamento","aud_strides","pe_cpu_branch","pe_cpu_rebuild") else []
    r=sp.run(["cargo","test","--locked","--offline",*target_args,"-p",crate,*flags,suite,"--",*extra,
              "--nocapture","--test-threads=1"],env=env,cwd=root,capture_output=True,text=True)
    log=r.stdout+r.stderr
    print(log)
    if "running 0 tests" in log or "running " not in r.stdout:
        raise RuntimeError("no test executed")
    if r.returncode:
        if "test result: FAILED" not in r.stdout:
            raise RuntimeError("build or harness failure")
        raise AssertionError("test failed: "+suite)
    if suite=="aud_carregamento" and profile: captured(out)
    if suite=="aud_strides":
        compare(out,expected,q8)

if __name__=="__main__":
    if not shutil.which("cargo"):
        sys.exit("Cargo unavailable")
    with tempfile.TemporaryDirectory() as work:
        for profile in [False,True]:
            for suite in ["pe_qsa","pe_interface_limits","pe_cache_events","pe_snapshot","pe_cpu_branch","pe_observer","pe_advertise","pe_group","pe_gpu_layout","pe_heap_contract","pe_layout","pe_layers","pe_existing_digest","pe_route_receipt","pe_router_order","route_contract","pe_recovery_classes","profile_admission","pe_cpu_rebuild","aud_carregamento","pe_precision_policy","aud_strides"]:
                run(".",work,profile,suite)
            run(".",work,profile,"aud_strides",1)
