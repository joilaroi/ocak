"""Generate offline build evidence. Run at repository root, after building, before deployment."""
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(raw):
    words = struct.unpack(f"<{len(raw)//4}I", raw)
    if len(words) <= 5 or words[0] != 0x07230203:
        raise ValueError("header")
    caps, widths, bindings, local = [], [], [], []
    i = 5
    while i < len(words):
        n = words[i] >> 16
        op = words[i] & 65535
        if n == 0 or i + n > len(words):
            raise ValueError("truncated instruction")
        args = words[i+1:i+n]
        if op == 17:
            cap, = args
            caps.append(cap)
        if op == 22:
            _, width = args
            widths.append(width)
        if op == 71 and len(args) == 3 and args[1] == 33:
            bindings.append(args[2])
        if op == 16 and len(args) == 5 and args[1] == 17:
            local.append(args[2:])
        i += n
    return dict(capabilities=sorted(caps), float_widths=sorted(widths), bindings=sorted(bindings),
                local_size_literal=local, filtered=bool(set(caps) & {8, 9, 6912} or 16 in widths))


def run(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def inventory(out, binary):
    if run("git", "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("use a clean checkout and redirect output outside it")
    pin = "74b0f707b0c11ca4192c79d581bd9b0bf84f2208"
    run("git", "merge-base", "--is-ancestor", pin, "HEAD")
    shaders = {}
    vk = Path("crates/ocak-vk")
    for line in (out / "pe-jobs.tsv").read_text().splitlines():
        name, src, defs = line.split("\t")
        path = out / (name + ".spv")
        raw = path.read_bytes()
        meta = inspect(raw)
        if name in shaders:
            raise ValueError("duplicate job " + name)
        if src in ("shaders/qmm_tiled.comp", "shaders/attn_sparse.comp"):
            if "-DPOLARIS_FP32" not in defs.split() or meta["filtered"]:
                raise ValueError("wrong profile " + name)
        shaders[name] = dict(src=src, defines=defs.split(), sha256=digest(path), **meta)
    if not {"qmmt_q4_k", "qmmg_q4_k", "attn_sparse", "moe_topk_softmax"} <= shaders.keys():
        raise ValueError("incomplete catalogue")
    files = [Path("Cargo.lock"), vk / "build.rs", *(vk / "shaders").rglob("*")]
    return dict(pin=pin, commit=run("git", "rev-parse", "HEAD"), binary_sha256=digest(binary),
                rustc=run("rustc", "-Vv"), cargo=run("cargo", "-V"), modules=shaders,
                inputs={p.as_posix(): digest(p) for p in sorted(files) if p.is_file()})


if __name__ == "__main__":
    print(json.dumps(inventory(*map(Path, sys.argv[1:])), indent=2))


def workgroup_payload(raw):
    """Adapted from PE-AUD-02 limites.py. Literal payload only, excludes alignment and driver use."""
    w=struct.unpack(f'<{len(raw)//4}I',raw)
    types,constants,variables={},{},[]
    i=5
    while i<len(w):
        n,op=w[i]>>16,w[i]&65535
        if not n or i+n>len(w): raise ValueError('instruction')
        a=w[i+1:i+n]
        if op in (21,22,23,24,28,30,32): types[a[0]]=op,a[1:]
        elif op==43 and len(a)==3: constants[a[1]]=a[2]
        elif op==59 and a[2]==4: variables.append(a[0])
        i+=n
    def size(t):
        op,a=types[t]
        if op in (21,22): return a[0]//8
        if op in (23,24): return size(a[0])*a[1]
        if op==28: return size(a[0])*constants[a[1]]
        if op==32: return size(a[1])
        return sum(size(x) for x in a)
    try: return sum(map(size,variables))
    except (KeyError,RecursionError): return None
