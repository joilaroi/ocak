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
