"""Run after a fresh Polaris build. No network, pipeline creation or GPU execution."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
from inventory import inspect
from profile import flag, require, vk


def recipes(build):
    macro = "-D" + flag(build)
    table = build.split("let tiled = [")[1].split("];")[0]
    formats = re.findall(r'\("([a-z0-9_]+)", "([A-Z0-9_]+)"\)', table)
    jobs = {}
    for key, fmt in formats:
        for prefix, mode in [("qmmt", "UNGROUPED"), ("qmmg", "GROUPED")]:
            for suffix in ([""] if fmt in ("F16", "F32", "BF16") else ["", "_p16"]):
                jobs[f"{prefix}_{key}{suffix}"] = ("shaders/qmm_tiled.comp", ("-D"+fmt, "-D"+mode, macro))
    for base in ["attn_sparse", "attn_sparse_f2"]:
        for suffix, args in [("", ()), ("_q4", ("-DKV_K4", "-DKV_V4")), ("_v4", ("-DKV_V4",)),
                             ("_k4v2", ("-DKV_K4", "-DKV_V2"))]:
            jobs[base+suffix] = ("shaders/attn_sparse.comp", (*args, macro))
    require(len(jobs) == 102 and len(set(jobs.values())) == 54, "recipe count")
    return jobs


def validate(out):
    expected = recipes((vk/"build.rs").read_text())
    actual = {}
    for line in (out/"pe-jobs.tsv").read_text().splitlines():
        name, src, args = line.split("\t")
        require(name not in actual, "duplicate job")
        actual[name] = (src, tuple(args.split()))
    require({n: v for n, v in actual.items() if v[0] in {a for a, _ in expected.values()}} == expected, "catalogue mismatch")
    for name in expected:
        spv = out/(name + ".spv")
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
        meta = inspect(spv.read_bytes())
        require(not meta["filtered"] and 32 in meta["float_widths"], name)
    print("Validated 102 target modules", Counter(s for s, _ in expected.values()))


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
