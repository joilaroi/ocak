"""Independent boundary examples and source wiring checks. No model or device needed."""
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from profile import engine, require

core = (engine/"engine.rs").read_text()
cpu = (engine/"qwen4_exec.rs").read_text()
gpu = (engine/"qwen4_vk.rs").read_text()
for guard in ("if target_only && wants_draft", "let has_dflash = !target_only &&",
              "let mut mtp = if !target_only &&", "if !target_only && mtp.is_none() && matches!",
              "let mut native_mtp = !target_only &&", "set_max_verify(if target_only",
              "let prompt_lookup_on = !target_only &&", "if !target_only && mtp.is_none() {"):
    require(guard in core, guard)
require(core.index("if target_only && wants_draft") < core.index("load_draft_model(&draft_choice"), "late draft")
require(cpu.count("crate::router::conventional(") == 2, "CPU route")
require("slots.checked_mul(e)" in cpu and "n.checked_mul(nu)" in cpu, "batch size")
require("crate::placement_cost::stage_bytes(peaks)?" in cpu and "a.room()" in gpu,
        "staging")
require("Qwen4Mem::for_vulkan" in (engine/"engine/memory.rs").read_text(), "planner")
require("Qwen4Mem::from_gguf" in (engine/"qwen4_hip.rs").read_text(), "HIP isolation")
layers = [(96, 16, 32), (16, 80, 64)]
staging = sum(max(16, *column) for column in zip(*layers))
require((sum(layers[0]), max(map(sum, layers)), staging) == (144, 160, 240), "mixed peaks")
for capacity, pages in [(255,17), (256,17), (257,18), (4097,258)]:
    require((capacity+15)//16+1 == pages, "page rounding")
require([free-staging-24-18*2 for free in (299,300,301)] == [-1,0,1], "budget")
import struct
f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
logits = [0., -200., -150.]
scores = [f32(math.exp(v)) for v in logits]
rank = lambda xs: sorted(range(len(xs)), key=lambda i: (-xs[i], i))[:2]
require(rank(scores) == [0,1] and rank(logits) == [0,2] and rank([-0.,0.,-1.]) == [0,1], "router")
print("Source wiring + independent examples: staging 144/160/240, margin -1/0/+1, route 0,1 -> 0,2")
if shutil.which("rustc"):
    with tempfile.TemporaryDirectory() as tmp:
        for unit in ["router", "placement_cost"]:
            exe = Path(tmp).resolve()/(unit+".exe")
            # Test the arithmetic standalone without the Cargo-only serialization derive.
            source = Path(tmp).resolve()/(unit+".rs")
            source.write_text((engine/(unit+".rs")).read_text().replace("#[derive(serde::Serialize)]", ""))
            subprocess.run(["rustc", "--edition=2021", "--test", source, "-o", exe], check=True)
            subprocess.run([exe], check=True)
else:
    print("SKIP rustc: router, placement_cost")
