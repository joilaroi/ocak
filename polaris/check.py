"""Source and offline policy tests, not a Rust or Vulkan execution."""
from pathlib import Path
import re
import struct
import subprocess
import tomllib
from inventory import inspect

vk = Path("crates/ocak-vk")
engine = Path("crates/ocak-engine/src")
for crate in ("cli", "engine", "vk"):
    cargo = Path(f"crates/ocak-{crate}/Cargo.toml")
    assert "polaris-fp32" in tomllib.loads(cargo.read_text())["features"]

for words, expected in [([0x30016, 1, 32], False), ([0x30016, 1, 16], True),
                        ([0x20011, 1, 0x20011, 9], True), ([0x20011, 6912], True)]:
    data = [0x07230203, 0, 0, 0, 0] + words
    assert inspect(struct.pack(f"<{len(data)}I", *data))["filtered"] == expected
for bad in (b"", struct.pack("<6I", 0x07230203, 0, 0, 0, 0, 0), struct.pack("<6I", 0x07230203, 0, 0, 0, 0, 0x30016)):
    try:
        inspect(bad)
    except ValueError:
        continue
    raise AssertionError("invalid module accepted")
print("3 Cargo manifests, 7 SPIR-V policy fixtures (Python)")

qc = (engine / "qwen4_exec.rs").read_text()
for projection, stride in [("gate", "rb_g"), ("up", "rb_u"), ("down", "rb_d")]:
    slices = [line for line in qc.splitlines() if f"&{projection}_all[" in line]
    assert len(slices) == 2 and all(line.count(stride) == 2 for line in slices)
    assert f"f.{projection}_exps.info.ty.row_bytes(f.{projection}_exps.k())" in qc
assert "rows_dot_q8(ty_u, uw, rb_u," in qc and "rows_dot_q8(ty_g, gw, rb_g," in qc
assert "rb_gu" not in qc
for name, count in (("generate", 2), ("slots", 1)):
    assert (engine / f"engine/{name}.rs").read_text().count("repeat_penalty == 1.0") >= count
qv = (engine / "qwen4_vk.rs").read_text()
assert "as u64 / 16 + 1" not in qv and qv.count("check_receipt(status_bits, expected)?") == 4
assert "slots.min(128) >= self.min_slots" in qv
print("mixed strides, sampler, pages, cache floor and four readback paths (source)")

def preprocess(shader, *defs):
    text = (vk / "shaders" / (shader + ".comp")).read_text()
    text = re.sub(r"^#(?:extension|version).*", "", text, flags=re.M)
    return subprocess.run(["cpp", "-P", "-undef", "-nostdinc", "-I", str(vk/"shaders"),
                           *["-D"+d for d in defs], "-"], input=text, text=True,
                          capture_output=True, check=True).stdout

build = (vk / "build.rs").read_text()
from profile import check_profile, rust_jobs
from artifacts import recipes
macro = check_profile(build)
expected_jobs = recipes(build)
formats = re.findall(r'\("[a-z0-9_]+", "([A-Z0-9_]+)"\)', build.split("let tiled = [")[1].split("];")[0])
assert len(formats) == 25
cases = [("qmm_tiled", fmt, mode) for fmt in formats for mode in ("GROUPED", "UNGROUPED")]
cases += [("attn_sparse",), ("attn_sparse", "KV_V4"), ("attn_sparse", "KV_K4", "KV_V4"),
          ("attn_sparse", "KV_K4", "KV_V2")]
for case in cases:
    out = preprocess(*case, macro)
    assert not re.search(r"float16_t|f16vec|PE_|spirv_instruction", out), case
    if case[0] == "qmm_tiled":
        assert "shared float ws[" in out and "shared float xs[" in out
        assert ("16u * 2u" if case[2] == "GROUPED" else "16u * 8u") in out
assert "shared float16_t ws[" in preprocess("qmm_tiled", "Q4_K")
assert "f16vec2" in preprocess("attn_sparse")
print(f"{len(cases)} FP32 and 2 original shader expansions (cpp only)")
rust_jobs(build, {(s, frozenset([*defs, macro])) for s, *defs in cases})
assert {(Path(src).stem, frozenset(a[2:] for a in args)) for src, args in expected_jobs.values()} == {
    (s, frozenset([*defs, macro])) for s, *defs in cases
}
print("102 expected output names (offline), 54 distinct recipes")
