"""Offline checks. Optional rustc executes the same job builder used by Cargo."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib

engine = Path("crates/ocak-engine/src")
vk = Path("crates/ocak-vk")


def require(ok, tag):
    if not ok:
        raise AssertionError(tag)


def slots(core, api, gen):
    require('const SLOTS_ENABLED: bool = !cfg!(feature = "polaris-fp32");' in core, "profile")
    body = core.split("pub fn supports_multi_slot(&self) -> bool {")[1].split("}")[0].strip()
    require(body=="advertise_slots(self.cfg.canvas.is_none(), self.cfg.is_hybrid, || self.exec.supports_hybrid_slots())", "adapter")
    body=core.split("fn advertise_slots(")[1].split("{")[1].split("}")[0].strip().replace("backend()", "backend")
    # Translate only this closed Boolean grammar, never execute repository text.
    from itertools import product
    import ast
    expr = body.replace("self.cfg.canvas.is_none()", "plain").replace("self.cfg.is_hybrid", "hybrid")
    expr = expr.replace("self.exec.supports_hybrid_slots()", "backend").replace("SLOTS_ENABLED", "allowed")
    expr = expr.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
    def value(node, env):
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not value(node.operand, env)
        if isinstance(node, ast.BoolOp):
            return (all if isinstance(node.op, ast.And) else any)(value(n, env) for n in node.values)
        raise AssertionError("unexpected capability syntax")
    tree = ast.parse(expr.strip(), mode="eval").body
    for allowed, plain, hybrid, backend in product([False, True], repeat=4):
        env = dict(allowed=allowed, plain=plain, hybrid=hybrid, backend=backend)
        expected = False if not allowed or not plain else (backend if hybrid else True)
        require(value(tree, env) == expected, "advertisement")
    require("if SLOTS_ENABLED {\n        Ok(())\n    } else {\n        Err(EngineError::Unsupported" in core, "admission")
    for fn in ["open_slot", "begin_slot_chunked", "advance_prefill", "finish_slot", "step_slots", "resume_solo"]:
        source = gen if fn == "resume_solo" else api
        require(source.split("pub fn " + fn)[1].split("{", 1)[1].lstrip().startswith("require_slots()?;"), fn)
    require(api.count("self.prepare_slot(") == 2, "constructors")
    require("!SLOTS_ENABLED || (self.cfg.is_hybrid && !req.images.is_empty())" in api, "solo")
    require("req.images.is_empty() && self.supports_multi_slot() && !self.hybrid_pending" in api, "chunks")
    require("pub fn can_hand_over(&self) -> bool {\n        self.supports_multi_slot()" in gen, "handover")
    require("if !self.can_hand_over() || !req.images.is_empty()" in gen, "yield")
    require("let mut yield_now = if SLOTS_ENABLED { yield_now } else { None };" in gen, "decode")
    server = Path("crates/ocak-server/src")
    require((server/"state.rs").read_text().count(".supports_multi_slot()") == 2, "metadata")
    require("if !active.engine.supports_multi_slot() || alone || active.engine.needs_solo" in
            (server/"batch.rs").read_text(), "dispatch")


def flag(build):
    # Fail closed for edits to the supported Rust fragment. Never supply a missing flag.
    body = build.split("fn shader_jobs()", 1)[1].split("#[test]", 1)[0]
    pattern = r'''if cfg!\(feature = "polaris-fp32"\) \{
        for \(_, src, defs\) in &mut jobs \{
            if matches!\(src.as_str\(\), "shaders/qmm_tiled.comp" \| "shaders/attn_sparse.comp"\) \{
                defs.retain\(\|d\| d != "-DPACK16" && d != "-DFDOT2"\);
                defs.push\("-D([A-Z0-9_]+)".into\(\)\);
            \}
        \}
    \}
    jobs
\}'''
    m = re.search(pattern.replace(".", r"\."), body.rstrip())
    require(m and m[1] == "POLARIS_FP32", "activation")
    main = build.split("fn shader_jobs()", 1)[0]
    require("let jobs = shader_jobs();" in main and "compile(&compiler, name, src, defs," in main
            and main.count(".args(defs)") == 3, "compiler arguments")
    return m[1]


def mutation(label, check):
    try:
        check()
    except AssertionError as error:
        if str(error) != label:
            raise
        print("DETECTED", label)
        return
    raise AssertionError("surviving mutation: " + label)


def check_profile(build):
    core, api, gen = [(engine/p).read_text() for p in ("engine.rs", "engine/slots.rs", "engine/generate.rs")]
    slots(core, api, gen)
    print("16 capability cases from source predicate")
    for name, edges in [("cli", {"ocak-engine/polaris-fp32", "ocak-vk/polaris-fp32"}),
                        ("engine", {"vulkan", "ocak-vk/polaris-fp32"}), ("vk", set())]:
        features = tomllib.loads(Path(f"crates/ocak-{name}/Cargo.toml").read_text())["features"]
        require(set(features["polaris-fp32"]) == edges, name)
    macro = flag(build)
    mutation("advertisement", lambda: slots(core.replace("SLOTS_ENABLED && plain", "plain"), api, gen))
    entry = api.index("pub fn begin_slot_chunked(")
    body = api.index("{", entry) + 1
    pos = api.index("require_slots()?;", body)
    require(not api[body:pos].strip(), "unexpected mutation site")
    removed = api[:pos] + api[pos+len("require_slots()?;"):]
    mutation("begin_slot_chunked", lambda: slots(core, removed, gen))
    mutation("decode", lambda: slots(core, api, gen.replace("if SLOTS_ENABLED { yield_now } else { None }", "yield_now")))
    mutation("activation", lambda: flag(build.replace('defs.push("-DPOLARIS_FP32".into());', '')))
    mutation("compiler arguments", lambda: flag(build.replace(".args(defs)", "", 1)))
    return macro


def rust_jobs(build, expected):
    if not shutil.which("rustc"):
        print("SKIP rustc: catalogue and compiled mutation")
        return
    with tempfile.TemporaryDirectory() as d:
        path = Path(d).resolve()
        source = path/"build.rs"
        exe = path/"jobs.exe"
        for enabled, mutant in [(False, False), (True, False), (True, True)]:
            source.write_text(build.replace('defs.push("-DPOLARIS_FP32".into());', '') if mutant else build)
            args = ["--cfg", 'feature="polaris-fp32"'] if enabled else []
            subprocess.run(["rustc", "--edition=2021", "--test", source, "-o", exe, *args], check=True)
            result = subprocess.run([exe, "--nocapture"], text=True, capture_output=True)
            if mutant:
                require(result.returncode == 101 and "profile_jobs" in result.stderr and "attn_sparse" in result.stderr, "compiled mutation")
                continue
            require(result.returncode == 0, result.stderr)
            if enabled:
                actual = set()
                for line in result.stdout.splitlines():
                    if line.startswith("JOB\t"):
                        _, name, src, args = line.split("\t")
                        actual.add((Path(src).stem, frozenset(a.removeprefix("-D") for a in args.split())))
                require(actual == expected, "real job catalogue")
        print("rustc: stock + Polaris, 102 outputs / 54 recipes, mutant detected")
