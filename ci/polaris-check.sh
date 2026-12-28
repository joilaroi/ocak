#!/usr/bin/env bash
set -euo pipefail
case "${PE_PROFILE:?}" in
 normal) features=(); vkfeatures=();;
 polaris-fp32) features=(--features ocak-cli/polaris-fp32); vkfeatures=(--features polaris-fp32);;
 *) exit 2;;
esac
export CARGO_TARGET_DIR="$(mktemp -d)"
git rev-parse HEAD
git rev-parse HEAD^{tree}
sha256sum Cargo.lock
rustc +1.97.0 -Vv
cargo +1.97.0 -V
glslc --version
spirv-val --version
dpkg-query -W libvulkan-dev
: "${PE_SHADER_PREFIX:?Missing shader toolchain}"
for tool in glslc spirv-val spirv-dis; do
 test "$(command -v "$tool")" = "$PE_SHADER_PREFIX/bin/$tool"
 sha256sum "$PE_SHADER_PREFIX/bin/$tool"
done
# Compile a real specialization which failed in CI-01, before Cargo.
probe="$(mktemp -d)"
glslc --target-env=vulkan1.3 -O -DQ4_K -DACT256 crates/ocak-vk/shaders/qmm_q8.comp -o "$probe/qmm.spv"
spirv-val --target-env vulkan1.3 "$probe/qmm.spv"
rm -rf "$probe"
# Separate shader compilation from the engine check; no GPU execution.
cargo +1.97.0 check --locked -p ocak-vk "${vkfeatures[@]}"
python3 - "$CARGO_TARGET_DIR" <<'PY'
import pathlib, sys, hashlib, subprocess
root=pathlib.Path(sys.argv[1])
inv=list(root.glob('debug/build/ocak-vk-*/out/pe-jobs.tsv'))
assert len(inv)==1, f'Expected one shader inventory, got {len(inv)}'
p=inv[0]; names=[s.split('\t')[0] for s in p.read_text().splitlines()]
assert names and len(names)==len(set(names)), 'Empty or duplicate inventory'
actual={f.stem for f in p.parent.glob('*.spv')}
assert actual==set(names), 'Inventory mismatch'
for name in sorted(names):
 f=p.parent/(name+'.spv')
 subprocess.run(['spirv-val','--target-env','vulkan1.3',str(f)],check=True)
 print(hashlib.sha256(f.read_bytes()).hexdigest(), name)
print('Validated shader modules:',len(names))
PY
cargo +1.97.0 check --locked --workspace --all-targets "${features[@]}"
cargo +1.97.0 test --locked -p ocak-cpu -p ocak-kv -p ocak-gguf -p ocak-tok -p ocak-sysfs --lib
