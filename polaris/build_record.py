"""Offline build evidence for the proposed pq.build-record/1. Never runs the payload."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import os
import stat
from inventory import inspect


def strict_manifest(data):
    def pairs(xs):
        if len({k.casefold() for k, _ in xs}) != len(xs):
            raise ValueError('duplicate manifest key')
        return dict(xs)
    doc = json.loads(data.decode('utf8'), object_pairs_hook=pairs)
    json.dumps(doc, allow_nan=False, ensure_ascii=False).encode()
    return doc


def verify_modules(spec, module_dir):
    """Local source check before exporting. Requires a stable build directory.
    Neither an attestation of embedding nor protection against concurrent writers.
    """
    for name, job in spec['jobs'].items():
        digest = (job.get('spirv') or {}).get('sha256', '')
        if not re.fullmatch('[a-f0-9]{64}', digest):
            raise ValueError('missing module')
        if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.+-]*', name):
            raise ValueError('module name')
        if module_dir is None or module_dir.is_symlink() or not module_dir.is_dir():
            raise ValueError('module directory')
        path = module_dir / (name + '.spv')
        if path.is_symlink() or not path.is_file():
            raise ValueError('module file')
        flags = os.O_RDONLY | getattr(os,'O_NOFOLLOW',0) | getattr(os,'O_NONBLOCK',0) | getattr(os,'O_BINARY',0)
        with os.fdopen(os.open(path, flags), 'rb') as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError('module type')
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('module digest')
        if len(raw) % 4:
            raise ValueError('module size')
        meta = inspect(raw)
        if 'reflection' in job['spirv'] and json.loads(json.dumps(meta)) != job['spirv']['reflection']:
            raise ValueError('module reflection')
        if spec['profile']=='polaris-fp32' and '-DPOLARIS_FP32' in job.get('defines',[]) and meta['filtered']:
            raise ValueError('precision')



def checked_version(version):
    lines = version.splitlines()
    if not lines or not lines[0].startswith('rustc 1.97.1 '):
        raise ValueError('PEW-021: expected rustc 1.97.1')
    for key, pattern in [('release', '1[.]97[.]1'), ('commit-hash', '[0-9a-f]{40}'),
                         ('host', r'[\w.-]+'), ('LLVM version', r'[0-9]+(?:[.][0-9]+)+')]:
        found = [s for s in lines if s.startswith(key + ':')]
        if len(found) != 1 or not re.fullmatch(key + ': ' + pattern, found[0]):
            raise ValueError(key)
    return version


def record(dest, exe, manifest, features, target, profile, tree, version, lock, module_dir=None):
    checked_version(version)
    if not re.fullmatch('[a-f0-9]{40}', tree) or len(set(features)) != len(features):
        raise ValueError('identity')
    if not all(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9._+-]{0,127}', x) for x in [target, profile, *features]):
        raise ValueError('label')
    sources = dict(executable=exe, shader_manifest=manifest, cargo_lock=lock)
    if len({s.resolve() for s in sources.values()}) != 3:
        raise ValueError('alias')
    dest.mkdir(exist_ok=False)
    files = {}
    for key, path in sources.items():
        data = path.read_bytes()
        if not data:
            raise ValueError(key)
        if key == 'shader_manifest':
            spec = strict_manifest(data)
            expected = 'polaris-fp32' if 'polaris-fp32' in features else 'stock'
            if spec['profile'] != expected or not spec['jobs'] or not spec['compiler']:
                raise ValueError('shader profile or provenance')
            verify_modules(spec, module_dir)
            from manifest import jobs, vk
            catalog = jobs(expected == 'polaris-fp32')
            actual = {name:(job['src'], job['defines']) for name,job in spec['jobs'].items()}
            if actual != catalog or spec['build_sha256'] != hashlib.sha256((vk/'build.rs').read_bytes()).hexdigest():
                raise ValueError('incomplete or foreign module catalogue')
        (dest / key).write_bytes(data)
        files[key] = dict(path=key, sha256=hashlib.sha256(data).hexdigest())
    obj = dict(schema='pq.build-record/1', tree=tree, rustc=version, target=target,
               profile=profile, features=sorted(features), files=files)
    wire = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    (dest / 'build.json').write_bytes(wire)
    return hashlib.sha256(wire).hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('dest', 'exe', 'manifest'):
        p.add_argument(name, type=Path)
    p.add_argument('target')
    p.add_argument('profile')
    p.add_argument('features', nargs='*')
    p.add_argument('--module-dir', type=Path, required=True)
    a = p.parse_args()
    if subprocess.check_output(['git', 'status', '--porcelain']):
        p.error('requires clean tree and outputs outside the checkout')
    tree = subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], text=True).strip()
    print(record(**vars(a), tree=tree, version=subprocess.check_output(['rustc', '-Vv'], text=True),
                 lock=Path('Cargo.lock')))
