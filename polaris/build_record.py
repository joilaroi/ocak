"""Offline build evidence for the proposed pq.build-record/1. Never runs the payload."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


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


def record(dest, exe, manifest, features, target, profile, tree, version, lock):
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
            spec = json.loads(data)
            expected = 'polaris-fp32' if 'polaris-fp32' in features else 'stock'
            if spec['profile'] != expected or not spec['jobs'] or not spec['compiler']:
                raise ValueError('shader profile or provenance')
            for job in spec['jobs'].values():
                if not re.fullmatch('[a-f0-9]{64}', (job.get('spirv') or {}).get('sha256', '')):
                    raise ValueError('missing module')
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
    a = p.parse_args()
    if subprocess.check_output(['git', 'status', '--porcelain']):
        p.error('requires clean tree and outputs outside the checkout')
    tree = subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], text=True).strip()
    print(record(**vars(a), tree=tree, version=subprocess.check_output(['rustc', '-Vv'], text=True),
                 lock=Path('Cargo.lock')))
