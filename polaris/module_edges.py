"""Proof of file binding only. The tiny synthetic instruction is not an executable shader."""
from build_record import strict_manifest, verify_modules
import hashlib, struct, tempfile
from pathlib import Path

def refuse(label, fn):
    try: fn()
    except ValueError as err:
        if str(err)!=label: raise
        print('rejected:',label)
    else: raise AssertionError(label)

with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    f=root/'probe.spv'
    blob=struct.pack('<7I',0x07230203,0x10000,0,1,0,0x20011,1)
    job={'spirv':{'sha256':hashlib.sha256(blob).hexdigest()}}
    doc=dict(profile='stock',jobs=dict(probe=job))
    check=lambda:verify_modules(doc,root)
    refuse('module file',check)
    f.write_bytes(blob[:-1]+b'x')
    refuse('module digest',check)
    f.write_bytes(blob)
    check()
    print('synthetic file matched (not validated SPIR-V)')
    f.rename(root/'alias')
    f.symlink_to('alias')
    refuse('module file',check)
    refuse('duplicate manifest key',lambda:strict_manifest(b'{"jobs":{"a":1,"A":2}}'))
    doc['jobs']={'../alias':job}
    refuse('module name',check)
