import json
from pathlib import Path
import tempfile
import unittest
from build_record import record, checked_version

V = 'rustc 1.97.1 (fixture)\nrelease: 1.97.1\nhost: x86_64-test\nLLVM version: 1.2\ncommit-hash: ' + '1'*40


class Identity(unittest.TestCase):
    def test_bad_version(self):
        for v in [V.replace('1.97.1','1.97.0'), V.replace('LLVM','llvm'), V+'\nrelease: 1.97.1']:
            with self.assertRaises(ValueError):
                checked_version(v)

    def test_uncompiled(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            for k in ['exe','lock']:
                (d/k).write_bytes(b'synthetic')
            (d/'manifest').write_text(json.dumps(dict(profile='stock',compiler='fixture',jobs={'a':{}})))
            with self.assertRaisesRegex(ValueError, 'missing module'):
                record(d/'build', d/'exe', d/'manifest', [], 'host','test','a'*40,V,d/'lock')
            self.assertFalse((d/'build/build.json').exists())
