"""Uses published fixtures only. Does not execute scripts from the input archive."""
import json
import sys
import zipfile
from pq import qualify

with zipfile.ZipFile(sys.argv[1]) as z:
    base = "R1-IF-001/"
    cases = json.loads(z.read(base + "esperados.json"))
    exports = 0
    for case in cases:
        raw = z.read(base + case["file"])
        code, result = qualify(raw)
        assert code == case["exit"], (case, result)
        if code != 2:
            for k, v in case["expected"].items():
                assert result[k] == v, (case, result)
            fields = json.loads(raw.decode("utf-8-sig"))
            del fields["schema"]
            rc, summary = qualify(json.dumps(fields).encode(), True)
            assert rc == code and qualify(json.dumps(summary).encode()) == (code, result)
            exports += 1
    print(f"R1-IF-001: {len(cases)} classifications, {exports} exports, {len(cases)-exports} rejections")
