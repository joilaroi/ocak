"""Offline R1-IF-001 export from an observed final counter record. Python >= 3.11."""
import json
import re
import sys
from pathlib import Path

M = 2**63 - 1
KEYS = set("schema prompt p d g eos pending elapsed_ns first_publication_ns terminal sent_bytes ack_bytes envelope_changed".split())


def require(ok, field):
    if not ok:
        raise ValueError(field)


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate key")
    return data


def number(value, field, lo=0, hi=M):
    require(type(value) is int and lo <= value <= hi, field)


def decode(raw, export=False):
    require(len(raw) <= 96 * 1024**2, "input size")
    obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    require(type(obj) is dict, "root")
    if export:
        require("schema" not in obj, "expected raw final counters")
        obj["schema"] = "pq.summary/1"
    require(KEYS <= obj.keys() <= KEYS | {"F14"}, "members")
    require(obj["schema"] == "pq.summary/1", "schema")
    for key in ("eos", "pending", "envelope_changed"):
        require(type(obj[key]) is bool, key)
    for key in ("prompt", "p", "d", "g", "sent_bytes"):
        number(obj[key], key)
    require(obj["prompt"] <= obj["p"] <= obj["d"], "position")
    require(obj["d"] - obj["prompt"] == obj["g"], "decisions")
    require(obj["d"] - obj["p"] == int(obj["pending"]), "pending")
    require(not obj["eos"] or obj["g"] > 0, "eos")
    require(obj["terminal"] in ("success", "failed", "cancelled", "unknown"), "terminal")
    if obj["ack_bytes"] is not None:
        number(obj["ack_bytes"], "ack_bytes", hi=obj["sent_bytes"])
    elapsed = obj["elapsed_ns"]
    if elapsed is not None:
        number(elapsed, "elapsed_ns", 1)
    if obj["first_publication_ns"] is not None:
        number(obj["first_publication_ns"], "first_publication_ns", hi=elapsed or M)
        require(obj["g"] > 0, "first publication without decision")
    if obj["envelope_changed"] or "F14" in obj:
        a = obj.get("F14")
        require(type(a) is dict and set(a) == {"reason", "requested", "admitted"}, "F14")
        require(type(a["reason"]) is str and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._+-]{0,127}", a["reason"]), "reason")
        for key in ("requested", "admitted"):
            number(a[key], key)
    return obj


def qualify(raw, export=False):
    try:
        obj = decode(raw, export)
    except (ValueError, RecursionError) as err:
        return 2, {"status": "rejected", "error": str(err)}
    t = obj["elapsed_ns"]
    code = 3 if t is None or obj["terminal"] == "unknown" else 0
    if export:
        return code, obj
    return code, dict(status="partial" if code else "consistent", T1_ns=obj["first_publication_ns"],
                      T2_ids_s=obj["g"] * 10**9 / t if not code and obj["terminal"] == "success" else None,
                      **{k: obj[k] for k in ("g", "terminal", "ack_bytes")})


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("check", "export"):
        sys.exit("pq.py check summary.json | pq.py export final-counters.json")
    with Path(sys.argv[2]).open("rb") as src:
        status, result = qualify(src.read(96 * 1024**2 + 1), sys.argv[1] == "export")
    print(json.dumps(result, allow_nan=False))
    sys.exit(status)
