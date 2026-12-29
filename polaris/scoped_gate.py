"""Strict development verifier. Never issue pins from the evidence being checked."""
import hashlib
from interop.engine_host import fields, label, load, need, sha, uint
from int1_gate import close


def framed(context, plan, lines):
    h = hashlib.sha256()
    for part in (b"pe.stream/1-dev", context, plan, *lines):
        h.update(len(part).to_bytes(8, "big"))
        h.update(part)
    return h.hexdigest()


def verify(context, plan, lines, outer, *, opening_pin, receipt_pin, delivery=None, delivery_pin=None):
    """Pins supplied independently by the caller. No claim to authenticate that caller."""
    ctx = load(context)
    fields(ctx, "campaign run process writer stream opening build build_sha256 manifest_sha256 "
                "model_sha256 session first_epoch plan_sha256 bindings_sha256")
    for k in ("campaign", "run", "process", "writer", "stream", "build"):
        label(ctx[k])
    for k in ("opening", "build_sha256", "manifest_sha256", "model_sha256", "plan_sha256", "bindings_sha256"):
        sha(ctx[k])
    need(hashlib.sha256(context).hexdigest() == sha(opening_pin), "opening pin")
    need(hashlib.sha256(outer).hexdigest() == sha(receipt_pin), "receipt pin")
    need(hashlib.sha256(plan).hexdigest() == ctx["bindings_sha256"], "bindings pin")
    bindings, seal = load(plan), load(outer)
    fields(seal, "schema receipt stream_sha256 lines bytes")
    need(seal["schema"] == "pe.stream/1-dev", "version")
    need(type(lines) is list and type(bindings) is list and
         0 < len(bindings) == len(lines) == uint(seal["lines"]) <= 100000, "coverage")
    need(all(type(b) is bytes and 0 < len(b) <= 524289 and b.endswith(b"\n")
             and b.count(b"\n") == 1 for b in lines), "framing")
    need(uint(seal["bytes"]) == sum(map(len, lines)), "length")
    need(framed(context, plan, lines) == sha(seal["stream_sha256"]), "scope or stream")
    session, first = uint(ctx["session"]), uint(ctx["first_epoch"])
    receipts = set()
    for i, binding in enumerate(bindings):
        fields(binding, "key link")
        k, link = binding["key"], binding["link"]
        fields(k, "run build model_sha256 session epoch request")
        fields(link, "attempt stream ordinal receipt plan_sha256 origin")
        need(all(k[f] == ctx[f] for f in ("run", "build", "model_sha256"))
             and uint(k["session"]) == session and (i != 0 or uint(k["epoch"]) == first)
             and link["stream"] == ctx["stream"] and link["plan_sha256"] == ctx["plan_sha256"],
             "wrong execution")
        token = sha(link["receipt"])
        need(token not in receipts, "duplicate receipt")
        receipts.add(token)
    need((delivery is None) == (delivery_pin is None), "delivery scope")
    if delivery is not None:
        need(hashlib.sha256(delivery).hexdigest() == sha(delivery_pin), "delivery pin")
    result = close(lines, bindings, seal["receipt"], None if delivery is None else load(delivery))
    return dict(result, authenticated=False, freshness_proved=False)

