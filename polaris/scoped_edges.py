"""Fresh synthetic bindings. Local hashes simulate an external fixture, not custody."""
import json
from hashlib import sha256
from int1_edges import synthetic, receipt, links, deliveries
from scoped_gate import framed, verify


def wire(value):
    return json.dumps(value, separators=(",", ":")).encode()


def pin(data):
    return sha256(data).hexdigest()


def example(run="r", writer="worker", key=None):
    lines = [synthetic("cancelled", 7, 1), synthetic("length", 8, 2)]
    if run != "r":
        lines = [line.replace(b'"run": "r"', json.dumps({"run": run}).encode()[1:-1]) for line in lines]
    bindings = links(lines)
    plan = wire(bindings)
    ctx = dict(campaign="c", run=run, process="p", writer=writer, stream="s", opening="a"*64,
               build="test", build_sha256="b"*64, manifest_sha256="c"*64,
               model_sha256="b"*64, session=1, first_epoch=7, plan_sha256="e"*64,
               bindings_sha256=pin(plan))
    if key:
        ctx.update(key)
    context = wire(ctx)
    seal = dict(schema="pe.stream/1-dev", receipt=receipt(2), lines=2, bytes=sum(map(len,lines)),
                stream_sha256=framed(context,plan,lines))
    return context, plan, lines, seal, wire(deliveries(bindings))


def check(v, *, outer_pin=None, open_pin=None):
    ctx,plan,lines,seal,delivery = v
    raw = wire(seal)
    return verify(ctx,plan,lines,raw,opening_pin=open_pin or pin(ctx),receipt_pin=outer_pin or pin(raw),
                  delivery=delivery,delivery_pin=pin(delivery))


def refuse(v, message, **kw):
    try:
        check(v, **kw)
    except ValueError as ex:
        if str(ex)!=message:
            raise
        print("rejected", message)
        return
    raise AssertionError(message)


if __name__ == "__main__":
    if not __debug__: raise RuntimeError("no -O")
    assert framed(b"{}", b"[]", [b"one\n",b"two\n"]) == "80062652a03d379a0fcd059b00b549070679456440d9b6b475200c6434682684"
    a = example()
    for v in (a, example("z"), example(writer="second")):
        result = check(v)
        assert result["closed"] and result["delivery_checked"] and not any(
            result[k] for k in ("qualification","authenticated","freshness_proved"))
    for v in (example("z"),example(writer="second")):
        refuse((*a[:3],v[3],a[4]), "scope or stream")
    refuse(example(key={"session":2}), "wrong execution")
    refuse(example(key={"first_epoch":6}), "wrong execution")
    refuse(a, "opening pin", open_pin="d"*64)
    refuse(a, "receipt pin", outer_pin="d"*64)
    v = example()
    v[2].reverse()
    refuse(v, "scope or stream")
    v = example()
    v[2][0] = v[2][0][:-1]
    refuse(v, "framing")
    v = example()
    v[3]["receipt"]["producer"]["rejected_keys"] = 1
    refuse(v,"unclosed or inconsistent terminal stream")
    v = example()
    v[3]["receipt"]["writer"]["finished"] = False
    refuse(v,"incomplete writer")
    v = example()
    v[3]["Lines"] = 2
    refuse(v,"duplicate")
    v = example()
    v[3]["bytes"] += 1
    refuse(v,"length")
    v = example()
    v[3]["lines"] = 0
    refuse(v,"coverage")
    print("PASS 3 positive, 13 negative. Synthetic producer and witness only.")

