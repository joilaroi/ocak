"""Reconcile a native admission record independently in bytes."""
def validate(a):
    def get(k):
        v=a[k]
        if type(v) is not int or not 0<=v<2**64: raise ValueError(k)
        return v
    total=get("total")
    if not total or len(a["uuid"])!=16: raise ValueError("identity")
    if (a["budget"] is None)!=(a["usage"] is None): raise ValueError("incomplete")
    usable=total if a["budget"] is None else max(0,min(total,get("budget"))-get("usage"))
    if a["physical_free"] is not None: usable=min(usable,get("physical_free"))
    held=sum(get(k) for k in ("margin","reserve","weights","scratch","staging","kv","other","transient"))
    if get("planned_experts")>get("expert_limit") or held+a["expert_limit"]>usable:
        raise ValueError("overcommitted")
    return usable-held-a["planned_experts"]

if __name__=="__main__":
    a=dict(uuid=[1]*16,total=8192,budget=6000,usage=3000,physical_free=4096,margin=512,reserve=256,
           weights=1000,scratch=100,staging=500,kv=400,other=0,transient=32,expert_limit=200,planned_experts=100)
    assert validate(a)==100
    for change in (dict(expert_limit=956),dict(usage=3001),dict(staging=2**64),dict(total=0),
                   dict(usage=None),dict(physical_free=2999),dict(planned_experts=201),dict(reserve=-1)):
        try: validate({**a,**change})
        except ValueError: pass
        else: raise AssertionError(change)
    print("heap replay: exact plan, 8 invalid records rejected incl. M08 over-admission")
