"""Offline gate wrapping Monitor bind_stream.bind. Never assigns numerical status."""
def complete(bound, ledger, planned):
    def require(ok):
        if not ok: raise ValueError("unclosed or inconsistent terminal stream")
    counts = ("attempted","rejected_keys","channel_drops","received","complete_lines","confirmed","unconfirmed")
    require(type(ledger) is dict and set(ledger)==set(counts)|{"failure"})
    require(all(type(ledger[k]) is int and 0<=ledger[k]<2**64 for k in counts))
    require(type(planned) is int and 0 < planned <= 100000)
    require(ledger["failure"] is None and ledger["rejected_keys"]==ledger["channel_drops"]==ledger["unconfirmed"]==0)
    require(all(ledger[k]==planned for k in ("attempted","received","complete_lines","confirmed")))
    require(bound["closed_without_loss"] is True and not bound["missing"] and bound["final_drops"]==0)
    require(len(bound["records"])==planned)
    names=set()
    expected=None
    for i,rec in enumerate(bound["records"]):
        h=rec["host"]
        k=h["key"]
        link=h["link"]
        require(link["ordinal"]==i and link["attempt"] not in names and h["prior_drops"]==0)
        names.add(link["attempt"])
        here=(k["session"],k["epoch"])
        require(expected is None or here==expected)
        require(h["retire"] is (h["outcome"] in ("cancelled","device_lost","reload")))
        expected=(k["session"],k["epoch"]+int(h["retire"]))
    return {"closed":True,"terminals":planned,"qualification":False}
