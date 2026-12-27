"""Cold-cache CPU control for one dispatched batch per step. No policy selection."""
class Lrfu:
    def __init__(self, slots):
        if type(slots) is not int or not 1 <= slots <= 128:
            raise ValueError('slots')
        self.stamps = [0]*slots
        self.owner = [None]*slots
        self.clock = 0

    def step(self, ids):
        if not ids or len(ids)>len(self.owner) or any(type(i) is not int or not 0<=i<2**32 for i in ids):
            raise ValueError('batch')
        if self.clock >= 2**32-22:
            raise OverflowError('rebase before GPU stamp overflow')
        self.clock += 1
        table = {e:i for i,e in enumerate(self.owner) if e is not None}
        live = {table[e] for e in ids if e in table}
        for slot in live:
            self.stamps[slot] = min(max(self.stamps[slot],self.clock)+4, self.clock+16)
        hits = sum(e in table for e in ids)
        fills = []
        for e in ids:
            if e in table:
                continue
            v = min((i for i in range(len(self.owner)) if i not in live),key=lambda i:(self.stamps[i],i))
            table.pop(self.owner[v],None)
            self.owner[v] = e
            table[e] = v
            self.stamps[v] = self.clock
            live.add(v)
            fills.append([e,v])
        return dict(mapped=[table[e] for e in ids],fills=fills,hits=hits,deduplicated=len(ids)-hits-len(fills))
