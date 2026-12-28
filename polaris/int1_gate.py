"""Unqualified development gate. Put Monitor INT1 monitor/ on PYTHONPATH.
Only original lines plus the external plan are accepted. Never repair evidence.
"""
from interop.bind_stream import bind
from interop.engine_host import fields, need, uint
from interop.delivery import project
from terminal_gate import complete

def close(records, plan, receipt, deliveries=None):
    fields(receipt, 'status producer writer')
    w, p = receipt['writer'], receipt['producer']
    fields(w,'producer_dropped received written rejected discarded finished flushed error complete')
    fields(p,'attempted rejected_keys channel_drops received complete_lines confirmed unconfirmed failure')
    need(type(plan) is list and 0 < len(plan) <= 100000,'external plan')
    need(receipt['status']=='finished' and w['finished'] is True and w['flushed'] is True
         and w['complete'] is True and w['error'] is None, 'incomplete writer')
    for k in ('received','written'):
        need(uint(w[k]) == len(plan), k)
    for k in ('producer_dropped','rejected','discarded'):
        need(uint(w[k]) == 0, k)
    need(uint(p['attempted'])==len(plan) and uint(p['channel_drops'])==w['producer_dropped']
         and uint(p['received'])==w['received'] and uint(p['complete_lines'])==w['written'], 'ledger mismatch')
    # bool and int key components compare equal in Python dictionaries.
    # Check the plan independently. Bind sets ordinals in observation order.
    need(type(records) is list and len(records)==len(plan), 'line count')
    for i,b in enumerate(plan):
        fields(b,'key link')
        fields(b['key'],'run build model_sha256 session epoch request')
        for k in ('session','epoch','request'): uint(b['key'][k])
        need(uint(b['link']['ordinal'])==i,'plan order')
        need(b['link']['plan_sha256']==plan[0]['link']['plan_sha256'],'plan scope')
    bound=bind(records,plan,w['producer_dropped'])
    result=complete(bound,p,len(plan))
    for row,b in zip(bound['records'],plan,strict=True):
        host=row['host']
        need(host['key']==b['key'] and host['link']==b['link'], 'plan binding')
    if deliveries is None:
        return dict(result, delivery_checked=False)
    need(type(deliveries) is list and len(deliveries)==len(plan), 'delivery coverage')
    lookup={}
    for doc in deliveries:
        summary=project(doc)
        key=(doc['attempt'],doc['receipt'])
        need(key not in lookup,'duplicate delivery')
        lookup[key]=summary
    for row in bound['records']:
        h=row['host']
        link=h['link']
        summary=lookup.pop((link['attempt'],link['receipt']),None)
        need(summary is not None, 'delivery identity')
        expected={'stop':'success','length':'success','cancelled':'cancelled',
                  'device_lost':'failed','reload':'failed','rejected':'failed','error':'failed'}
        need(summary['terminal']==expected[h['outcome']], 'host/delivery divergence')
        # ACK is exclusively Monitor's projection of independent server events.
    return dict(result, delivery_checked=True)

def close_wire(records, plan_bytes, receipt_bytes, deliveries_bytes=None):
    """External boundary. Preserve duplicate keys until INT1 has checked them.
    INT1 limits each envelope to 1 MiB. Never split a failed envelope to retry.
    """
    from interop.engine_host import load
    plan = load(plan_bytes)
    receipt = load(receipt_bytes)
    deliveries = None if deliveries_bytes is None else load(deliveries_bytes)
    return close(records, plan, receipt, deliveries)
