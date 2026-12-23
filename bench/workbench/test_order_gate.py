import json
import unittest
from order_gate import submit, verify

ORDERS = 'sku,units,owner,state\nC,5,"Z, J",new\nB,5,Jim,new\n'
HEADER = 'id,sku,revision,status,measure,value,unit\n'
OTHER = 'n,C,8,approved,order,5,each\n'
CAP = 'r,B,5,approved,storage capacity,10,each\n'
ORDER = 'v,B,2,approved,order,3,each\n'
HOLD = dict(action='hold', units=5, sku='B', sources=['r'], change_dollars=0)
UPDATE = dict(action='update', units=3, sku='B', sources=['v'], change_dollars=-12)
OUT = ORDERS.replace('B,5', 'B,3')


class GateTest(unittest.TestCase):
    def test_scope_and_noop(self):
        for sku, source in [('C','n'), ('B','n'), ('B','r')]:
            d = dict(HOLD, sku=sku, sources=[source], action='update')
            self.assertIsNone(verify(ORDERS, HEADER+CAP+OTHER, 'B', 6, ORDERS, json.dumps(d)).approved)
        self.assertTrue(verify(ORDERS, HEADER, 'B', 6, ORDERS, json.dumps(dict(HOLD, sources=[]))).approved)

    def test_hold_conflict_and_duplicate(self):
        reg = HEADER+ORDER+'q,B,2,approved,order,4,each\n'
        self.assertFalse(verify(ORDERS, reg, 'B', 6, OUT, json.dumps(UPDATE)).approved)
        for sources, ok in [(['v','q'],True), (['q'],False), (['q','v','q'],False)]:
            self.assertEqual(bool(verify(ORDERS, reg, 'B', 6, ORDERS, json.dumps(dict(HOLD, sources=sources))).approved), ok)

    def test_cells(self):
        for bad in [OUT[0:OUT.index('C,')]+OUT[OUT.index('B,'):], OUT+OUT.splitlines(True)[1],
                    OUT.replace('Jim','Sam'), ORDERS, OUT.replace('B,3','B,4'), None,
                    '\n'.join([OUT.splitlines()[i] for i in (0,2,1)])]:
            self.assertFalse(verify(ORDERS, HEADER+ORDER, 'B', 6, bad, json.dumps(UPDATE)).approved)

    def test_types_and_authority(self):
        reg = HEADER+ORDER+CAP+OTHER+'t,B,7,draft,order,8,each\ny,B,6,withdrawn,order,7,each\n'
        ok = json.dumps(UPDATE)
        self.assertTrue(verify(ORDERS, reg, 'B', 6, OUT, ok).approved)
        for bad in [reg+ORDER, reg.replace('3,each','3,pack'), reg.replace('v,B,2','v,B,1.5')]:
            self.assertFalse(verify(ORDERS, bad, 'B', 6, OUT, ok).approved)
        for bad in ['{}', None, '{"units":3,'+ok[1:], json.dumps(dict(UPDATE, units=True)),
                    json.dumps(dict(UPDATE,change_dollars=12)),json.dumps(dict(UPDATE,sources=['r']))]:
            self.assertFalse(verify(ORDERS, reg, 'B', 6, OUT, bad).approved)

    def test_repair_once(self):
        calls = []
        def repair(errors):
            calls.append(errors)
            return draft
        draft = {'revised.csv': OUT, 'decision.json':json.dumps(UPDATE)}
        self.assertFalse(submit(ORDERS, HEADER+CAP, 'B', 6, draft, repair).approved)
        self.assertEqual(len(calls), 1)
        self.assertTrue(submit(ORDERS, HEADER+ORDER, 'B', 6, draft, repair).approved)
        self.assertEqual(len(calls), 1)
        self.assertTrue(submit(ORDERS, HEADER+ORDER, 'B', 6, {}, repair).approved)
        self.assertEqual(len(calls), 2)
