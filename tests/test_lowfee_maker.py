import unittest
from krykry.lowfee_maker import consume,decode,floor_step,replay
class LowFeeTests(unittest.TestCase):
    def test_queue(self):
        o=dict(side="buy",price=100.,ahead=2.,left=1.)
        self.assertEqual(consume(o,dict(side="SELL",price=99.,qty=10.)),0)
        self.assertEqual(consume(o,dict(side="BUY",price=100.,qty=10.)),0)
        self.assertEqual(consume(o,dict(side="SELL",price=100.,qty=1.)),0)
        self.assertEqual(consume(o,dict(side="SELL",price=100.,qty=1.5)),.5)
    def test_no_trades_no_profit(self):
        e=[dict(kind="book",t=i,recv_ms=1000*i,bid=100.,ask=101.,bq=10.,aq=10.) for i in range(60)]
        m=dict(min_qty=.01,step=.01)
        r=replay(e,m,0,3.5,5,0)
        self.assertEqual(r["net"],0)
        self.assertEqual(r["buy_fills"],0)
    def test_decode(self):
        r=decode("book",dict(type="SNAPSHOT",ts=1000,data=dict(m="X",b=[dict(p="1",c="3")],a=[dict(p="2",c="4")])),"X")[0]
        self.assertEqual(r["bq"],3)
        self.assertEqual(floor_step(.299999999,.1),.2)
