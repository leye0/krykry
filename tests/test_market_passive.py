import unittest
from krykry.market_passive import consume, trade_rows, replay

def event(t,kind,**kw):return {"t":t,"unix":1000+t,"kind":kind,**kw}
META={"step":"0.001","min_qty":.001,"min_cost":5.}
BOOK={"bids":[[100,0.1],[99,100]],"asks":[[102,0.1],[103,100]]}
class PassiveTests(unittest.TestCase):
    def test_trade_not_snapshot(self):
        row=[42,1,.5,100,0,0,1000000,2,1]
        self.assertEqual(trade_rows({"n":"SubscribeTrades","o":[row]},1),[])
        self.assertEqual(trade_rows({"n":"TradeDataUpdateEvent","o":[row]},1)[0]["taker"],1)
    def test_queue_and_side(self):
        o={"side":"buy","price":100,"ahead":2,"remaining":1}
        self.assertEqual(consume(o,{"taker":0,"price":100,"qty":10}),0)
        self.assertEqual(consume(o,{"taker":1,"price":101,"qty":10}),0)
        self.assertEqual(consume(o,{"taker":1,"price":100,"qty":1.5}),0)
        self.assertAlmostEqual(consume(o,{"taker":1,"price":99,"qty":.75}),.25)
    def test_no_execution_from_book_disappearance(self):
        rows=[event(0,"ref",bid=100,ask=102),event(1,"book",book=BOOK),
              event(4,"book",book=BOOK),event(5,"ref",bid=100,ask=102),
              event(7,"book",book={"bids":[[99,1]],"asks":[[102,1]]}),event(8,"ref",bid=100,ask=102)]
        r=replay(rows,META,0,15)
        self.assertEqual(r["fill_events"],0)
        self.assertEqual(r["pnl_cad"],0)
    def test_confirmation_and_round_trip(self):
        rows=[event(0,"ref",bid=100,ask=102),event(1,"book",book=BOOK),
              event(2,"trade",id="early",price=100,qty=2,taker=1,exchange_unix=1002),
              event(4,"book",book=BOOK),event(5,"trade",id="buy",price=100,qty=2,taker=1,exchange_unix=1005),
              event(6,"ref",bid=100,ask=102),event(7,"book",book=BOOK),event(10,"book",book=BOOK),
              event(11,"trade",id="sell",price=102,qty=2,taker=0,exchange_unix=1011),
              event(12,"book",book=BOOK)]
        r=replay(rows,META,0,60)
        self.assertEqual(r["completed_buys"],1)
        self.assertEqual(r["completed_sells"],1)
        self.assertEqual([f["trade_id"] for f in r["fills"]],["buy","sell"])
        self.assertGreater(r["pnl_cad"],0)
    def test_no_mark_without_fresh_depth(self):
        rows=[event(0,"ref",bid=100,ask=102),event(1,"book",book=BOOK),
              event(4,"book",book=BOOK),event(5,"trade",id="buy",price=100,qty=2,taker=1,exchange_unix=1005),
              event(20,"ref",bid=100,ask=102)]
        self.assertIsNone(replay(rows,META,0,60)["pnl_cad"])
if __name__=="__main__":unittest.main()
