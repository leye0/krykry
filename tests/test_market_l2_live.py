import unittest
from krykry.market_l2_live import Book, Metrics, equivalent, compare_window

def row(i,s,p,q,a=0):return dict(id=i,side=s,price=p,qty=q,action=a)
class L2Tests(unittest.TestCase):
    def test_atomic_update_and_gap(self):
        b=Book();self.assertTrue(b.apply([row(1,0,99,2),row(2,1,101,3)],True))
        self.assertTrue(b.apply([row(3,0,99,0,2),row(4,0,100,1)],False))
        self.assertEqual(b.top(),([(100,1)],[(101,3)]))
        self.assertFalse(b.apply([row(6,1,101,4,1)]))
        self.assertIsNone(b.top());self.assertEqual(b.gaps,1)
    def test_absolute_quantity_and_deletion(self):
        b=Book();b.apply([row(1,0,99,2),row(2,1,101,3)],True)
        b.apply([row(3,0,99,5,1)])
        self.assertEqual(b.top()[0][0],(99,5))
        b.apply([row(4,0,99,5,2)])
        self.assertIsNone(b.top())
    def test_window_not_future(self):
        a=([(99,2)],[(101,3)])
        b=([(98,2)],[(101,3)])
        rest={"bids":[[99,2]],"asks":[[101,3]]}
        self.assertTrue(compare_window([(1,a),(3,b)],b,2,2.5,rest)["bbo_match"])
        self.assertFalse(compare_window([(3,a)],a,1,2,rest)["bbo_match"])
        self.assertTrue(equivalent(a,a,1));self.assertFalse(equivalent(a,b,1))
    def test_metrics(self):
        m=Metrics()
        a=([(99,2)],[(101,3)])
        b=([(100,2)],[(101,3)])
        m.observe(0,a);m.observe(1,b);m.observe(1.5,a);m.observe(2,a)
        r=m.report()
        self.assertEqual(r["bbo_price_changes"],2)
        self.assertEqual(r["reversals_within_1s"],1)
        self.assertEqual(r["bbo_residence_seconds_completed"]["p50"],.5)
        self.assertEqual(r["observed_seconds"],2)
if __name__=="__main__":unittest.main()
