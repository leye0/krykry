import unittest
import numpy as np
from krykry.micro_features import DAY,CAL,LOCK,mask_votes,forward,rolling,DELAY

def sample(n):
    rng=np.random.default_rng(42)
    p=100*np.exp(np.cumsum(rng.normal(0,.001,n)))
    q=np.full(n,2000.);x=np.column_stack((p,p,p,p,q/p,q,np.ones(n),q/p*.5,q*.5))
    return x

class FeaturesTests(unittest.TestCase):
    def test_rolling_missing(self):
        np.testing.assert_equal(rolling([1,2,np.nan,4,5],2),[np.nan,3,np.nan,np.nan,9])
    def test_forward_delayed_and_cutoff(self):
        x=sample(20);v=forward(x,5,12)
        self.assertAlmostEqual(v[0],10000*(x[DELAY+5,0]/x[DELAY,0]-1))
        self.assertTrue(np.isnan(v[5:]).all())
        x[4,0]=np.nan
        self.assertTrue(np.isnan(forward(x,5,12)[0]))
    def test_no_future_leak_and_missing_feed(self):
        n=CAL+300;x=sample(n);b=x[:,3].copy();basket=np.zeros(n)
        a=mask_votes(x,b,basket)
        y=x.copy();y[CAL+150:,:4]*=2
        z=mask_votes(y,b,basket)
        for p,q in zip(a,z):np.testing.assert_equal(p[:CAL+150],q[:CAL+150])
        self.assertTrue(np.all((a[2]&(1<<6))==0))
        self.assertTrue(np.all((a[2][:CAL]&(1<<5))==0))
        self.assertTrue(np.all((a[0]&a[1])==0))
