import unittest
import numpy as np
from krykry.paper_universe_audit import restrict
class AccessAuditTests(unittest.TestCase):
    def test_only_accessible_events(self):
        e=np.array([[True,False,True],[False,True,True]])
        np.testing.assert_array_equal(restrict(e,["A","B","C"],{"A","B"}),[[True,False,False],[False,True,False]])
