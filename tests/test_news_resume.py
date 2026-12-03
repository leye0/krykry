import unittest,tempfile,json,urllib.error
from pathlib import Path
from datetime import date
from unittest.mock import patch,Mock
from krykry.history import acquire_news,retry_delay
from krykry.news import fetch_day

class ResumeTest(unittest.TestCase):
    def test_retry_only_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); records=root/"days"; records.mkdir()
            fetch_day("2023-01-01",records,True,lambda _:b'{"articles":[]}',lambda _:None)
            getter=Mock(side_effect=[OSError("temporary"),b'{"articles":[]}',b'{"articles":[]}'])
            with patch("krykry.history.bounds",return_value=(date(2023,1,1),date(2023,1,3))):
                m=acquire_news(2023,root,getter=getter,sleeper=lambda _:None)
                self.assertTrue(m["complete"]); self.assertEqual(m["reused_days"],1)
                self.assertEqual(m["downloaded_days"],2); self.assertEqual(getter.call_count,3)
                getter.reset_mock()
                m=acquire_news(2023,root,getter=getter,sleeper=lambda _:None)
                getter.assert_not_called(); self.assertEqual(m["reused_days"],3)
    def test_persist_partial_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            getter=Mock(side_effect=[b'{"articles":[]}',OSError("unavailable")])
            with patch("krykry.history.bounds",return_value=(date(2023,1,1),date(2023,1,2))):
                with self.assertRaises(RuntimeError):
                    acquire_news(2023,root,rounds=1,getter=getter,sleeper=lambda _:None)
                m=json.loads((root/"manifest.json").read_text())
                self.assertEqual(m["missing_days"],["2023-01-02"])
                getter=Mock(return_value=b'{"articles":[]}')
                m=acquire_news(2023,root,getter=getter,sleeper=lambda _:None)
                getter.assert_called_once(); self.assertTrue(m["complete"])
    def test_rate_limit_respects_header(self):
        e=urllib.error.HTTPError("https://example.test",429,"rate",{"Retry-After":"90"},None)
        self.assertEqual(retry_delay(e),90)
