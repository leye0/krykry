import unittest, tempfile, json
from pathlib import Path
from unittest.mock import Mock, patch
from krykry.news import fetch_day
from krykry.storage import atomic_json,digest
from krykry.market import archive_blob
class StorageTests(unittest.TestCase):
    def test_news_checkpoint_once_even_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); getter=Mock(return_value=b'{"articles":[]}')
            self.assertEqual(fetch_day("2025-12-03",root,True,getter,lambda _:None),([],True))
            self.assertEqual(fetch_day("2025-12-03",root,True,getter,lambda _:None),([],False))
            self.assertEqual(fetch_day("2025-12-03",root,False,getter),([],False))
            getter.assert_called_once()
    def test_offline_no_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            getter=Mock()
            self.assertEqual(fetch_day("2025-12-03",Path(tmp),False,getter),(None,False))
            getter.assert_not_called()
    def test_bad_schema_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(ValueError): fetch_day("2025-12-03",root,True,lambda _:b'{"error":"rate limit"}')
            self.assertFalse((root/"2025-12-03.json").exists())
    def test_market_zip_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            getter=Mock(return_value=b"validated fixture")
            with patch("krykry.market.DATA",Path(tmp)),patch("krykry.market.get",getter),patch("krykry.market.parse",return_value={}):
                self.assertEqual(archive_blob("example.zip"),archive_blob("example.zip"))
                getter.assert_called_once()
    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"dir"/"a.json"
            atomic_json(p,{"x":1}); self.assertEqual(json.loads(p.read_text()),{"x":1})
            self.assertEqual(digest({"x":1}),digest({"x":1}))
