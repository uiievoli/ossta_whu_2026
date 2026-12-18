import io
import json
from http.client import IncompleteRead
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from app import embed


class ApiResilienceTests(unittest.TestCase):
    def response(self,*args,**kwargs):
        return io.BytesIO(json.dumps({'data':[{'index':0,'embedding':[3,4]}]}).encode())

    def test_incomplete_response_is_retried(self):
        with patch('app.urllib.request.urlopen',side_effect=[IncompleteRead(b''),self.response()]) as request,patch('app.time.sleep'):
            result=embed({'kind':'api','model':'fake','base_url':'https://example.test/v1'},['query'],query=True)
            self.assertEqual(result,[[0.6,0.8]])
            self.assertEqual(request.call_count,2)

    def test_document_cache_does_not_cache_queries(self):
        with tempfile.TemporaryDirectory() as tmp,patch('app.ROOT',Path(tmp)),patch('app.urllib.request.urlopen',side_effect=self.response) as request:
            config={'kind':'api','model':'fake','base_url':'https://example.test/v1'}
            embed(config,['same document'])
            embed(config,['same document'])
            self.assertEqual(request.call_count,1)
            embed(config,['same document'],query=True)
            embed(config,['same document'],query=True)
            self.assertEqual(request.call_count,3)


if __name__=='__main__':
    unittest.main()
