"""Core invariants and local HTTP embedding-contract integration tests."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from app import Store, chunks, embed


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(Path(self.temp.name)/'test.db')
        self.doc = self.store.document({'title':'证据','text':'embedding vector index model isolation retrieval'})['id']
        self.models = self.store.state()['models']

    def build(self, model=0):
        return self.store.build({'model_id':self.models[model]['id'],'size':80,'overlap':10})['id']

    def test_independent_indexes_and_comparison(self):
        a,b = self.build(0),self.build(1)
        result = self.store.compare({'question':'embedding vector','index_ids':[a,b],'k':3})
        self.assertTrue(result['comparable'])
        self.assertEqual(len(result['results']),2)
        self.assertEqual(result['results'][0]['hits'][0]['doc_id'],self.doc)
        self.store.delete('indexes',a)
        self.assertEqual(len(self.store.compare({'question':'vector','index_ids':[b]})['results']),1)

    def test_document_change_blocks_old_index(self):
        ident = self.build()
        self.store.document({'title':'改后','text':'changed evidence'},self.doc)
        self.assertTrue(self.store.state()['indexes'][0]['stale'])
        with self.assertRaisesRegex(ValueError,'过期'):
            self.store.compare({'question':'vector','index_ids':[ident]})

    def test_delete_document_removes_its_vectors(self):
        self.build()
        self.store.delete('documents',self.doc)
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM vectors').fetchone()[0],0)

    def test_snapshot_survives_model_config_delete(self):
        ident = self.build()
        self.store.delete('models',self.models[0]['id'])
        self.assertEqual(len(self.store.compare({'question':'vector','index_ids':[ident]})['results']),1)

    def test_chunking_preserves_positions(self):
        text = 'abcdefghijklmnopqrstuvwxyz'*4
        parts = chunks(text,32,5)
        for start,end,part in parts:
            self.assertEqual(text[start:end],part)
        self.assertEqual(parts[-1][1],len(text))
        with self.assertRaises(ValueError):
            chunks(text,32,32)

    def test_api_reorders_response_and_applies_prefix(self):
        captured=[]
        class Mock(BaseHTTPRequestHandler):
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                captured.append(data)
                result={'data':[{'index':i,'embedding':[i+1,1]} for i in reversed(range(len(data['input'])))]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())
            def log_message(self,*args):
                pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Mock)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            config={'kind':'api','base_url':f'http://127.0.0.1:{server.server_port}/v1','model':'mock','query_prefix':'query: '}
            config.update(batch_size=2,dimensions=2)
            vectors=embed(config,['first','second','third'],query=True)
            self.assertEqual(captured[0]['input'],['query: first','query: second'])
            self.assertEqual(captured[1]['input'],['query: third'])
            self.assertEqual(captured[0]['dimensions'],2)
            self.assertLess(vectors[0][0],vectors[1][0])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
