"""Regression tests for model edits and in-place atomic index rebuilds."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from app import Store


class RebuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name) / 'example.db')
        self.doc = self.store.document({'title':'sample', 'text':'vector search'})['id']
        self.model = self.store.state()['models'][0]['id']

    def build(self):
        return self.store.build({'model_id':self.model, 'name':'demo', 'size':40, 'overlap':6})['id']

    def snapshot(self):
        with self.store.connect() as db:
            return [db.execute('SELECT * FROM ' + table).fetchall() for table in ('indexes','vectors')]

    def test_rebuild_stale_index_preserves_identity_and_other_indexes(self):
        first, other = self.build(), self.build()
        self.store.document({'title':'updated', 'text':'data ' * 16}, self.doc)
        self.assertEqual(self.store.rebuild(first)['id'], first)
        indexes = {i['id']:i for i in self.store.state()['indexes']}
        self.assertEqual(set(indexes), {first,other})
        item = indexes[first]
        self.assertFalse(item['stale'])
        self.assertTrue(indexes[other]['stale'])
        self.assertEqual((item['name'],item['size'],item['overlap'],item['count']), ('demo',40,6,3))
        hits = self.store.compare({'question':'data','index_ids':[first]})['results'][0]['hits']
        self.assertEqual({h['title'] for h in hits}, {'updated'})

    def test_edit_and_switch_only_after_rebuild(self):
        self.model = self.store.model({'name':'old', 'config':{
            'kind':'local', 'model':'A', 'revision':'abc', 'device':'cpu'}})['id']
        def fake(config, texts, query=False):
            return [[1,0] if config['model']=='A' else [0,1,0] for text in texts]
        with patch('app.embed', side_effect=fake) as encode:
            index = self.build()
            self.store.model({'name':'new', 'config':{'model':'B','revision':'xyz',
                              'query_prefix':'query: ', 'batch_size':12}}, self.model)
            old = self.store.state()['indexes'][0]
            self.assertTrue(old['config_changed'])
            self.assertFalse(old['stale'])
            self.store.compare({'question':'vector','index_ids':[index]})
            self.assertEqual(encode.call_args.args[0]['model'],'A')
            self.store.rebuild(index)
            fresh = self.store.state()['indexes'][0]
            self.assertFalse(fresh['config_changed'])
            self.assertEqual(fresh['dimension'], 3)
            self.assertEqual(fresh['config']['revision'], 'xyz')
            self.assertEqual(fresh['config']['query_prefix'], 'query: ')
            self.assertEqual(fresh['config']['device'], 'cpu')
            self.assertEqual(fresh['config']['batch_size'], 12)

    def test_endpoint_credentials_are_isolated_and_never_persisted(self):
        self.model = self.store.model({'name':'a', 'config':{
            'kind':'api','model':'test','dimensions':2,'base_url':'https://one.example/v1',
            'key_env':'EXAMPLE_ENV','api_key':'original-secret'}})['id']
        with patch('app.embed',return_value=[[1,0]]) as encode:
            index = self.build()
            self.store.model({'name':'b','config':{'api_key':'','dimensions':None}},self.model)
            self.assertTrue(self.store.state()['models'][-1]['key_available'])
            self.store.model({'name':'c','config':{'base_url':'https://two.example/v1'}},self.model)
            model = self.store.state()['models'][-1]
            self.assertFalse(model['key_available'])
            self.assertFalse(model['config']['key_env'])
            self.assertNotIn('dimensions', model['config'])
            self.store.credentials({'model_id':self.model,'api_key':'new-secret'})
            self.store.compare({'question':'test','index_ids':[index]})
            self.assertEqual(encode.call_args.args[0]['api_key'], 'original-secret')
            self.store.rebuild(index)
            self.assertEqual(encode.call_args.args[0]['api_key'], 'new-secret')
            self.assertNotIn('secret', json.dumps(self.store.state()))

    def test_baseline_rename_and_deleted_model_snapshot(self):
        index = self.build()
        self.store.model({'name':'renamed','config':{'kind':'word'}},self.model)
        self.assertFalse(self.store.state()['indexes'][0]['config_changed'])
        self.store.delete('models',self.model)
        self.store.document({'title':'changed','text':'vector again'},self.doc)
        self.store.rebuild(index)
        item = self.store.state()['indexes'][0]
        self.assertTrue(item['model_missing'])
        self.assertFalse(item['stale'])

    def test_invalid_edit_cannot_change_existing_model(self):
        original = self.store.state()
        for data in ({'name':'bad', 'config':{'kind':'api'}}, {'name':'  ', 'config':{}}):
            with self.assertRaises(ValueError):
                self.store.model(data,self.model)
        with self.assertRaises(ValueError):
            self.store.model({'name':'test','config':{}},'unknown')
        with self.assertRaises(ValueError):
            self.store.rebuild('unknown')
        self.assertEqual(original, self.store.state())

    def test_encoder_and_insert_failures_leave_original_intact(self):
        index = self.build()
        saved = self.snapshot()
        with patch('app.embed', side_effect=ValueError('offline')), self.assertRaises(ValueError):
            self.store.rebuild(index)
        self.assertEqual(self.snapshot(), saved)
        with patch('app.embed', return_value=[]), self.assertRaises(ValueError):
            self.store.rebuild(index)
        self.assertEqual(self.snapshot(), saved)
        with self.store.connect() as db:
            db.execute("CREATE TRIGGER fail BEFORE INSERT ON vectors BEGIN SELECT RAISE(ABORT,'failed'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.rebuild(index)
        self.assertEqual(self.snapshot(), saved)
        self.store.compare({'question':'vector','index_ids':[index]})

    def test_changes_during_encoding_cancel_rebuild(self):
        index = self.build()
        initial = self.snapshot()
        def encode(config, texts):
            change()
            return [[1,0]]
        for change in (lambda: self.store.model({'name':'renamed','config':{}}, self.model),
                       lambda: self.store.document({'title':'changed','text':'new'},self.doc)):
            with patch('app.embed', side_effect=encode), self.assertRaisesRegex(ValueError,'构建期间'):
                self.store.rebuild(index)
            self.assertEqual(self.snapshot(), initial)
        change = lambda: self.store.delete('indexes',index)
        with patch('app.embed', side_effect=encode), self.assertRaisesRegex(ValueError,'索引已删除'):
            self.store.rebuild(index)
        self.assertEqual(self.snapshot(), [[],[]])

    def test_query_cannot_mix_vector_generations(self):
        index = self.build()
        from app import embed
        def encode(config, texts, query=False):
            if query:
                self.store.rebuild(index)
            return embed(config, texts, query)
        with patch('app.embed', side_effect=encode), self.assertRaisesRegex(ValueError,'检索期间'):
            self.store.compare({'question':'vector', 'index_ids':[index]})
