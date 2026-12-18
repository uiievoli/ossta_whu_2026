import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from app import Store


class CredentialTests(unittest.TestCase):
    def test_key_can_be_set_using_existing_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=Store(Path(tmp)/'test.db')
            ident=store.model({'name':'cloud','config':{'kind':'api','model':'fake','base_url':'https://example.test/v1','key_env':'NOT_SET_TEST_KEY'}})['id']
            store.document({'title':'test','text':'Evidence'})
            with patch('app.embed',return_value=[[1,0]]):
                index=store.build({'model_id':ident})['id']
            with self.assertRaisesRegex(ValueError,'API Key'):
                store.compare({'question':'test','index_ids':[index]})
            store.credentials({'index_ids':[index],'api_key':'synthetic-key'})
            with patch('app.embed',return_value=[[1,0]]) as encoder:
                store.compare({'question':'test','index_ids':[index]})
                self.assertEqual(encoder.call_args.args[0]['api_key'],'synthetic-key')
    def test_keys_are_memory_only_and_existing_indexes_use_updated_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.db'
            store=Store(path)
            ident=store.model({'name':'test','config':{'kind':'api','model':'fake','base_url':'https://example.test/v1','api_key':'test-private-key'}})['id']
            store.document({'title':'test','text':'Some text to index'})
            observed=[]
            def encode(config,texts,query=False):
                observed.append(config.get('api_key'))
                return [[1,0] for _ in texts]
            with patch('app.embed',side_effect=encode):
                index=store.build({'model_id':ident})['id']
                store.credentials({'model_id':ident,'api_key':'replacement-private-key'})
                store.compare({'question':'test','index_ids':[index]})
            self.assertEqual(observed,['test-private-key','replacement-private-key'])
            self.assertNotIn('private-key',json.dumps(store.state()))
            with store.connect() as db:
                for table in ('models','indexes'):
                    self.assertNotIn('private-key',' '.join(r[0] for r in db.execute(f'SELECT config FROM {table}')))
            self.assertFalse(Store(path).state()['models'][-1]['key_available'])

    def test_generation_key_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=Store(Path(tmp)/'test.db')
            store.credentials({'model_id':'__generation__','api_key':'fake-key'})
            self.assertEqual(store.api_keys['__generation__'],'fake-key')
            with self.assertRaises(ValueError):
                store.credentials({'model_id':'unknown','api_key':'fake'})
            with self.assertRaises(ValueError):
                store.model({'name':'bad','config':{'api_key':'bad\nkey'}})
