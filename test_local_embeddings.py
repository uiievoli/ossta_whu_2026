import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from app import embed
import local_embeddings


class LocalTests(unittest.TestCase):
    def test_prefix_cache_normalization_and_truncation_guard(self):
        created=[]
        texts_seen=[]
        class Fake:
            max_seq_length=8
            def __init__(self,*args,**kwargs):
                created.append((args,kwargs))
            def tokenizer(self,texts,**kwargs):
                return {'input_ids':[[1]*len(t.split()) for t in texts]}
            def encode(self,texts,**kwargs):
                texts_seen.extend(texts)
                return SimpleNamespace(tolist=lambda:[[3,4] for _ in texts])
        with patch.dict(sys.modules,{'sentence_transformers':SimpleNamespace(SentenceTransformer=Fake)}),patch.dict(local_embeddings._models,{},clear=True):
            config={'kind':'local','model':'fake','device':'cpu','revision':'fixed','query_prefix':'query: ','document_prefix':'passage: '}
            self.assertEqual(embed(config,['hello'],query=True),[[0.6,0.8]])
            embed(config,['document'])
            self.assertEqual(texts_seen,['query: hello','passage: document'])
            self.assertEqual(len(created),1)
            self.assertEqual(created[0][1]['revision'],'fixed')
            self.assertFalse(created[0][1]['trust_remote_code'])
            with self.assertRaisesRegex(ValueError,'token'):
                embed(config,['word '*20])


if __name__=='__main__':
    unittest.main()
