import io
import json
import os
import unittest
from unittest.mock import patch
from rag import generate, validate_answer


HITS=[{'chunk_id':'c','doc_id':'d','title':'Evidence','start':0,'end':20,'text':'Alice lives in Paris.'}]


class RagTests(unittest.TestCase):
    def test_truncation_gets_one_compact_retry(self):
        content={'answer':'Paris','explanation':'Evidence says Paris.','citations':[1],'insufficient_evidence':False}
        responses=[io.BytesIO(json.dumps({'choices':[{'finish_reason':'length','message':{'content':'partial'}}]}).encode()),
                   io.BytesIO(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':json.dumps(content)}}]}).encode())]
        with patch.dict(os.environ,{'TEST_RAG_KEY':'fake'}),patch('rag.urllib.request.urlopen',side_effect=responses) as request:
            answer=generate('Where?',HITS,{'key_env':'TEST_RAG_KEY','model':'test','base_url':'https://example.test/v1'})
        self.assertEqual(request.call_count,2)
        self.assertTrue(answer['compact_retry'])
        self.assertEqual(answer['answer'],'Paris')
    def test_rejects_unknown_sources(self):
        with self.assertRaises(ValueError):
            validate_answer({'answer':'Paris','explanation':'Evidence','citations':[2],'insufficient_evidence':False},HITS)

    def test_rejects_uncited_answer(self):
        with self.assertRaises(ValueError):
            validate_answer({'answer':'Paris','explanation':'Evidence','citations':[],'insufficient_evidence':False},HITS)

    def test_insufficient_evidence_clears_answer(self):
        answer=validate_answer({'answer':'guess','explanation':'Missing','citations':[],'insufficient_evidence':True},HITS)
        self.assertEqual(answer['answer'],'')

    def test_request_is_grounded_and_thinking_is_disabled(self):
        captured=[]
        def response(req,**kwargs):
            captured.append(json.loads(req.data))
            content={'answer':'Paris','explanation':'The passage states it.','citations':[1],'insufficient_evidence':False}
            return io.BytesIO(json.dumps({'choices':[{'finish_reason':'stop','message':{'content':json.dumps(content)}}]}).encode())
        with patch.dict(os.environ,{'TEST_RAG_KEY':'fake'}),patch('rag.urllib.request.urlopen',side_effect=response):
            answer=generate('Where does Alice live?',HITS,{'key_env':'TEST_RAG_KEY','model':'test','base_url':'https://example.test/v1'})
        self.assertFalse(captured[0]['enable_thinking'])
        self.assertFalse(captured[0]['enable_search'])
        self.assertEqual(json.loads(captured[0]['messages'][1]['content'])['evidence'][0]['text'],HITS[0]['text'])
        self.assertEqual(answer['sources'][0]['doc_id'],'d')
