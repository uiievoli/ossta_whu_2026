import json
from pathlib import Path
import tempfile
import unittest
from app import Store
from benchmark_2wiki import prepare
from evidence import EvidenceView


class EvidenceTests(unittest.TestCase):
    def test_partial_sentence_coverage_is_not_full_and_gold_not_in_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            row={'id':'q','question':'Who?','answer':'SECRET GOLD','type':'inference','evidences':[['A','father','B']],
                 'context':{'title':['A'],'sentences':[['A long supporting sentence.','Other.']]},
                 'supporting_facts':{'title':['A'],'sent_id':[0]}}
            (root/'source.json').write_text(json.dumps([row]),encoding='utf-8')
            view=EvidenceView(root/'source.json',root/'absent.json')
            store=Store(root/'test.db')
            docs,_=prepare([row]);doc=next(iter(docs.values()))
            with store.connect() as db:
                db.execute('INSERT INTO documents VALUES(:id,:title,:source,:text)',doc)
            result={'question':'Who?','results':[{'index_id':'i','name':'test','hits':[{'doc_id':doc['id'],'start':0,'end':6}]}]}
            evidence=view.annotate(result,store)
            self.assertEqual(evidence['groups'][0]['paragraph_recall'],1)
            self.assertEqual(evidence['groups'][0]['sentence_coverage'],0)
            self.assertNotIn('SECRET GOLD',json.dumps(result))
            result['results'][0]['hits'].append({'doc_id':doc['id'],'start':6,'end':len(doc['text'])})
            self.assertEqual(view.annotate(result,store)['groups'][0]['sentence_coverage'],1)
            store.document({'title':'changed','text':'new'},doc['id'])
            self.assertFalse(view.annotate(result,store)['groups'][0]['corpus_matches'])

    def test_unknown_question_does_not_invent_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            view=EvidenceView(Path(tmp)/'missing',Path(tmp)/'missing')
            self.assertFalse(view.annotate({'question':'unknown','results':[]},None)['matched'])
