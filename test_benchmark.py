import unittest
from benchmark_2wiki import prepare, score


class BenchmarkTests(unittest.TestCase):
    def test_dedup_and_gold_are_separate_from_text(self):
        row={'id':'1','question':'SECRET QUESTION','answer':'SECRET ANSWER','type':'inference',
             'evidences':[['a','r','b']], 'supporting_facts':{'title':['a','a'],'sent_id':[0,1]},
             'context':{'title':['a','b'],'sentences':[['first','second'],['distractor']]}}
        docs,questions=prepare([row,row])
        self.assertEqual(len(docs),2)
        self.assertEqual(len(questions[0]['gold_doc_ids']),1)
        self.assertTrue(all('SECRET' not in d['text'] for d in docs.values()))

    def test_recall_deduplicates_chunks(self):
        hits=[{'doc_id':'a'},{'doc_id':'a'},{'doc_id':'b'}]
        self.assertEqual(score(hits,['a','b'],2),{'recall':0.5,'all_support':0})
        self.assertEqual(score(hits,['a','b'],3),{'recall':1,'all_support':1})


if __name__=='__main__':
    unittest.main()
