import copy
import unittest
from merge_benchmarks import combine


class MergeTests(unittest.TestCase):
    def example(self):
        protocol={k:1 for k in ('dataset','split','pool_examples','paragraphs','eval_questions','seed','chunk_size','overlap','chunks_per_index','source_sha256')}
        protocol.update(model_configs=[{'kind':'local'}],created_utc='example')
        return {'protocol':protocol,'metrics':[{'name':'left'}],'queries':[
            {'id':'q1','question':'one','answer':'a','gold_doc_ids':['a'],'results':[1]},
            {'id':'q2','question':'two','answer':'b','gold_doc_ids':['b'],'results':[2]}]}

    def test_alignment_uses_question_id(self):
        left=self.example()
        right=copy.deepcopy(left)
        right['queries'].reverse()
        right['queries'][0]['results']=[20]
        right['queries'][1]['results']=[10]
        result=combine(left,right)
        self.assertEqual(result['queries'][0]['results'],[1,10])
        self.assertEqual(left['queries'][0]['results'],[1])

    def test_mismatched_corpus_is_rejected(self):
        left=self.example()
        right=self.example()
        right['protocol']['source_sha256']='different'
        with self.assertRaises(ValueError):
            combine(left,right)


if __name__=='__main__':
    unittest.main()
