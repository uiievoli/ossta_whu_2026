import unittest
from evaluate_rag import answer_scores


class AnswerMetricTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(answer_scores('The Paris!','paris'),{'em':1,'f1':1.0})

    def test_partial_match(self):
        self.assertAlmostEqual(answer_scores('John Smith','John')['f1'],2/3)

    def test_wrong_yes_no_is_zero(self):
        self.assertEqual(answer_scores('yes no','yes')['f1'],0)
