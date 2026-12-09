import unittest
from evaluator import evaluate_answer

class EvaluatorTests(unittest.TestCase):
    def test_returns_scores(self):
        result = evaluate_answer(
            "What is photosynthesis?",
            "Plants use sunlight to make food from water and carbon dioxide.",
            "Photosynthesis lets plants use sunlight to make food."
        )
        self.assertGreaterEqual(result["relevance"], 0)
        self.assertLessEqual(result["relevance"], 100)
        self.assertIsNotNone(result["faithfulness"])

    def test_no_context(self):
        result = evaluate_answer("What is AI?", "", "AI is artificial intelligence.")
        self.assertIsNone(result["faithfulness"])
        self.assertEqual(result["risk"], "Unknown")

if __name__ == "__main__":
    unittest.main()
