"""Offline regression tests for the two passage-selection entry points."""

import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch


def load_dataset_generation():
    # The production script initializes an embedding model on import.
    # Replace that unrelated startup work; run the actual selection functions.
    torch = Mock()
    torch.device.return_value.type = "cpu"
    torch.cuda.is_available.return_value = False
    torch.no_grad.return_value = lambda f: f
    sentence_transformers = Mock()
    modules = {
        "torch": torch,
        "sentence_transformers": sentence_transformers,
        "requests": Mock(),
        "tqdm": Mock(),
        "tqdm.auto": Mock(),
    }
    path = Path(__file__).resolve().parents[1] / "dataset_generation.py"
    spec = importlib.util.spec_from_file_location("march_dataset_generation", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class PassageSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generation = load_dataset_generation()

    def setUp(self):
        self.docs = [{"passage": f"Evidence {i}"} for i in range(3)]
        self.record = {
            "clarified_queries": ["Question 1", "Question 2"],
            "supporting_docs": {
                f"clarified_query_{i}": {
                    "documents": {"101": "Evidence 0", "102": "Evidence 1", "103": "Evidence 2"}
                }
                for i in (1, 2)
            },
        }

    def choose_passage(self, index, answer="Known", docs=None):
        response = json.dumps({"selected_index": index, "short_answer": answer})
        with patch.object(self.generation, "openrouter", return_value=response), patch.object(
            self.generation.time, "sleep"
        ):
            return self.generation.choose_passage(
                "Question", "Article", self.docs if docs is None else docs
            )

    def short_answers(self, index, answer="Known"):
        response = json.dumps({"selected_index": index, "short_answer": answer})
        with patch.object(self.generation, "openrouter", return_value=response), patch.object(
            self.generation.time, "sleep"
        ):
            return self.generation.short_answers(self.record)

    def test_choose_passage_rejects_invalid_indices(self):
        for index in (-4, -3, -2, -1, 3, 999, True, False, 1.0, "1"):
            with self.subTest(index=index):
                self.assertIsNone(self.choose_passage(index))

    def test_short_answers_rejects_invalid_indices(self):
        for index in (-4, -3, -2, -1, 3, 999, True, False, 1.0, "1"):
            with self.subTest(index=index):
                ok, selected = self.short_answers(index)
                self.assertFalse(ok)
                for support in selected.values():
                    self.assertIsNone(support["page_id"])
                    self.assertEqual(support["short_answer"], "UNKNOWN")

    def test_valid_indices_preserve_evidence(self):
        for index in range(3):
            with self.subTest(index=index):
                self.assertEqual(self.choose_passage(index), (index, "Known"))
                ok, selected = self.short_answers(index)
                self.assertTrue(ok)
                for support in selected.values():
                    self.assertEqual(support["page_id"], 101 + index)
                    self.assertEqual(support["passage"], f"Evidence {index}")

    def test_unknown_answer_is_not_selected(self):
        self.assertIsNone(self.choose_passage(1, "UNKNOWN"))
        ok, selected = self.short_answers(1, "UNKNOWN")
        self.assertFalse(ok)
        self.assertTrue(all(s["page_id"] is None for s in selected.values()))

    def test_choose_passage_only_accepts_displayed_indices(self):
        limit = self.generation.SHORT_MAX_PASSAGES
        docs = [{"passage": f"Evidence {i}"} for i in range(limit + 1)]
        self.assertEqual(self.choose_passage(limit - 1, docs=docs), (limit - 1, "Known"))
        self.assertIsNone(self.choose_passage(limit, docs=docs))

    def test_empty_passages_do_not_call_judge(self):
        self.record["supporting_docs"]["clarified_query_1"]["documents"] = {}
        self.record["supporting_docs"]["clarified_query_2"]["documents"] = {}
        with patch.object(self.generation, "openrouter") as judge:
            self.assertIsNone(self.generation.choose_passage("Question", "Article", []))
            ok, selected = self.generation.short_answers(self.record)
            self.assertFalse(ok)
            self.assertTrue(all(s["page_id"] is None for s in selected.values()))
            judge.assert_not_called()

    def test_short_answers_can_retry_invalid_selection(self):
        responses = [
            json.dumps({"selected_index": -2, "short_answer": "Wrong"}),
            json.dumps({"selected_index": 1, "short_answer": "Known"}),
        ] * 2
        with patch.object(self.generation, "openrouter", side_effect=responses) as judge, patch.object(
            self.generation.time, "sleep"
        ):
            ok, selected = self.generation.short_answers(self.record)
        self.assertTrue(ok)
        self.assertTrue(all(s["page_id"] == 102 and s["short_answer"] == "Known" for s in selected.values()))
        self.assertEqual(judge.call_count, 4)


if __name__ == "__main__":
    unittest.main()
