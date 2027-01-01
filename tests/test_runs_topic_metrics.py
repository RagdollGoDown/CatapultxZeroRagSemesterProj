import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import runs


class TopicMetricsTests(unittest.TestCase):
    def test_non_focus_windows_filter_queries_and_compute_plotted_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            run_dir = root / "example" / "seed42"
            run_dir.mkdir(parents=True)
            topic_metadata = root / "query_topics.csv.gz"
            with gzip.open(topic_metadata, "wt", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["qid", "is_drift_topic"])
                writer.writeheader()
                writer.writerows([
                    {"qid": 10, "is_drift_topic": "true"},
                    {"qid": 11, "is_drift_topic": "false"},
                    {"qid": 12, "is_drift_topic": "false"},
                ])
            query_log = run_dir / "query_log.jsonl"
            records = [
                {"event_index": 0, "query_id": 10, "result": "-", "termination_reason": "cap"},
                {
                    "event_index": 1, "query_id": 11, "result": "+", "cycles_used": 2,
                    "available_relevant_doc_count": 4, "retrieved_relevant_doc_count": 3,
                    "routed_query_memory_comparisons": 12,
                    "routed_query_memory_hash_dot_products": 5,
                    "total_vector_comparisons": 20,
                },
                {
                    "event_index": 2, "query_id": 12, "result": "-", "cycles_used": 4,
                    "available_relevant_doc_count": 2, "retrieved_relevant_doc_count": 0,
                    "routed_query_memory_comparisons": 8,
                    "routed_query_memory_hash_dot_products": 7,
                    "total_vector_comparisons": 30,
                },
            ]
            query_log.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            (run_dir / "metrics.json").write_text(json.dumps({
                "query_log_mode": "full",
                "query_log_path": str(query_log),
            }), encoding="utf-8")
            (run_dir / "run_manifest.json").write_text(json.dumps({
                "topic_metadata": str(topic_metadata),
                "topic_metrics_topic_id": None,
            }), encoding="utf-8")
            (run_dir / "run.json").write_text(json.dumps({"metrics_window": 2}), encoding="utf-8")
            (run_dir / "topic_metrics.json").write_text(json.dumps({
                "non_focus_topic": {"executed_queries": 2, "recall": 0.5},
            }), encoding="utf-8")

            selected = [runs.Run("example", 42, run_dir)]
            windows = runs.topic_window_metrics(selected)
            summary = runs.topic_summary(selected)

            self.assertEqual(windows["window_index"].tolist(), [0, 1])
            self.assertEqual(windows["executed_queries"].tolist(), [1, 1])
            self.assertEqual(windows["recall"].tolist(), [1.0, 0.0])
            self.assertEqual(windows["retrieval_recall"].tolist(), [0.75, 0.0])
            self.assertEqual(windows["avg_cycles"].tolist(), [2.0, 4.0])
            self.assertEqual(
                windows["avg_routed_query_memory_comparisons"].tolist(), [12.0, 8.0]
            )
            self.assertEqual(
                windows["avg_routed_query_memory_hash_dot_products"].tolist(), [5.0, 7.0]
            )
            self.assertEqual(windows["avg_total_vector_comparisons"].tolist(), [20.0, 30.0])
            self.assertEqual(summary.iloc[0]["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
