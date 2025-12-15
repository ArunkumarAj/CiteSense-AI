import os
import csv
from datetime import datetime

class MetricsCSVLogger:
    def __init__(self, path: str = "rag-assistant/evaluation/rag_metrics.csv"):
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path):
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "timestamp",
                    "query",
                    "latency_ms",
                    "tokens_prompt",
                    "tokens_completion",
                    "recall_at_k",
                    "hit_rate",
                    "mrr",
                    "context_relevance",
                    "context_completeness",
                    "context_redundancy",
                    "answer_relevance",
                    "answer_correctness",
                    "answer_completeness",
                    "faithfulness",
                    "hallucination_score",
                    "overall_usefulness"
                ])

    def log(self, metrics: dict):
        row = [
            datetime.utcnow().isoformat(),
            metrics.get("query", ""),
            metrics.get("latency_ms", 0),
            metrics.get("tokens", {}).get("prompt", 0),
            metrics.get("tokens", {}).get("completion", 0),
            metrics.get("retrieval", {}).get("recall@k", 0.0),
            metrics.get("retrieval", {}).get("hit_rate", 0.0),
            metrics.get("retrieval", {}).get("mrr", 0.0),
            metrics.get("context", {}).get("context_relevance", 0.0),
            metrics.get("context", {}).get("context_completeness", 0.0),
            metrics.get("context", {}).get("context_redundancy", 0.0),
            metrics.get("generation", {}).get("answer_relevance", 0.0),
            metrics.get("generation", {}).get("answer_correctness", 0.0),
            metrics.get("generation", {}).get("answer_completeness", 0.0),
            metrics.get("faithfulness", {}).get("faithfulness", 0.0),
            metrics.get("faithfulness", {}).get("hallucination_score", 0.0),
            metrics.get("e2e", {}).get("overall_usefulness", 0.0),
        ]
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(row)

