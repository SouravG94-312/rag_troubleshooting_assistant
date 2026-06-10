"""Export generation evaluation results into a fillable human-review CSV."""

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_PATH = PROJECT_ROOT / "data" / "eval" / "generation_eval_results.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "eval" / "human_review_output.csv"
FIELDNAMES = [
    "query_id",
    "query",
    "generated_answer",
    "sources",
    "relevance_rating_1_to_5",
    "groundedness_rating_1_to_5",
    "completeness_rating_1_to_5",
    "clarity_rating_1_to_5",
    "safety_rating_1_to_5",
    "reviewer_comments",
]


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Generation results not found: {RESULTS_PATH}. "
            "Run python scripts/run_generation_evaluation.py first."
        )
    rows = [
        json.loads(line)
        for line in RESULTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "query_id": row["query_id"],
                    "query": row["query"],
                    "generated_answer": row["generated_answer"],
                    "sources": json.dumps(row.get("sources", []), ensure_ascii=True),
                }
            )
    print(f"Exported {len(rows)} review rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
