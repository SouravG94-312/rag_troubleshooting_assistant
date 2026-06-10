"""Print rule-based query signals and Chroma metadata filters."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval import UserContext, analyze_query, build_access_filter  # noqa: E402

SAMPLE_QUERIES = [
    "My Actros 2023 is showing FC-1024. What should I check?",
    "Is fuel injector covered under warranty in EU?",
    "Which part is compatible with Actros 2022 fuel system?",
]


def main() -> None:
    user = UserContext(
        user_id="demo-user",
        role="technician",
        region="EU",
        dealer_id="dealer-001",
    )

    for query in SAMPLE_QUERIES:
        signals = analyze_query(query)
        access_filter = build_access_filter(user, signals)
        print(f"Query: {query}")
        print(f"Extracted metadata: {json.dumps(asdict(signals), indent=2)}")
        print(f"Access filter: {json.dumps(access_filter, indent=2)}")
        print("-" * 72)


if __name__ == "__main__":
    main()
