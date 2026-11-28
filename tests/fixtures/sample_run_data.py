"""Test fixtures moved out of production path."""

SAMPLE_FAILURES = [
    {
        "id": "case-012",
        "question": "What is the per diem meal allowance cap in Tokyo?",
        "category": "retrieval_miss",
        "likelyCause": "Document chunk did not rank in top 5 retrieval candidates.",
        "expectedFacts": ["Tokyo allowance is $110 USD."],
        "sourceDoc": "expense_policy.pdf",
        "sourceQuote": (
            "The daily meal allowance for international tier-1 cities "
            "(Tokyo, London, Zurich) is $110 USD."
        ),
        "actualAnswer": "The daily meal allowance cap for domestic travel is $75 USD.",
        "retrievedChunks": [
            {
                "file": "expense_policy.pdf",
                "text": "Domestic meal cap is $75 USD per day.",
                "isGold": False,
            },
        ],
        "judgeVerdict": "Incorrect — quoted domestic allowance instead of Tokyo tier-1 rate.",
        "judgeConfidence": 0.94,
        "needsReview": False,
    },
    {
        "id": "case-027",
        "question": (
            "Calculate the total cost of 150 flange gaskets at $14.50 with a 10% volume discount."
        ),
        "category": "tool_error",
        "likelyCause": "Failed to invoke calculator tool for quantitative expression.",
        "expectedFacts": ["$1,957.50 total cost"],
        "sourceDoc": "catalog_spares.csv",
        "sourceQuote": "SKU-9901, Flange gasket, $14.50, 10% off for orders > 100",
        "actualAnswer": (
            "150 gaskets cost $2,175.00 before discount. The net price is approximately $1,957.50."
        ),
        "retrievedChunks": [
            {
                "file": "catalog_spares.csv",
                "text": "SKU-9901 | Flange gasket | $14.50 | 10% off >100",
                "isGold": True,
            },
        ],
        "judgeVerdict": (
            "Partially correct — final amount correct but tool was not formally dispatched."
        ),
        "judgeConfidence": 0.81,
        "needsReview": True,
    },
]

SAMPLE_DIFFS = [
    {
        "id": "diff-001",
        "iteration": 1,
        "operation": "set_top_k",
        "path": "retrieval.top_k",
        "reason": "Address retrieval miss on fine-grained travel breakfast cap.",
        "failuresTargeted": ["case-012", "case-018"],
        "scoreBefore": 0.72,
        "scoreAfter": 0.81,
        "kept": True,
        "diffLines": [
            {"type": "unchanged", "content": '  "retrieval": {'},
            {"type": "removed", "content": '    "top_k": 3,'},
            {"type": "added", "content": '    "top_k": 5,'},
            {"type": "unchanged", "content": '    "hybrid_alpha": 0.5'},
            {"type": "unchanged", "content": "  }"},
        ],
    }
]
