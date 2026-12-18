"""Small end-to-end checks for the two bundled lecture PDFs."""

import json
import os
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

from app import extract_pages, MODEL
from rag.service import answer_many

# Question, acceptable answer fragments, required (document, page) references.
CASES = [
    ("How long is one audio packet in the lab?", ["24"], [(0, 2)]),
    ("What does TCP do when a segment is lost?", ["retransmit|resend|sent again"], [(0, 1)]),
    ("Which hash does the archive receiver use?", ["sha-256|sha256"], [(1, 1)]),
    ("How many blocks does each archive contain?", ["36"], [(1, 1)]),
    ("What is the name of the playback configuration?", ["indigo"], [(1, 2)]),
    ("What happens to packets that miss the playback deadline?", ["discard|drop"], [(1, 2)]),
    (
        "Which protocols do the audio app and archive client use respectively?",
        ["udp", "tcp"],
        [(0, 2), (1, 1)],
    ),
    (
        "Give both the audio packet duration and the playback buffer duration.",
        ["24", "72"],
        [(0, 2), (1, 2)],
    ),
    ("What is the lab instructor's email address?", [], []),
    ("What is the price of the audio receiver?", [], []),
]


def score(result, fragments, required, names):
    from rag.generator import NO_ANSWER

    cited = {(s["document"], s["page"]) for s in result["sources"]}
    if not required:
        return result["answer"] == NO_ANSWER and not cited
    import re

    return all(
        re.search(r"\b(?:" + f + r")\w*", result["answer"].lower()) for f in fragments
    ) and all((names[i], page) in cited for i, page in required)


def run():
    names = ["Transport.pdf", "Lab handbook.pdf"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        docs = [(Path(shutil.copy(Path("examples") / n, tmp)), n) for n in names]
        for q, frags, refs in CASES:
            start = perf_counter()
            result = answer_many(docs, q, "dense", extract_pages)
            row = dict(
                question=q,
                answer=result["answer"],
                citations=[(s["document"], s["page"]) for s in result["sources"]],
                seconds=round(perf_counter() - start, 2),
                passed=score(result, frags, refs, names),
            )
            print(row, flush=True)
            rows.append(row)
    dest = Path(os.getenv("STUDY_RESULTS", "answer-run.json"))
    with dest.open("x") as f:
        json.dump(dict(model=MODEL, cases=rows), f, indent=2)


if __name__ == "__main__":
    run()
