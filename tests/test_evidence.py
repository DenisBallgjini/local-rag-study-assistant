from rag.generator import generate_answer, NO_ANSWER
from types import SimpleNamespace
import json
import pytest

hits = [
    dict(text="The archive contains 36 blocks.", document="Doc A", document_id="a", page=4),
    dict(text="The sender retries after a timeout.", document="Doc B", document_id="b", page=1),
]


def ask(quotes, answer="36 blocks", passages=hits):
    def chat(**kwargs):
        assert kwargs["format"]["required"] == ["quotes", "answer"]
        return SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({"quotes": quotes, "answer": answer}))
        )

    return generate_answer("How many blocks?", passages, chat)


def test_resolve_page_by_text():
    assert ask(["archive contains   36 blocks"])["sources"] == [hits[0]]


@pytest.mark.parametrize(
    "quotes",
    [None, [], ["36"], ["The archive contains 12 blocks."], [hits[0]["text"], "not in notes"]],
)
def test_bad_quotes(quotes):
    assert ask(quotes)["answer"] == NO_ANSWER


def test_missing_number():
    assert ask([hits[0]["text"]], "12 blocks")["answer"] == NO_ANSWER


def test_ambiguous():
    assert ask([hits[0]["text"]], passages=[hits[0], dict(hits[0], page=2)])["answer"] == NO_ANSWER


def test_unsupported_acronym():
    assert ask([hits[0]["text"]], "TCP")["answer"] == NO_ANSWER


@pytest.mark.parametrize("kind", ["summary", "quiz", "flashcards"])
def test_material_schema_and_local_model(kind):
    from study_material import generate_material

    def chat(**kwargs):
        assert kwargs["think"] is False
        key = "summary" if kind == "summary" else "items"
        assert kwargs["format"]["required"] == [key]
        content = {key: "Some notes" if key == "summary" else [{"question": "Q", "answer": "A"}]}
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps(content)))

    assert generate_material([], kind, lambda p: ["notes"], list, "qwen3:4b", chat=chat)
