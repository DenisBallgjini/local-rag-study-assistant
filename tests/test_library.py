from pathlib import Path
import io
import pytest
import app
from rag import service, vector_store
from rag.chunking import make_chunks


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "UPLOADS", tmp_path)
    monkeypatch.setitem(app.app.config, "TESTING", True)
    with app.app.test_client() as c:
        yield c
    service.clear_cache()


def upload(c, name="Transport.pdf", label=None):
    raw = (Path("examples") / name).read_bytes()
    response = c.post("/upload", data={"pdf": (io.BytesIO(raw), label or name)})
    assert response.status_code == 303
    with c.session_transaction() as state:
        return state["document_id"]


def test_duplicate_and_reopen(client, tmp_path):
    a = upload(client)
    assert upload(client, label="renamed.pdf") == a
    b = upload(client, "Lab handbook.pdf", label="Transport.pdf")
    assert a != b and len(list(tmp_path.glob("*.pdf"))) == 2
    assert b"Already in your library" in client.get("/").data
    assert client.post("/open/" + a).status_code == 303
    assert b"Transport.pdf" in client.get("/study").data
    assert client.get("/pdf/" + b).mimetype == "application/pdf"


def test_browser_isolation(client):
    a = upload(client)
    other = app.app.test_client()
    assert b"Transport.pdf" not in other.get("/").data
    for route in ["open", "delete"]:
        assert other.post("/" + route + "/" + a).status_code == 404
    assert other.get("/pdf/" + a).status_code == 404
    upload(other, "Lab handbook.pdf")
    assert other.post("/ask", data={"question": "q", "include": a}).status_code == 400
    assert client.get("/pdf/" + a).status_code == 200


def test_cross_document_history_and_delete(client, tmp_path, monkeypatch):
    a = upload(client)
    b = upload(client, "Lab handbook.pdf")

    def answer(docs, *args):
        assert [p.name for p, _ in docs] == [b, a]
        return dict(
            answer="Two lectures",
            sources=[dict(document_id=a, document="Transport.pdf", page=2, text="example")],
        )

    monkeypatch.setattr(service, "answer_many", answer)
    r = client.post("/ask", data={"question": "compare", "include": a})
    assert r.status_code == 200 and (a + "#page=2").encode() in r.data
    assert b"Two lectures" in client.get("/saved/1").data
    assert app.app.test_client().get("/saved/1").status_code == 404
    (tmp_path / a).with_suffix(".npz").write_bytes(b"cache")
    assert client.post("/delete/" + a).status_code == 303
    assert not (tmp_path / a).exists() and not (tmp_path / a).with_suffix(".npz").exists()
    assert client.get("/saved/1").status_code == 404
    assert client.get("/study").status_code == 200
    assert client.post("/delete/" + b).status_code == 303
    assert client.get("/study").status_code == 302


def test_stale_tab_and_origin(client):
    a = upload(client)
    upload(client, "Lab handbook.pdf")
    assert client.post("/generate", data={"kind": "quiz", "active": a}).status_code == 409
    assert client.post("/delete/" + a, headers={"Origin": "https://example.org"}).status_code == 403
    assert client.get("/delete/" + a).status_code == 405


def test_summary_history(client, monkeypatch):
    import study_material

    upload(client)
    monkeypatch.setattr(
        study_material, "generate_material", lambda *a, **kw: "Saved example summary"
    )
    client.post("/generate", data={"kind": "summary"})
    assert b"Saved example summary" in client.get("/saved/1").data


def test_vectors_survive_reopen_and_rebuild(tmp_path, monkeypatch):
    cache = tmp_path / "vectors.npz"
    calls = []

    def embed(texts):
        calls.append(texts)
        return [[1.0, 0.0]]

    monkeypatch.setattr(vector_store, "embed_passages", embed)
    for word in ["x", "x", "y"]:
        vector_store.DocumentIndex(make_chunks([(1, word)]), cache).close()
    assert len(calls) == 2
    cache.write_bytes(b"truncated")
    vector_store.DocumentIndex(make_chunks([(1, "y")]), cache).close()
    assert len(calls) == 3


def test_balanced_retrieval(monkeypatch, tmp_path):
    docs = [(tmp_path / f"{i}.pdf", str(i)) for i in range(4)]
    monkeypatch.setattr(
        service, "_search", lambda *args: [dict(score=i, text="a", page=1) for i in range(5, 0, -1)]
    )
    monkeypatch.setattr(service, "generate_answer", lambda q, h: h)
    hits = service.answer_many(docs, "q", "dense", None)
    assert len(hits) == 5 and len({h["document"] for h in hits}) == 4
    with pytest.raises(ValueError):
        service.answer_many(docs * 2, "q", "dense", None)


@pytest.mark.parametrize(
    "data,name", [(b"bad", "file.pdf"), (b"%PDF-invalid", "file.pdf"), (b"abc", "no.txt")]
)
def test_bad_files(client, tmp_path, data, name):
    assert client.post("/upload", data={"pdf": (io.BytesIO(data), name)}).status_code == 400
    assert not list(tmp_path.glob("*.pdf"))


def test_four_document_limit(client, tmp_path):
    ids = []
    for i in range(5):
        body = Path("examples/Transport.pdf").read_bytes() + f"\n% {i}".encode()
        assert (
            client.post("/upload", data={"pdf": (io.BytesIO(body), f"lecture{i}.pdf")}).status_code
            == 303
        )
        with client.session_transaction() as state:
            ids.append(state["document_id"])
    assert client.post("/ask", data={"question": "q", "include": ids[:-1]}).status_code == 400


def test_private_cache_and_persistent_session(client):
    doc = upload(client)
    with client.session_transaction() as state:
        assert state.permanent
    assert "no-store" in client.get("/pdf/" + doc).headers["Cache-Control"]
    assert client.get("/study", headers={"Host": "example.org"}).status_code == 400
