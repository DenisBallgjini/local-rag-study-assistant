"""Serialized index access with a bounded hot cache and document-local vectors."""

from collections import OrderedDict
from threading import RLock

from .chunking import make_chunks
from .vector_store import DocumentIndex
from .generator import generate_answer
from .reranker import rerank

_MAX_INDEXES = 2
_indexes = OrderedDict()
_lock = RLock()


def clear_cache():
    with _lock:
        while _indexes:
            _, index = _indexes.popitem()
            index.close()


def discard(path):
    with _lock:
        for key in list(_indexes):
            if key[0] == str(path.resolve()):
                _indexes.pop(key).close()
        path.with_suffix(".npz").unlink(missing_ok=True)
        path.unlink(missing_ok=True)


def _search(path, question, mode, extract_pages):
    path = path.resolve()
    with _lock:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        index = _indexes.get(key)
        if index is None:
            chunks = make_chunks(extract_pages(path))
            options = {"cache": path.with_suffix(".npz")} if path.suffix == ".pdf" else {}
            index = DocumentIndex(chunks, **options)
            _indexes[key] = index
        _indexes.move_to_end(key)
        while len(_indexes) > _MAX_INDEXES:
            _, evicted = _indexes.popitem(last=False)
            evicted.close()
        return index.search(question, limit=12 if mode == "reranked" else 5)


def answer_many(documents, question, mode, extract_pages):
    if mode not in {"dense", "reranked"} or not 1 <= len(documents) <= 4:
        raise ValueError("Invalid retrieval mode or scope")
    # Keep one candidate per selected PDF before filling by global relevance.
    groups = []
    for path, name in documents:
        hits = _search(path, question, mode, extract_pages)
        if name:
            hits = [dict(h, document=name, document_id=path.name) for h in hits]
        if mode == "reranked":
            hits = rerank(question, hits, limit=5)
        if hits:
            groups.append(hits)
    key = "rerank_score" if mode == "reranked" else "score"
    rest = sorted((h for g in groups for h in g[1:]), key=lambda h: h.get(key, 0), reverse=True)
    selected = [g[0] for g in groups] + rest
    return generate_answer(question, selected[:5])


def answer_document(path, question, mode, extract_pages):
    return answer_many([(path, None)], question, mode, extract_pages)
