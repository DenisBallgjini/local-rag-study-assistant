"""An isolated in-memory Qdrant index for one document."""

import hashlib
import json
import os
import tempfile
from zipfile import BadZipFile
import numpy as np
from .embeddings import MODEL
from qdrant_client import QdrantClient, models

from .embeddings import embed_passages, embed_query


def passage_vectors(chunks, cache):
    texts = [chunk.text for chunk in chunks]
    if cache is None:
        return embed_passages(texts)
    signature = hashlib.sha256(json.dumps([MODEL, "passage-v1", texts]).encode()).hexdigest()
    try:
        with np.load(cache, allow_pickle=False) as data:
            if str(data["signature"]) == signature:
                vectors = data["vectors"]
                if (
                    vectors.ndim == 2
                    and len(vectors) == len(texts)
                    and vectors.shape[1]
                    and np.isfinite(vectors).all()
                ):
                    return vectors.tolist()
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        pass
    vectors = embed_passages(texts)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as handle:
        temp = type(cache)(handle.name)
        try:
            np.savez(handle, signature=signature, vectors=np.asarray(vectors, dtype=np.float32))
            handle.close()
            os.replace(temp, cache)
        finally:
            temp.unlink(missing_ok=True)
    return vectors


class DocumentIndex:
    def __init__(self, chunks, cache=None):
        self.client = QdrantClient(":memory:")
        self.collection = "document"
        try:
            if not chunks:
                raise ValueError("Document contains no searchable chunks")
            vectors = passage_vectors(chunks, cache)
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=len(vectors[0]), distance=models.Distance.COSINE
                ),
            )
            self.client.upsert(
                collection_name=self.collection,
                points=[
                    models.PointStruct(
                        id=chunk.id, vector=vector, payload={"page": chunk.page, "text": chunk.text}
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )
        except Exception:
            self.client.close()
            raise

    def search(self, question, limit=5):
        if not question.strip() or limit < 1:
            raise ValueError("Require a question and positive limit")
        hits = self.client.query_points(
            collection_name=self.collection,
            query=embed_query(question),
            limit=limit,
            with_payload=True,
        ).points
        return [{"id": hit.id, "score": hit.score, **hit.payload} for hit in hits]

    def close(self):
        self.client.close()
