"""Local document catalogue and saved work, isolated by signed browser session."""

from contextlib import contextmanager, closing
import hashlib
import json
import sqlite3


@contextmanager
def database(root):
    with closing(sqlite3.connect(root / "library.sqlite3", timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
          id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL,
          digest TEXT NOT NULL, pages INTEGER NOT NULL, size INTEGER NOT NULL,
          UNIQUE(owner,digest));
        CREATE TABLE IF NOT EXISTS activity (
          id INTEGER PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL,
          kind TEXT NOT NULL, documents TEXT NOT NULL, payload TEXT NOT NULL);
        """)
        with db:
            yield db


def register(root, owner, path, name, pages):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT * FROM documents WHERE owner=? AND digest=?", (owner, digest)
        ).fetchone()
        if row and (root / row["id"]).is_file():
            path.unlink()
            return row, True
        if row:
            db.execute("DELETE FROM documents WHERE id=?", (row["id"],))
        names = {r[0] for r in db.execute("SELECT name FROM documents WHERE owner=?", (owner,))}
        if name in names:
            name = f"{name[:-4]} · {digest[:8]}.pdf"
        db.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?)",
            (path.name, owner, name, digest, pages, path.stat().st_size),
        )
        return db.execute("SELECT * FROM documents WHERE id=?", (path.name,)).fetchone(), False


def documents(root, owner):
    if not owner:
        return []
    with database(root) as db:
        return [
            r
            for r in db.execute(
                "SELECT * FROM documents WHERE owner=? ORDER BY rowid DESC", (owner,)
            )
            if (root / r["id"]).is_file()
        ]


def save(root, owner, ids, kind, title, payload):
    if not owner:
        return
    with database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        owned = {r[0] for r in db.execute("SELECT id FROM documents WHERE owner=?", (owner,))}
        if not set(ids) <= owned:
            return
        db.execute(
            "INSERT INTO activity(owner,title,kind,documents,payload) VALUES(?,?,?,?,?)",
            (owner, title, kind, json.dumps(ids), json.dumps(payload)),
        )
        db.execute(
            "DELETE FROM activity WHERE owner=? AND id NOT IN (SELECT id FROM activity WHERE owner=? ORDER BY id DESC LIMIT 50)",
            (owner, owner),
        )


def recent(root, owner, doc):
    if not owner:
        return []
    with database(root) as db:
        return [
            r
            for r in db.execute(
                "SELECT id,title,kind,documents FROM activity WHERE owner=? ORDER BY id DESC",
                (owner,),
            )
            if doc in json.loads(r["documents"])
        ]


def recall(root, owner, item):
    with database(root) as db:
        return db.execute("SELECT * FROM activity WHERE owner=? AND id=?", (owner, item)).fetchone()


def remove(root, owner, doc):
    from rag.service import discard

    with database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("DELETE FROM documents WHERE owner=? AND id=?", (owner, doc)).rowcount:
            return False
        db.execute(
            "DELETE FROM activity WHERE owner=? AND EXISTS (SELECT 1 FROM json_each(activity.documents) WHERE value=?)",
            (owner, doc),
        )
        discard(root / doc)
        return True
