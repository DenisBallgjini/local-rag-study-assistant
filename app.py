"""AI Study Assistant: PDF summaries, flashcards and quizzes with local Ollama."""

import json
import logging
import os
import re
import secrets
import uuid
from pathlib import Path

import library
from rag.generator import DEFAULT_MODEL
from flask import abort, flash, send_file
import bleach
import markdown
import ollama as ollama
from flask import Flask, render_template, request, session, redirect, url_for
from markupsafe import Markup
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from werkzeug.exceptions import RequestEntityTooLarge

ROOT = Path(__file__).resolve().parent
UPLOADS = Path(os.environ.get("STUDY_UPLOADS", ROOT / "uploads"))
UPLOADS.mkdir(exist_ok=True)
KEY_FILE = ROOT / ".flask_secret_key"
if not KEY_FILE.exists():
    try:
        with KEY_FILE.open("x", encoding="utf-8") as handle:
            handle.write(secrets.token_hex(32))
        KEY_FILE.chmod(0o600)
    except FileExistsError:
        pass

app = Flask(__name__)
app.secret_key = KEY_FILE.read_text(encoding="utf-8").strip()
app.config.update(
    MAX_CONTENT_LENGTH=20 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Strict",
    SESSION_COOKIE_NAME="studyai",
    TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"],
)
MODEL = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
CHUNK_CHARS = 3400
MAX_CARDS = 15
log = logging.getLogger(__name__)


@app.template_filter("markdown")
def markdown_filter(value):
    html = markdown.markdown(value or "", extensions=["extra", "sane_lists"])
    return Markup(
        bleach.clean(
            html,
            tags=[
                "p",
                "br",
                "h1",
                "h2",
                "h3",
                "h4",
                "strong",
                "em",
                "ul",
                "ol",
                "li",
                "blockquote",
                "code",
                "pre",
                "hr",
            ],
            attributes={},
            strip=True,
        )
    )


def extract_pages(path):
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError("Password-protected PDF")
    pages = []
    for number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((number, text))
    return pages


def lecture_chunks(pages, max_chars=CHUNK_CHARS):
    chunks, current = [], ""
    for number, text in pages:
        label = f"[PDF page {number}]\n"
        available = max_chars - len(label) - 2
        while text:
            if len(text) <= available:
                piece, text = text, ""
            else:
                cut = text.rfind(" ", available // 2, available)
                if cut < 1:
                    cut = available
                piece, text = text[:cut], text[cut:].lstrip()
            part = label + piece.strip() + "\n\n"
            if current and len(current) + len(part) > max_chars:
                chunks.append(current.strip())
                current = ""
            current += part
    if current:
        chunks.append(current.strip())
    return chunks


def evenly_select(items, limit=MAX_CARDS):
    if len(items) <= limit:
        return items
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return "PDF exceeds the 20 MB upload limit.", 413


def catalogue():
    return library.documents(UPLOADS, session.get("owner"))


def activate(row):
    session["document_id"] = row["id"]
    session["document_name"] = row["name"]


@app.context_processor
def workspace():
    return dict(
        documents=catalogue(),
        recent=library.recent(UPLOADS, session.get("owner"), session.get("document_id")),
    )


@app.before_request
def check_context():
    if request.method == "POST":
        if request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
            abort(403)
        if request.endpoint in {"ask", "generate"} and request.form.get(
            "active", session.get("document_id")
        ) != session.get("document_id"):
            abort(409, "The active document changed. Reopen this lecture before continuing.")


@app.after_request
def private(response):
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.post("/open/<doc>")
def open_doc(doc):
    row = next((r for r in catalogue() if r["id"] == doc), None)
    if row is None:
        abort(404)
    activate(row)
    return redirect(url_for("study"), 303)


@app.get("/pdf/<doc>")
def pdf(doc):
    row = next((r for r in catalogue() if r["id"] == doc), None)
    if row is None:
        abort(404)
    return send_file(UPLOADS / doc, mimetype="application/pdf", download_name=row["name"])


@app.post("/delete/<doc>")
def delete_doc(doc):
    if not library.remove(UPLOADS, session.get("owner"), doc):
        abort(404)
    if session.get("document_id") == doc:
        session.pop("document_id", None)
        session.pop("document_name", None)
    flash("Removed the PDF, cached vectors and related study history.")
    return redirect(url_for("home"), 303)


@app.get("/saved/<int:item>")
def saved(item):
    entry = library.recall(UPLOADS, session.get("owner"), item)
    if not entry or session.get("document_id") not in json.loads(entry["documents"]):
        abort(404)
    data = json.loads(entry["payload"])
    if entry["kind"] == "answer":
        return render_template(
            "answer.html", question=entry["title"], selected=json.loads(entry["documents"]), **data
        )
    return render_template(
        "summary.html", document_name=session["document_name"], kind=entry["kind"], **data
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    uploaded = request.files.get("pdf")
    if not uploaded or not uploaded.filename:
        return "Please select a PDF file.", 400
    if not uploaded.filename.lower().endswith(".pdf"):
        return "Only PDF files are allowed.", 400
    if uploaded.mimetype not in ("application/pdf", "application/octet-stream", ""):
        return "Invalid PDF upload.", 400
    path = UPLOADS / f"{uuid.uuid4().hex}.pdf"
    uploaded.save(path)
    try:
        with path.open("rb") as handle:
            if handle.read(5) != b"%PDF-":
                raise ValueError("Not a PDF")
        pages = extract_pages(path)
    except (PdfReadError, ValueError, OSError, KeyError):
        path.unlink(missing_ok=True)
        return "Unable to read this PDF. Upload a valid, unencrypted PDF.", 400
    if not pages:
        path.unlink(missing_ok=True)
        return "This PDF has no extractable text. Scanned PDFs require OCR.", 400
    session.permanent = True
    owner = session.setdefault("owner", secrets.token_hex(24))
    name = uploaded.filename.replace(chr(92), "/").split("/")[-1]
    name = "".join(c for c in name if c.isprintable())[:196]
    row, existing = library.register(UPLOADS, owner, path, name, len(pages))
    activate(row)
    if existing:
        flash("Already in your library. Opened the saved copy.")
    return redirect(url_for("study"), code=303)


def current_document():
    document_id = session.get("document_id", "")
    if not re.fullmatch(r"[0-9a-f]{32}\.pdf", document_id):
        return None
    path = UPLOADS / document_id
    if session.get("owner") and not any(r["id"] == document_id for r in catalogue()):
        return None
    return path if path.is_file() else None


@app.route("/study")
def study():
    if current_document() is None:
        return redirect(url_for("home"))
    return render_template(
        "summary.html", document_name=session.get("document_name", "Lecture PDF")
    )


@app.route("/generate", methods=["POST"])
def generate():
    path = current_document()
    if path is None:
        return "Please upload a PDF first.", 400
    kind = request.form.get("kind", "")
    if kind not in {"summary", "flashcards", "quiz"}:
        return "Invalid study material type.", 400
    try:
        from study_material import generate_material, MaterialResult

        pages = extract_pages(path)
        result = generate_material(pages, kind, lecture_chunks, evenly_select, MODEL, report=True)
        material = result.material if isinstance(result, MaterialResult) else result
        failed = result.failed_sections if isinstance(result, MaterialResult) else []
    except Exception:
        log.exception("Study material generation failed")
        return render_template(
            "summary.html",
            document_name=session.get("document_name", "Lecture PDF"),
            error="Generation failed. Check Ollama and try again.",
        ), 503
    error = (
        "Partial results: generation failed for lecture sections "
        + ", ".join(map(str, failed))
        + ". Successful sections are shown below."
        if failed
        else None
    )
    library.save(
        UPLOADS,
        session.get("owner"),
        [path.name],
        kind,
        kind.title(),
        dict(material=material, error=error),
    )
    return render_template(
        "summary.html",
        document_name=session.get("document_name", "Lecture PDF"),
        kind=kind,
        material=material,
        error=error,
    )


@app.route("/ask", methods=["POST"])
def ask():
    document_id = session.get("document_id", "")
    if not re.fullmatch(r"[0-9a-f]{32}\.pdf", document_id):
        return "Please upload a PDF first.", 400
    path = current_document()
    if path is None:
        return "Your uploaded PDF is no longer available. Upload it again.", 400
    question = request.form.get("question", "").strip()[:1000]
    if not question:
        return "Please enter a question.", 400
    mode = request.form.get("mode", "dense")
    if mode not in {"dense", "reranked"}:
        return "Invalid retrieval mode.", 400
    selected = list(dict.fromkeys([document_id] + request.form.getlist("include")))
    owned = {r["id"]: r["name"] for r in catalogue()}
    if len(selected) > 4 or any(doc not in owned for doc in selected[1:]):
        return "Choose at most three additional PDFs from your library.", 400
    try:
        from rag.service import answer_document, answer_many

        if len(selected) > 1:
            result = answer_many(
                [(UPLOADS / doc, owned[doc]) for doc in selected], question, mode, extract_pages
            )
        else:
            result = answer_document(path, question, mode, extract_pages)
            for source in result["sources"]:
                source.update(
                    document_id=document_id, document=session.get("document_name", "Lecture PDF")
                )
    except (PdfReadError, ValueError, OSError, KeyError):
        log.exception("Unable to process document for RAG")
        return render_template(
            "answer.html",
            question=question,
            mode=mode,
            error="Unable to process the document. Please check the PDF and try again.",
        ), 503
    except Exception:
        log.exception("Local RAG failed")
        return render_template(
            "answer.html",
            question=question,
            mode=mode,
            error="Local AI is unavailable. Check Ollama and the terminal, then try again.",
        ), 503
    library.save(
        UPLOADS, session.get("owner"), selected, "answer", question, dict(mode=mode, result=result)
    )
    return render_template(
        "answer.html", question=question, mode=mode, result=result, selected=selected
    )


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("STUDY_PORT", "5000")))
