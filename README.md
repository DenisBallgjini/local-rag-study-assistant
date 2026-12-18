# StudyAI v1.0 · Local RAG Study Assistant

Ask questions across lectures, open the supporting PDF pages and practice with flashcards generated on your computer.

[Watch the 28-second demo](docs/demo.mp4) · [Sample PDFs](examples) · [Release notes](docs/RELEASE.md) · [Test workflow](.github/workflows/test.yml)

StudyAI is a Python/Flask application that combines multilingual retrieval-augmented generation (RAG) with a locally hosted language model. It was designed for studying German university lecture notes in English on consumer hardware, without a paid inference API.

![StudyAI document workspace](docs/screenshots/workspace.png)

## Features

- Browser-specific library with duplicate detection, document removal and the last 50 saved results.
- Select an active lecture and up to three additional PDFs per question.
- Reuse local embeddings after restarting the app.
- PDF upload and text extraction, with validation and a 20 MB request limit.
- Document question answering with inspectable PDF page references and source passages.
- Multilingual semantic search using E5 embeddings and in-memory Qdrant.
- Optional cross-encoder reranking of retrieved passages.
- On-demand summaries, flashcards and practice quizzes with retries and partial-result handling.
- Responsive dark-themed workspace with loading states and expandable answers.

## Architecture

```mermaid
flowchart TD
    A[Lecture PDF] --> B[Flask upload and text extraction]
    B --> C[Page-aware chunking]
    C --> D[Multilingual E5 embeddings]
    D --> E[(In-memory Qdrant index)]
    Q[User question] --> F[Query embedding]
    F --> E
    E --> G[Dense retrieval]
    G -->|Fast mode: top 5| I[Grounded prompt]
    G -->|Reranked mode: top 12| H[Multilingual cross-encoder]
    H -->|Top 5| I
    I --> J[Ollama / Qwen3 4B]
    J --> K[Match evidence quotes to pages]
    K --> L[Answer with PDF page references]
    B --> M[Full-document study chunks]
    M --> N[Local LLM: focused JSON generation]
    N --> O[Retry and partial-result handling]
    O --> P[Summary / Flashcards / Quiz]
```

The retrieval index is built lazily when the first question is asked. A bounded cache retains up to two document indexes. Each index is isolated and uses cosine similarity over normalized embeddings. The optional reranker scores question–passage pairs before selecting the final context. The app reserves one candidate per selected PDF, then fills the remaining slots by relevance. Ollama returns supporting quotations. Each quote must match a single retrieved document and page after case and whitespace normalization. Missing numbers or uppercase acronyms in the quoted evidence can block an answer. These checks cannot guarantee that a passage supports the model’s interpretation.

Study material generation is a separate workflow over the full active PDF. Each section is processed independently, with one retry for recoverable failures and visible warnings when only partial results are available.

## Answer evaluation

The [ten-question check](evaluation/answers.py) uses the bundled English and German PDFs. Six questions require one page, two require both documents and two ask about facts missing from the notes.

| Model | Single page | Both PDFs | Missing facts | Overall | Median time |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 4B](evaluation/answer-qwen.json) · default | 6/6 | 2/2 | 2/2 | 10/10 | 8.17 s |
| [Llama 3.2 3B](evaluation/answer-results.json) | 5/6 | 0/2 | 1/2 | 6/10 | 4.35 s |

Each row represents one local run including the first cold query. Llama declined three answerable questions and supplied a playback detail when asked for a price. Qwen's two missing-fact cases each took about 25 seconds. To try the faster model with an existing installation, run `OLLAMA_MODEL=llama3.2:3b python app.py`.

The scorer checks expected answer fragments and required pages. It permits extra citations and cannot reliably detect reversed relationships or unrelated claims. For missing facts, the app must return its fallback with no sources. Rejected model output also produces that fallback. These synthetic questions were reused during development, so the scores cannot establish general accuracy. Earlier runs record the [baseline](evaluation/answer-baseline.json), [numbered IDs](evaluation/answer-ids.json) and [quote matching](evaluation/answer-quotes.json).

Run from the repository root with Ollama active. Use a fresh output filename for each run.

```bash
STUDY_RESULTS=answer-run.json python -m evaluation.answers
```

## Retrieval evaluation

A development benchmark compares a lexical keyword-overlap baseline, dense retrieval and dense retrieval with reranking. It contains **24 questions over 20 German passages**, evaluated at K=5, with a candidate pool of 12 for reranking.

| Method | Recall@5 | MRR@5 | nDCG@5 | Mean retrieval latency |
|---|---:|---:|---:|---:|
| Keyword overlap | 0.312 | 0.264 | 0.265 | 0.1 ms |
| Dense retrieval | 1.000 | 0.979 | 0.985 | 17.7 ms |
| Dense + reranking | 1.000 | 0.979 | 0.976 | 76.5 ms |

Measured on a MacBook Air with 8 GB RAM. Index construction, including the first embedding call, took 9,225.1 ms. Retrieval timings exclude LLM answer generation.

Dense retrieval substantially outperformed the simple keyword baseline on this dataset. Reranking did not improve ranking metrics in this run and increased latency, so dense retrieval is the default. These results are from a small handcrafted development dataset, not an independent benchmark or evidence of perfect answer accuracy.

Reproduce the benchmark:

```bash
python -m evaluation.benchmark --k 5 --candidates 12
```

## Technology stack

| Layer | Technology |
|---|---|
| Application | Python 3.12, Flask, Jinja2 |
| Frontend | HTML, CSS, JavaScript |
| PDF extraction | pypdf |
| Embeddings | `intfloat/multilingual-e5-small` |
| Vector search | Qdrant Client, in-memory mode |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Local inference | Ollama, `qwen3:4b` |
| Output rendering | Markdown, Bleach |
| Evaluation and testing | pytest, Recall, MRR, nDCG |

## Getting started

Prerequisites: Python 3.12, Git and [Ollama](https://ollama.com/download). An internet connection is needed initially to install dependencies and download model weights.

```bash
git clone https://github.com/DenisBallgjini/local-rag-study-assistant.git
cd local-rag-study-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen3:4b
```

Make sure Ollama is running (start the desktop app or run `ollama serve` in a separate terminal if needed). Then start StudyAI:

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), upload a text-based PDF, and choose a question or study material type. The first retrieval request can be slower because it loads the embedding model and constructs the index. The reranker loads only when needed.

To use a different locally installed Ollama model, set `OLLAMA_MODEL` before starting Flask. Version 1.0 uses `qwen3:4b` by default. Existing installations should pull this model or select their previous model explicitly.

![StudyAI PDF upload interface](docs/screenshots/upload.png)

## Try a bilingual study session

1. Upload [Lab handbook.pdf](examples/Lab%20handbook.pdf), then use **New PDF** to upload [Transport.pdf](examples/Transport.pdf).
2. In **Search scope**, include the lab handbook. Ask “Which protocols do the audio app and archive client use respectively?”
3. Check for UDP on Transport page 2 and TCP on Lab handbook page 1. Expand the sources to open the corresponding pages.
4. Generate flashcards for the active lecture. Use **Saved work** to reopen an answer without running the model again.

![Evidence and document links](docs/screenshots/evidence.png)

## Storage and privacy

Run a single local Flask process. The signed browser cookie selects your library. Keep the same host, browser profile and Flask secret. Clearing the cookie or leaving it inactive for 31 days can disconnect the library while files remain on disk. Existing uploads from earlier versions are left in place. Upload the original file again to register it in the new library.

By default, PDFs, the SQLite catalogue, generated text and cached vectors live under the ignored `uploads/` directory. They are unencrypted. **Remove** deletes the selected PDF, its vector file and any saved work using that PDF, including shared answers. Keep your original lecture files separately. Do not expose this personal dashboard on a public network. Set `STUDY_UPLOADS` to an alternative storage directory or `STUDY_PORT` to change the port.

## Repository structure

```text
local-rag-study-assistant/
├── library.py             # Browser-specific library and saved work
├── app.py                 # Flask routes, PDF extraction and rendering
├── study_material.py      # Focused generation, retries, partial results
├── rag/                   # Chunking, embeddings, retrieval, reranking, answers
├── evaluation/            # Dataset, metrics and benchmark runner
├── scripts/               # RAG smoke checks
├── templates/             # Jinja2 views
├── static/                # CSS and JavaScript
├── tests/                 # Automated regression tests
├── docs/screenshots/      # Application screenshots
└── requirements-rag.txt   # Retrieval and testing dependencies
```

## Testing

```bash
python -m pip check
python -m pytest -q
node --check static/js/study.js
```

Local v1.0 checks passed **50 tests**. Coverage includes document validation and isolation, retrieval orchestration, source handling, generation parsing, retries and partial results. Mock-based tests verify application behavior, not the factual accuracy of live model output.

## Limitations

- The compact local model can hallucinate, misinterpret technical details, produce inconsistent Markdown or switch languages. Verify generated notes against the original lecture.
- Source references indicate retrieved evidence selected by the model; they are not a guarantee of factual correctness.
- Scanned PDFs without extractable text are unsupported; OCR and diagram interpretation are not implemented.
- Full-document generation can take several minutes, especially when retries are required.
- In-memory Qdrant collections are reconstructed using saved vectors. Cold startup still loads the embedding model.
- The evaluation uses small development examples. Measure performance on your own course materials.
- The CI workflow runs automated tests without downloading model weights. Live answer evaluation needs Ollama and is run separately.

## Author

**[Denis Ballgjini](https://github.com/DenisBallgjini)** · Computer Engineering Student

I built StudyAI to study German lecture notes in English and check the answers against the original pages.
