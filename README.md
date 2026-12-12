# مرشد أكاديمي للوائح كلية الذكاء الاصطناعي — جامعة كفر الشيخ

Retrieval-augmented academic advisor for students of the Faculty of Artificial
Intelligence, Kafrelsheikh University. Every answer is a verbatim quote from a
bylaw, with the document name, the article number and the page it came from.
When the bylaws do not cover a question, it says so instead of guessing.

Arabic-first: Arabic normalisation, right-to-left UI, Egyptian-dialect questions
over formal bylaw text.

## What is indexed

| id | document | level | articles | pages |
| --- | --- | --- | --- | --- |
| faculty-2019 | اللائحة الداخلية للكلية — بكالوريوس 2019 | undergraduate | 23 | 42 |
| general-ai-2023 | لائحة برنامج الذكاء الاصطناعي العام 2023 | undergraduate | 27 | 44 |
| bio-ai-2020 | لائحة برنامج الذكاء الاصطناعي الحيوي 2020 | undergraduate | 26 | 48 |
| vr-ar-program | لائحة برنامج الواقع الافتراضي والمعزز | undergraduate | 27 | 45 |
| masters-2024 | لائحة الماجستير 10-9-2024 | postgraduate | 31 | 17 |
| diploma-2024 | لائحة الدبلوم الأكاديمي 2024-2025 | postgraduate | 28 | 63 |
| postgrad-2021 | لائحة الدراسات العليا 2021 (النسخة الكاملة) | postgraduate | 37 | 77 |

689 chunks in total. The manifest is `data/corpus/manifest.json`.

## Ingest a new document

```bash
pip install -r requirements-dev.txt
python scripts/ingest.py                      # rebuild everything in the manifest
python scripts/ingest.py --only faculty-2019   # one corpus
python scripts/ingest.py path/to/new.pdf --id new-corpus --title "لائحة ..." --level undergraduate
```

`ingest.py` reads PDF and DOCX, repairs the Arabic text, splits by article, keeps
page numbers, builds BM25 and the dense vectors. Nothing else needs to change.

## How the text is repaired

The faculty's PDFs were produced from Word files whose lam-alef ligature is
stored reversed: خلال extracts as خالل and الاصطناعي as االصطناعي. The pipeline

1. rejoins words the PDF split into single letters (مرحل ة → مرحلة),
2. puts the reversed pair back using an Arabic word list as evidence
   (`data/lexicon/ar_words.txt.gz`, from LibreOffice's ar dictionary),
3. normalises letters and indexes both spellings of every alef+lam pair, so a
   reversed spelling in the source still matches a normally typed question.

The 2023 program PDF stores Arabic in presentation-form glyphs; Unicode NFKC
converts it back. Word files are read paragraph by paragraph with table rows
flattened in document order.

## Scanned pages

`general-ai-2023` pages 1, 2 and 6 have no text layer. Page 6 is a scan of the
printed page 4 and holds articles 3-6 (الدرجات العلمية، شروط القبول، نظام الدراسة،
لغة التدريس), including the 144-hour requirement. Those pages are OCR'd with
tesseract's Arabic model and indexed as chunks marked "صفحة ممسوحة", so the UI can
warn that the passage came from a scan. Page 6 is clean; pages 1-2 (cover and
ministerial-decree boilerplate) are partly garbled and should not be quoted.
`bio-ai-2020` page 2 is a blank scan; no rules are lost.

## Two revisions of the 2021 postgraduate bylaw

Two Word files carry the same name. The fuller 422 KB revision (26 articles,
185k characters) is the one indexed, by the user's decision; the 244 KB copy
(38 articles, 97k characters) is not in the index. Ten of the 26 shared articles
differ in wording between the two, and article 18 reads الدبلوم التطبيقي in the
indexed revision against الدبلوم المهني in the other, so a reader should know
which text they are reading. Answers taken from this corpus say so, and point to
the 2024 masters and diploma bylaws as the newer authority for those levels.

## Retrieval

- BM25 over Arabic-normalised tokens, with both lam-alef spellings indexed.
- Dense: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via
  fastembed (ONNX, no torch).
- Hybrid: reciprocal rank fusion of the two, then an authority preference for
  the current document of the level the student picked, and a small down-weight
  for chunks that are mostly English (course catalogues, accreditation
  self-studies) so Arabic rules rank first.
- Optional cross-encoder rerank: `BAAI/bge-reranker-v2-m3-int8` (wired, off by
  default, see "Limits").

## Measured retrieval

63 labelled student questions across the seven documents, top-10, real runs
(`eval/gold.jsonl`, `python eval/run_eval.py --mode ...`):

| configuration | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| BM25, searching inside the right document | 0.683 | 0.810 | 0.810 | 0.741 | 0.759 |
| dense, same | 0.492 | 0.571 | 0.587 | 0.535 | 0.548 |
| hybrid, same | 0.714 | 0.841 | 0.857 | 0.776 | 0.797 |
| hybrid, every document in one pool | 0.302 | 0.508 | 0.667 | 0.444 | 0.541 |

The last row is the cost of not knowing which bylaw a question belongs to, and
it is why the app asks for the level and the program first.

## Limits, stated plainly

- **There is no automatic refusal, on purpose.** Measured against 63 in-scope and
  12 out-of-scope questions, every gate tested refused more real questions than
  off-topic ones: a BM25 term-coverage floor of 0.25 refused 14% of in-scope and
  only 8% of out-of-scope; dense similarity at 0.20 refused 38% of in-scope and
  8% of out-of-scope; a "how much of the question appears in the passage" test at
  0.35 refused 51% and caught 58%. A gate that only subtracts was removed, so
  every question gets its best-matching passage. What keeps that honest is the
  shape of the answer: it is a verbatim quote with document, article and page, so
  a passage that does not answer the question is visible as such, and the UI says
  so under every answer. A real coverage check needs a model that reads the
  passage and decides, which needs an LLM key this build does not have.
- **The cross-encoder rerank is wired but off.** It needs about 1 GB; the
  deployed app runs in 1 GB total, and on the build machine it is only
  survivable in a process of its own. Numbers for it are therefore not in the
  table above, because they were not measured on the full set.
- **Egyptian-dialect questions cost recall.** "كام ساعة محتاج عشان أتخرج" uses
  words the bylaws never use; lexical coverage punishes it even when retrieval
  finds the right article.
- **Study-plan questions are the weakest.** Asking for the courses of a given
  year sometimes lands on a neighbouring article instead of the plan table.
- The 2021 postgraduate corpus is secondary by design; the 2024 bylaws govern
  masters and diploma questions.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app loads `data/index` (chunks, BM25, vectors, per-document article text) and
needs no rebuild at start-up.

## Layout

```
app.py                 Streamlit UI (Arabic, RTL)
rag/arabic.py          lam-alef repair, normalisation, tokenisation
rag/extract.py         PDF/DOCX → articles → chunks, OCR for scanned pages
rag/index.py           BM25 and index persistence
rag/retrieve.py        BM25 + dense + RRF + optional rerank
rag/answer.py          quote selection, citations, refusal
scripts/ingest.py      one command to rebuild the index
eval/                  gold questions, out-of-scope set, measured results
data/corpus/           source documents + manifest
data/index/            built index (chunks, bm25, vectors, articles)
```
