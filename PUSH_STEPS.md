# Pushing this project to GitHub and deploying it

## 1. Put it on GitHub

```bash
cd kfs-ai-advisor
git init
git add .
git commit -m "Academic advisor RAG over the Faculty of AI bylaws"
git branch -M main
git remote add origin https://github.com/<your-username>/kfs-ai-advisor.git
git push -u origin main
```

Create the empty repository on GitHub first (no README, no .gitignore).
If `git push` asks for a password, use a personal access token as the password.

The index is committed on purpose: `data/index/embeddings.npy` is 1 MB and the
app needs it at start-up. If you would rather not commit it, delete that file
and the app will build the vectors on first run (slower start, same answers).

## 2. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. New app → "Deploy a public app from GitHub".
3. Repository: `<your-username>/kfs-ai-advisor`, branch `main`, main file `app.py`.
4. Open **Advanced settings** and set **Python version to 3.11**. This matters:
   the default version does not build the ONNX runtime wheel cleanly.
5. Deploy. First start takes 2-4 minutes (installs fastembed and downloads the
   41 MB embedding model).

## 3. After it is live

- Ask one question in Arabic and check that the answer shows the document name,
  the article number and the page.
- If the app runs out of memory, set `ADVISOR_DISABLE_DENSE=1` in the app's
  secrets/settings; it falls back to BM25 and keeps working.

## 4. Updating

Add the PDF/DOCX to `data/corpus/`, add an entry to `data/corpus/manifest.json`,
then locally:

```bash
python scripts/ingest.py
git add data/corpus data/index
git commit -m "Add <document> to the corpus"
git push
```

Streamlit Cloud redeploys on push.
