# Creative Project RAG

A zero-dependency local **Hybrid RAG (BM25 + TF-IDF char/word n-grams + Reciprocal Rank Fusion + MMR diversity)** engine built to turn your existing research papers, repos, and notes into **grounded cross-domain creative project blueprints**.

## Features
- **Works 100% offline** (pure Python stdlib, zero external pip installs)
- **Optional LLM Synthesis:** Set `GEMINI_API_KEY` to upgrade `ideate` from the offline grounded synthesizer to Gemini 2.5 Flash
- **Safe indexing:** Automatically skips `.env*`, credentials, `node_modules`, `.venv`, `.git`, `dist`, and binaries
- **Line-level provenance:** Every retrieved chunk preserves exact file path and line range
- **Built-in Dark-Mode Web UI:** Search, trigger cross-domain project blueprints, and add new notes live

## Quick Start
```powershell
$env:PYTHONPATH = "D:\Subrat\creative-project-rag\src"

# 1. Index knowledge + your research papers/repos
python -m creative_rag.cli index `
  --source D:\Subrat\creative-project-rag\knowledge `
  --source D:\Subrat\gibbsswarm-paper `
  --source D:\Subrat\qmpemba-paper `
  --source D:\Subrat\subratsahu3

# 2. Hybrid cross-domain search
python -m creative_rag.cli search "chemistry spectroscopy interactive AI" --cross-domain

# 3. Generate a grounded creative project blueprint
python -m creative_rag.cli ideate "quantum chemistry audio simulator"

# 4. Launch the interactive Web UI (http://127.0.0.1:8787)
python -m creative_rag.cli serve
```

## Run Tests
```powershell
python -m unittest discover -s D:\Subrat\creative-project-rag\tests -v
```
