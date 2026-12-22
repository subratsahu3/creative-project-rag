"""Grounded creative project blueprint generator (local offline + optional Gemini/OpenAI API)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .index import HybridRAGIndex, tokenize


def _extract_snippet(text: str, max_chars: int = 220) -> str:
    compact = " ".join(line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#"))
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def _call_gemini_if_configured(prompt: str) -> str | None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data["candidates"][0]["content"]["parts"][0]["text"])
    except (urllib.error.URLError, KeyError, IndexError, ValueError):
        return None


def _build_local_blueprint(theme: str, hits: list[dict[str, object]]) -> str:
    domains = list(dict.fromkeys(str(h["domain"]) for h in hits))
    if not domains:
        return f"# Creative Blueprint: {theme}\n\nNo matching knowledge chunks found. Add notes or re-index more sources."

    dom_pair = " × ".join(d.replace("-", " ").replace("_", " ").title() for d in domains[:3])
    keywords = list(dict.fromkeys(tokenize(theme)))[:5]
    kw_line = ", ".join(keywords) if keywords else "cross-domain synthesis"

    lines = [
        f"# Creative Project Blueprint: {theme.strip().title()}",
        "",
        f"**Fusion Domains:** `{dom_pair}`  ",
        f"**Core Keywords:** `{kw_line}`  ",
        f"**Synthesis Mode:** Offline Grounded Synthesizer *(set `GEMINI_API_KEY` for LLM expansion)*",
        "",
        "## 1. Concept & Cross-Domain Hook",
        (
            f"Combine mechanisms from **{domains[0]}**"
            + (f" and **{domains[1]}**" if len(domains) > 1 else "")
            + f" to build an original, open-source interactive project centered on **{theme.strip()}**."
        ),
        "",
        "## 2. Grounded Building Blocks Retrieved from Your Knowledge Base",
    ]
    for i, h in enumerate(hits, 1):
        snippet = _extract_snippet(str(h["text"]))
        lines.append(
            f"- **[{i}] `{h['domain']}` — {h['title']}** "
            f"(`{h['source_path']}` L{h['start_line']}-L{h['end_line']}, RRF `{h['score']}`): {snippet}"
        )

    lines.extend(
        [
            "",
            "## 3. Suggested MVP Architecture",
            "1. **Core Engine (`src/core/`):** Implement the primary mathematical, chemical, or algorithmic kernel grounded in reference `[1]`.",
            "2. **Adapter / Bridge (`src/bridge/`):** Connect it with the workflow, dataset, or control loop inspired by reference `[2]`.",
            "3. **Interactive Explorer & Benchmarks (`ui/` + `tests/`):** Ship a deterministic benchmark harness, invariant tests, and a clean web/CLI demo.",
            "",
            "## 4. First 3 Weekend Milestones",
            "- **Milestone 1 (Day 1):** Lock the I/O contract, baseline simulation/pipeline, and 3 deterministic invariant tests.",
            "- **Milestone 2 (Day 2):** Run a parameter sweep comparing your fused method against a simple baseline and export CSV + SVG plots.",
            "- **Milestone 3 (Day 3):** Publish the interactive demo + README + preprint/post tying directly back to your citations above.",
        ]
    )
    return "\n".join(lines)


def generate_blueprint(
    index: HybridRAGIndex,
    theme: str,
    top_k: int = 5,
    use_llm: bool = True,
) -> dict[str, object]:
    """Retrieve diverse cross-domain chunks and synthesize a grounded project blueprint."""
    hits = index.search(
        query=theme,
        top_k=top_k,
        diverse=True,
        mmr_lambda=0.55,
        prefer_cross_domain=True,
    )
    markdown: str | None = None
    mode = "local"

    if use_llm and os.environ.get("GEMINI_API_KEY") and hits:
        ctx_blocks = []
        for i, h in enumerate(hits, 1):
            ctx_blocks.append(
                f"[{i}] domain={h['domain']} title={h['title']} file={h['source_path']}:{h['start_line']}-{h['end_line']}\n{h['text']}"
            )
        prompt = (
            f"You are a creative research architect. Design ONE bold, feasible, original open-source project "
            f"around the theme: '{theme}'. Combine ideas across the retrieved knowledge chunks below and cite "
            f"sources inline as [1], [2], etc. Include: Title, One-Line Pitch, Cross-Domain Mechanism, MVP "
            f"Architecture, Evaluation Metric, and 3 Concrete Milestones.\n\nRetrieved Context:\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        llm_out = _call_gemini_if_configured(prompt)
        if llm_out:
            markdown = llm_out
            mode = "gemini"

    if markdown is None:
        markdown = _build_local_blueprint(theme, hits)

    return {
        "theme": theme,
        "mode": mode,
        "domains_used": list(dict.fromkeys(str(h["domain"]) for h in hits)),
        "sources": hits,
        "blueprint_md": markdown,
    }
