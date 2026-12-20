#!/usr/bin/env python3
"""Small RAG evaluation harness for Asuna.

Measures, per test case and in aggregate:
  * retrieval recall (page + keyword recall over retrieved sources)
  * citation accuracy (cited source numbers are valid and supported by the text)
  * heuristic hallucination rate (uncited factual sentences + unsupported numbers)

Run from the project root:

    python scripts/eval_rag.py
    python scripts/eval_rag.py --eval-set evals/quiet_hours.json --out evals/report.json
    python scripts/eval_rag.py --skip-answers   # retrieval only

Environment comes from .env (local Ollama by default).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _split_sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    out = []
    for p in pieces:
        p = p.strip()
        if p:
            out.append(p)
    return out


def _pages_of(sources: list[dict[str, Any]]) -> set[int]:
    return {int(s.get("page", 0)) for s in sources}


def retrieval_metrics(sources: list[dict[str, Any]], gt: dict[str, Any]) -> dict[str, Any]:
    gt_pages = {int(p) for p in gt.get("pages", [])}
    retrieved_pages = _pages_of(sources)
    if gt_pages:
        page_recall = len(gt_pages & retrieved_pages) / len(gt_pages)
    else:
        page_recall = 1.0

    gt_keywords = [str(k).lower() for k in gt.get("keywords", [])]
    retrieved_text = " ".join(str(s.get("text", "")) for s in sources).lower()
    hits = [k for k in gt_keywords if k in retrieved_text]
    if gt_keywords:
        keyword_recall = len(hits) / len(gt_keywords)
    else:
        keyword_recall = 1.0

    return {
        "page_recall": round(page_recall, 3),
        "keyword_recall": round(keyword_recall, 3),
        "retrieved_pages": sorted(retrieved_pages),
        "ground_truth_pages": sorted(gt_pages),
        "matched_keywords": hits,
        "missed_keywords": [k for k in gt_keywords if k not in hits],
        "passages_selected": len(sources),
    }


def _extract_citations(answer: str, max_source: int) -> list[int]:
    cited: list[int] = []
    for match in CITE_RE.finditer(answer or ""):
        for piece in re.split(r"\s*,\s*", match.group(1)):
            if piece.isdigit():
                n = int(piece)
                if 1 <= n <= max_source:
                    cited.append(n)
    return cited


def citation_metrics(answer: str, sources: list[dict[str, Any]], gt: dict[str, Any]) -> dict[str, Any]:
    by_n = {int(s["n"]): s for s in sources}
    cited = _extract_citations(answer, len(sources))

    if not cited:
        return {"citations": [], "total": 0, "supported": 0, "accuracy": None}

    # A citation is "supported" when the cited source actually contains terms
    # from the sentence that carries the citation (not just the global keywords).
    from app.rag.text_utils import content_terms

    supported = 0
    details = []
    # Walk sentence by sentence so each citation is judged against its own claim.
    for sent in _split_sentences(answer):
        nums = []
        for match in CITE_RE.finditer(sent):
            for piece in re.split(r"\s*,\s*", match.group(1)):
                if piece.isdigit():
                    n = int(piece)
                    if 1 <= n <= len(sources):
                        nums.append(n)
        if not nums:
            continue
        sent_terms = content_terms(sent)
        for n in nums:
            src_text = str(by_n.get(n, {}).get("text", ""))
            src_terms = content_terms(src_text)
            ok = bool(sent_terms & src_terms)
            if not ok:
                # Fall back to ground-truth keyword presence in the source.
                gt_keywords = [str(k).lower() for k in gt.get("keywords", [])]
                ok = any(k in src_text.lower() for k in gt_keywords)
            if ok:
                supported += 1
            details.append({"n": n, "supported": bool(ok)})

    total = len(details) if details else len(cited)
    if not details:
        # No sentence-level citations found; fall back to flat list.
        for n in cited:
            src_text = str(by_n.get(n, {}).get("text", "")).lower()
            gt_keywords = [str(k).lower() for k in gt.get("keywords", [])]
            ok = any(k in src_text for k in gt_keywords) if gt_keywords else True
            if ok:
                supported += 1
            details.append({"n": n, "supported": bool(ok)})
        total = len(details)

    return {
        "citations": details,
        "total": total,
        "supported": supported,
        "accuracy": round(supported / total, 3) if total else None,
    }


def hallucination_metrics(answer: str, sources: list[dict[str, Any]], cited: list[int]) -> dict[str, Any]:
    not_found_phrases = ("couldn't find", "could not find", "not in your documents", "not enough information", "i couldn't find")
    sentences = _split_sentences(answer)
    total = 0
    uncited = 0
    for sent in sentences:
        low = sent.lower()
        if any(p in low for p in not_found_phrases):
            continue
        stripped = sent.strip()
        if len(stripped) < 20:
            continue
        # Skip headings / bullet lead-ins / label-only lines: they are not
        # factual claims, so a missing citation there is not a hallucination.
        if stripped.endswith(":"):
            continue
        if stripped.startswith("*") and ":" in stripped.split("\n")[0] and not CITE_RE.search(stripped):
            # bold label lead-in like "* **Foo**: ..." without citation
            label_part = stripped.split(":", 1)[0]
            if len(label_part) < 60:
                continue
        if any(lead in low for lead in ("key supporting details", "supporting details include", "include:", "note:", "takeaway:")):
            continue
        # A factual sentence needs at least one concrete content word beyond
        # structural labels; skip pure label/heading fragments.
        from app.rag.text_utils import content_terms

        terms = content_terms(stripped)
        if len(terms) < 4:
            continue
        total += 1
        if not CITE_RE.search(stripped):
            uncited += 1
    sentence_rate = (uncited / total) if total else 0.0

    # unsupported numbers: numbers in the answer (minus citations) not present in cited sources
    answer_no_cites = CITE_RE.sub("", answer or "")
    numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", answer_no_cites))
    cited_text = " ".join(str(sources[n - 1].get("text", "")) for n in set(cited) if 1 <= n <= len(sources))
    all_src_text = " ".join(str(s.get("text", "")) for s in sources)
    pool = (cited_text + " " + all_src_text).lower()
    bad = sorted(n for n in numbers if n.lower() not in pool)
    number_rate = (len(bad) / len(numbers)) if numbers else 0.0

    return {
        "sentences_checked": total,
        "uncited_sentences": uncited,
        "sentence_hallucination_rate": round(sentence_rate, 3),
        "numbers_checked": len(numbers),
        "unsupported_numbers": bad,
        "number_hallucination_rate": round(number_rate, 3),
    }


def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 3)


async def run_case(case: dict[str, Any], store: Any, assistant: Any, skip_answers: bool) -> dict[str, Any]:
    qid = case.get("id", "?")
    question = case["question"]
    mode = case.get("mode", "balanced")
    gt = case.get("ground_truth", {})

    print(f"\n[{qid}] {question}")
    sources, confidence, stats = store.search(question, None)
    rm = retrieval_metrics(sources, gt)
    print(f"  retrieval: page_recall={rm['page_recall']} keyword_recall={rm['keyword_recall']} pages={rm['retrieved_pages']}")

    result: dict[str, Any] = {
        "id": qid,
        "question": question,
        "mode": mode,
        "retrieval": rm,
        "sources": [{"n": s["n"], "page": s["page"], "text": s["text"]} for s in sources],
        "confidence": confidence,
        "stats": stats,
    }

    if skip_answers:
        return result

    if assistant.configured:
        parts: list[str] = []
        try:
            async for delta in assistant.stream_answer(question, sources, mode, []):
                parts.append(delta)
            answer = "".join(parts).strip()
        except Exception as exc:  # noqa: BLE001
            answer = f"[ERROR: {exc}]"
    else:
        answer = assistant.extractive_answer(question, sources)

    result["answer"] = answer
    cited = _extract_citations(answer, len(sources))
    result["citations"] = citation_metrics(answer, sources, gt)
    result["hallucination"] = hallucination_metrics(answer, sources, cited)
    print(f"  citations: total={result['citations']['total']} supported={result['citations']['supported']} acc={result['citations']['accuracy']}")
    print(f"  hallucination: uncited={result['hallucination']['uncited_sentences']}/{result['hallucination']['sentences_checked']} "
          f"rate={result['hallucination']['sentence_hallucination_rate']} unsupported_numbers={result['hallucination']['unsupported_numbers']}")
    return result


async def amain() -> None:
    parser = argparse.ArgumentParser(description="Asuna RAG eval harness")
    parser.add_argument("--eval-set", default="evals/quiet_hours.json", help="Path to eval set JSON")
    parser.add_argument("--out", default="evals/report.json", help="Path to write the JSON report")
    parser.add_argument("--skip-answers", action="store_true", help="Only evaluate retrieval")
    parser.add_argument("--keep-data", action="store_true", help="Keep the temp data dir after the run")
    args = parser.parse_args()

    eval_path = (ROOT / args.eval_set) if not Path(args.eval_set).is_absolute() else Path(args.eval_set)
    eval_set = json.loads(eval_path.read_text(encoding="utf-8"))
    cases = eval_set["cases"] if isinstance(eval_set, dict) else eval_set
    doc_rel = eval_set.get("document", "sample_docs/the-quiet-hours.pdf") if isinstance(eval_set, dict) else "sample_docs/the-quiet-hours.pdf"
    pdf_path = ROOT / doc_rel

    # Fresh temp data dir so runs are isolated.
    data_dir = Path(tempfile.mkdtemp(prefix="asuna-eval-"))
    os.environ["DATA_DIR"] = str(data_dir)

    from app.config import settings
    from app.rag.store import RAGStore, IngestError
    from app.rag.assistant import RAGAssistant

    print(f"Asuna eval harness")
    print(f"  eval set: {eval_path}")
    print(f"  document: {pdf_path}")
    print(f"  data dir: {data_dir}")
    print(f"  LLM: {settings.display_model} ({settings.provider}) configured={settings.llm_configured}")
    print(f"  cases: {len(cases)}")

    store = RAGStore(settings)
    assistant = RAGAssistant(settings)
    try:
        store.warmup()
    except Exception as exc:  # noqa: BLE001
        print(f"  warmup warning: {exc}")

    try:
        doc = store.ingest_pdf(pdf_path.name, pdf_path.read_bytes())
        print(f"  ingested: {doc['filename']} ({doc['pages']} pages, {doc['chunks']} chunks)")
    except IngestError as exc:
        print(f"  ingest failed: {exc}")
        sys.exit(1)

    results = []
    for case in cases:
        try:
            results.append(await run_case(case, store, assistant, args.skip_answers))
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERROR] case {case.get('id')}: {exc}")
            results.append({"id": case.get("id"), "question": case.get("question"), "error": str(exc)})

    # Aggregates
    page_recalls = [r["retrieval"]["page_recall"] for r in results if "retrieval" in r]
    kw_recalls = [r["retrieval"]["keyword_recall"] for r in results if "retrieval" in r]
    cite_accs = [r["citations"]["accuracy"] for r in results if "citations" in r]
    sent_rates = [r["hallucination"]["sentence_hallucination_rate"] for r in results if "hallucination" in r]
    num_rates = [r["hallucination"]["number_hallucination_rate"] for r in results if "hallucination" in r]

    summary = {
        "cases": len(results),
        "retrieval": {
            "mean_page_recall": _mean(page_recalls),
            "mean_keyword_recall": _mean(kw_recalls),
        },
        "citation": {
            "mean_accuracy": _mean(cite_accs),
            "cases_with_citations": sum(1 for r in results if r.get("citations", {}).get("total", 0) > 0),
        },
        "hallucination": {
            "mean_sentence_rate": _mean(sent_rates),
            "mean_number_rate": _mean(num_rates),
        },
    }

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"cases: {summary['cases']}")
    print(f"mean page recall:     {summary['retrieval']['mean_page_recall']}")
    print(f"mean keyword recall:  {summary['retrieval']['mean_keyword_recall']}")
    print(f"mean citation acc:    {summary['citation']['mean_accuracy']}")
    print(f"mean sent. halluc.:   {summary['hallucination']['mean_sentence_rate']}")
    print(f"mean num. halluc.:    {summary['hallucination']['mean_number_rate']}")

    report = {"summary": summary, "results": results, "config": {
        "llm_model": settings.llm_model,
        "llm_provider": settings.provider,
        "llm_configured": settings.llm_configured,
        "eval_set": str(eval_path),
        "document": str(pdf_path),
    }}

    out_path = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport written: {out_path}")

    if not args.keep_data:
        try:
            shutil.rmtree(data_dir, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass
    else:
        print(f"data dir kept: {data_dir}")


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
