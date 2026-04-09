"""
Extract Quantifiable Metrics from Academic Papers.

Uses LM Studio (local LLM) to analyze papers in the database
and extract operationalizable metrics for the GP screening framework.

Usage:
    python literature/extract_metrics.py --paper-id "sharpe1992"
    python literature/extract_metrics.py --all
"""

import argparse
import json
import os
import time
from typing import Optional

LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL = "qwen3.5-35b-a3b"
MAX_TOKENS = 4000


def extract_balanced_json(text: str) -> tuple[Optional[str], str]:
    """Extract first balanced JSON object from text. Returns (json_str, remainder)."""
    if not text:
        return None, ""
    first_brace = text.find("{")
    if first_brace < 0:
        return None, ""
    depth = 0
    in_string = False
    escape_next = False
    for i in range(first_brace, len(text)):
        c = text[i]
        if escape_next:
            escape_next = False
            continue
        if c == "\\" and in_string:
            escape_next = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[first_brace : i + 1], text[i + 1 :]
    return None, ""


def parse_json_response(content: str) -> Optional[dict]:
    """Try multiple strategies to parse JSON from LLM response."""
    if not content:
        return None

    # Strategy 1: direct parse
    try:
        return json.loads(content)
    except:
        pass

    # Strategy 2: find balanced first JSON
    json_str, _ = extract_balanced_json(content)
    if json_str:
        try:
            return json.loads(json_str)
        except:
            pass

    # Strategy 3: find largest JSON object by key count
    best = None
    best_keys = 0
    depth = 0
    candidates = []
    for i, c in enumerate(content):
        if c == "{":
            depth += 1
            if not candidates or candidates[-1][1] >= 0:
                candidates.append([i, -1])
        elif c == "}":
            depth -= 1
            if candidates and candidates[-1][1] == -1:
                candidates[-1][1] = i

    for start, end in candidates:
        if end > start:
            try:
                candidate = content[start : end + 1]
                parsed = json.loads(candidate)
                n = len(parsed.keys()) if isinstance(parsed, dict) else len(parsed)
                if n > best_keys:
                    best_keys = n
                    best = parsed
            except:
                pass

    return best


def load_paper_text(paper: dict, db_path: str) -> str:
    """Load paper text from cache or abstract."""
    cache_dir = os.path.join(os.path.dirname(db_path), "paper_cache")
    paper_id = paper["id"].replace(":", "_")
    cache_path = os.path.join(cache_dir, f"{paper_id}.txt")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return f.read()
    return paper.get("abstract", "")


def extract_with_lmstudio(paper: dict, paper_text: str, model: str = MODEL) -> dict:
    """Extract metrics from paper using LM Studio."""
    import httpx

    prompt = (
        'Return ONLY valid JSON (no markdown, no explanation).\n'
        '{"paper_id":"' + paper["id"] + '",'
        '"metrics":[{"name":"metric_name","value":0.0,"description":"..."}],'
        '"param_suggestions":[{"param_name":"SCREEN_WEIGHTS.cycle_position","suggested_value":0.25,"confidence":0.5}],'
        '"lookback_suggestions":[{"metric":"correlation_lookback","suggested_value":90}],'
        '"summary":"brief"}\n\n'
        'TITLE: ' + paper.get("title", "")[:200] + '\n'
        'ABSTRACT: ' + paper_text[:2000]
    )

    messages = [
        {"role": "system", "content": "You are a quantitative finance researcher."},
        {"role": "user", "content": prompt},
    ]

    try:
        with httpx.Client(timeout=180) as client:
            resp = client.post(
                LM_STUDIO_URL,
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": MAX_TOKENS,
                    "temperature": 0.0,
                },
            )
            resp.raise_for_status()
            result = resp.json()
            content = result["choices"][0]["message"]["content"]

            parsed = parse_json_response(content)
            if parsed:
                parsed["raw_response"] = content
                return parsed
            return {"error": "Could not parse JSON", "raw": content[:500]}

    except Exception as e:
        return {"error": str(e), "paper_id": paper.get("id")}


def main():
    parser = argparse.ArgumentParser(description="Extract metrics from papers")
    parser.add_argument("--paper-id", type=str, help="Extract from specific paper ID")
    parser.add_argument("--all", action="store_true", help="Extract from all papers")
    parser.add_argument("--model", type=str, default=MODEL, help="LM Studio model")
    parser.add_argument("--db", type=str, default="literature/paper_db.json", help="Paper DB path")
    parser.add_argument("--output", type=str, default="literature/extracted_metrics.json", help="Output path")
    args = parser.parse_args()

    db_path = os.path.join(os.path.dirname(__file__), "..", args.db)
    output_path = os.path.join(os.path.dirname(__file__), "..", args.output)

    if not os.path.exists(db_path):
        print(f"ERROR: Paper DB not found at {db_path}")
        print("Run paper_loader.py --seed first.")
        return

    with open(db_path) as f:
        db = json.load(f)

    if os.path.exists(output_path):
        with open(output_path) as f:
            extractions = json.load(f)
    else:
        extractions = {"papers": []}

    existing_ids = {e.get("paper_id") for e in extractions["papers"]}

    if args.paper_id:
        papers = [p for p in db["papers"] if p["id"] == args.paper_id]
        papers_to_process = papers if papers else []
    elif args.all:
        papers_to_process = [p for p in db["papers"] if p["id"] not in existing_ids]
    else:
        papers_to_process = [p for p in db["papers"] if p["id"] not in existing_ids][:3]

    print(f"Papers to process: {len(papers_to_process)}")

    for i, paper in enumerate(papers_to_process):
        print(f"\n[{i+1}/{len(papers_to_process)}] {paper['id']}...")
        print(f"  {paper.get('title', '')[:80]}")

        paper_text = load_paper_text(paper, db_path)
        result = extract_with_lmstudio(paper, paper_text, model=args.model)

        if "error" not in result:
            extractions["papers"].append(result)
            n_metrics = len(result.get("metrics", []))
            n_params = len(result.get("param_suggestions", []))
            n_lookbacks = len(result.get("lookback_suggestions", []))
            print(f"  OK: {n_metrics} metrics, {n_params} param suggestions, {n_lookbacks} lookback suggestions")
        else:
            print(f"  ERROR: {result['error']}")

        with open(output_path, "w") as f:
            json.dump(extractions, f, indent=2)
        time.sleep(1)

    print(f"\nDone. Total extracted: {len(extractions['papers'])}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
