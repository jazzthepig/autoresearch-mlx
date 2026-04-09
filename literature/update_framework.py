"""
Literature-Backed Parameter Update Framework.

Aggregates param suggestions from extracted_metrics.json,
maps them to screen.py parameters, and generates prioritized
change proposals ranked by confidence and academic support.

Usage:
    uv run literature/update_framework.py              # generate proposals
    uv run literature/update_framework.py --apply-best # apply highest-confidence changes
    uv run literature/update_framework.py --dry-run    # preview without modifying screen.py
"""

import argparse
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

# Path resolution
SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
METRICS_PATH = os.path.join(SCRIPT_DIR, "extracted_metrics.json")
PAPER_DB_PATH = os.path.join(SCRIPT_DIR, "paper_db.json")
SCREEN_PY_PATH = os.path.join(PROJECT_DIR, "screen.py")

# ---------------------------------------------------------------------------
# Screen.py parameter mapping (how literature params map to screen.py)
# ---------------------------------------------------------------------------

# Maps literature param names → (screen.py variable name, value extractor)
# Updated for 5-pillar CIS framework (Phase 1 refactor)
PARAM_MAP = {
    "W_M": {
        # W_CYCLE (cycle_position weight) maps to W_M (Momentum pillar weight)
        # Literature: Carhart 1997 momentum factor, Fernandez 2019 risk premium
        "literature_names": [
            "SCREEN_WEIGHTS.cycle_position",
            "MOMENTUM_WEIGHTS.cycle_position",
        ],
        "screen_var": "W_M",
        "current_value": 0.20,
    },
    "W_O": {
        # O pillar (On-chain Risk) weight - informed by PStore 2003 liq beta
        "literature_names": [],
        "screen_var": "W_O",
        "current_value": 0.20,
    },
    "W_A": {
        # A pillar (Alpha Independence) weight - informed by Sharpe style analysis
        "literature_names": [],
        "screen_var": "W_A",
        "current_value": 0.20,
    },
    "LOOKBACK_MOM": {
        # Carhart 1997: 12-month momentum lookback (252 trading days)
        "literature_names": [
            "momentum_lookback",
            "MOMENTUM_LOOKBACK_MONTHS",
        ],
        "screen_var": "LOOKBACK_MOM",
        "current_value": 252,
    },
    "LOOKBACK_ALPHA": {
        # Sharpe 1992: 36-month (252 trading days) for style analysis
        "literature_names": [
            "return_history_months",
        ],
        "screen_var": "LOOKBACK_ALPHA",
        "current_value": 252,
    },
    "LOOKBACK_ONCH": {
        # PStore 2003: 60-90 day liquidity beta estimation
        "literature_names": [
            "liquidity_beta_estimation",
            "REGRESSION_WINDOW_MONTHS",
        ],
        "screen_var": "LOOKBACK_ONCH",
        "current_value": 90,
    },
    "ALLOCATION_METHOD": {
        "literature_names": [
            "allocation_method",
        ],
        "screen_var": "ALLOCATION_METHOD",
        "current_value": "equal_weight",
    },
    "CORRELATION_THRESHOLD": {
        "literature_names": [
            "correlation_threshold",
        ],
        "screen_var": "CORRELATION_THRESHOLD",
        "current_value": None,
    },
}


@dataclass
class ParamProposal:
    screen_param: str
    suggested_value: any
    confidence: float
    sources: list[dict]  # [{paper_id, param_name, value}]
    academic_rationale: str = ""

    @property
    def avg_confidence(self) -> float:
        if not self.sources:
            return 0.0
        return sum(s["confidence"] for s in self.sources) / len(self.sources)

    @property
    def num_sources(self) -> int:
        return len(self.sources)

    def __repr__(self) -> str:
        src_str = ", ".join(f"{s['paper_id']}({s['confidence']})" for s in self.sources)
        return (
            f"ParamProposal({self.screen_param}={self.suggested_value} "
            f"| conf={self.avg_confidence:.2f} | n_src={self.num_sources} | {src_str})"
        )


# ---------------------------------------------------------------------------
# Core aggregation logic
# ---------------------------------------------------------------------------


def load_extracted_metrics() -> dict:
    if not os.path.exists(METRICS_PATH):
        raise FileNotFoundError(f"extracted_metrics.json not found at {METRICS_PATH}")
    with open(METRICS_PATH) as f:
        return json.load(f)


def load_paper_db() -> dict:
    if not os.path.exists(PAPER_DB_PATH):
        return {"papers": []}
    with open(PAPER_DB_PATH) as f:
        return json.load(f)


def aggregate_param_suggestions(metrics: dict) -> dict[str, list[dict]]:
    """Group all param suggestions by their literature param name."""
    aggregated = defaultdict(list)
    for paper in metrics.get("papers", []):
        paper_id = paper.get("paper_id", "unknown")
        for sugg in paper.get("param_suggestions", []):
            param_name = sugg.get("param_name", "")
            aggregated[param_name].append({
                "paper_id": paper_id,
                "value": sugg.get("suggested_value"),
                "confidence": sugg.get("confidence", 0.5),
            })
    return dict(aggregated)


def build_proposals(aggregated: dict[str, list[dict]]) -> list[ParamProposal]:
    """Map literature params to screen.py params and build proposals.

    Multiple literature params can map to the same screen param, so we
    collect ALL suggestions per screen_param and merge them.
    """
    # Reverse map: literature_name → screen_param
    lit_to_screen = {}
    for screen_param, mapping in PARAM_MAP.items():
        for lit_name in mapping["literature_names"]:
            lit_to_screen[lit_name] = screen_param

    # Collect all suggestions per screen_param
    screen_suggestions: dict[str, list[dict]] = defaultdict(list)

    for lit_param, suggestions in aggregated.items():
        if not suggestions:
            continue
        screen_param = lit_to_screen.get(lit_param)
        if screen_param is None:
            continue
        for s in suggestions:
            screen_suggestions[screen_param].append(s)

    # Build one proposal per screen_param
    proposals = []
    for screen_param, suggestions in screen_suggestions.items():
        if not suggestions:
            continue

        values = [s["value"] for s in suggestions]
        first_val = values[0]

        if isinstance(first_val, (int, float)):
            # Weighted average by confidence
            total_conf = sum(s["confidence"] for s in suggestions)
            if total_conf > 0:
                suggested_value = sum(s["value"] * s["confidence"] for s in suggestions) / total_conf
                # Round sensibly
                if 0 < abs(suggested_value) < 10:
                    suggested_value = round(suggested_value, 2)
                elif abs(suggested_value) >= 10:
                    suggested_value = int(round(suggested_value))
                else:
                    suggested_value = 0
            else:
                suggested_value = sum(values) / len(values)
        else:
            # String value: pick highest-confidence source
            best = max(suggestions, key=lambda s: s["confidence"])
            suggested_value = best["value"]

        avg_conf = sum(s["confidence"] for s in suggestions) / len(suggestions)

        proposal = ParamProposal(
            screen_param=screen_param,
            suggested_value=suggested_value,
            confidence=avg_conf,
            sources=suggestions,
        )
        proposals.append(proposal)

    return proposals


def rank_proposals(proposals: list[ParamProposal]) -> list[ParamProposal]:
    """Sort by confidence descending, then by number of sources descending."""
    return sorted(proposals, key=lambda p: (p.avg_confidence, p.num_sources), reverse=True)


# ---------------------------------------------------------------------------
# Screen.py update logic
# ---------------------------------------------------------------------------


def get_current_screen_py() -> str:
    with open(SCREEN_PY_PATH) as f:
        return f.read()


def generate_paper_bet_comment(proposal: ParamProposal, paper_db: dict) -> str:
    """Generate a paper-bet comment block for a proposal."""
    sources = proposal.sources
    top_sources = sorted(sources, key=lambda s: s["confidence"], reverse=True)[:3]

    lines = [
        f"  # PAPER BET: {proposal.screen_param}",
        f"  #   Current: {PARAM_MAP.get(proposal.screen_param, {}).get('current_value', 'N/A')} → Suggested: {proposal.suggested_value}",
        f"  #   Confidence: {proposal.avg_confidence:.2f} | Sources:",
    ]

    paper_map = {p["id"]: p for p in paper_db.get("papers", [])}
    for src in top_sources:
        paper_info = paper_map.get(src["paper_id"], {})
        title = paper_info.get("title", src["paper_id"])[:50]
        lines.append(f"  #     - {src['paper_id']} (conf={src['confidence']:.2f}): {title}")

    return "\n".join(lines)


def apply_proposals_to_screen(
    proposals: list[ParamProposal],
    dry_run: bool = False,
    apply_all: bool = False,
) -> str:
    """Apply accepted proposals to screen.py as comments."""
    content = get_current_screen_py()

    # Add header if not present
    header_marker = "# === LITERATURE-BACKED PAPER BETS ==="
    if header_marker not in content:
        # Find the SCREENING HYPERPARAMETERS section and add after it
        section_end = "W_COMPLIANCE = 0.05"  # last weight line
        idx = content.find(section_end)
        if idx >= 0:
            insert_pos = idx + len(section_end) + 1
            # Find next blank line or comment
            chunk = content[insert_pos:insert_pos+200]
            next_blank = insert_pos + len(chunk) - len(chunk.lstrip())
        else:
            next_blank = content.find("\n# Lookback windows", 0)
            if next_blank < 0:
                next_blank = content.find("\n# Thresholds", 0)
            insert_pos = next_blank if next_blank > 0 else len(content)

        bet_header = (
            f"\n\n{header_marker}\n"
            "# Auto-generated by literature/update_framework.py\n"
            "# These represent aggregate param suggestions from academic literature.\n"
            "# Format: # PAPER BET: PARAM_NAME = suggested_value  (conf=X.XX, sources: paper1, paper2...)\n"
        )
        content = content[:insert_pos] + bet_header + content[insert_pos:]

    # Now add individual paper bet comments after each relevant param
    paper_db = load_paper_db()
    for proposal in proposals:
        if proposal.avg_confidence < 0.65:  # skip low-confidence
            continue

        param_name = proposal.screen_param
        # Find the line in screen.py where this param is defined
        pattern = rf"^({param_name}\s*=.*)$"
        match = re.search(pattern, content, re.MULTILINE)

        if match:
            line = match.group(1)
            bet_comment = generate_paper_bet_comment(proposal, paper_db)
            # Indent bet_comment to align with code
            bet_lines = bet_comment.split("\n")
            aligned = "\n".join(f"  {l}" if not l.startswith("  #") else l for l in bet_lines)

            # Insert after the param line
            line_end = match.end()
            content = content[:line_end] + "\n" + aligned + "\n" + content[line_end:]

    if dry_run:
        print("=== DRY RUN: Would apply these paper bets ===")
        for p in proposals:
            if p.avg_confidence >= 0.65:
                print(f"  {p}")
        print("\n=== screen.py would be updated as follows ===")
        print(content[content.find(header_marker):content.find(header_marker)+2000])
        return content
    elif apply_all:
        with open(SCREEN_PY_PATH, "w") as f:
            f.write(content)
        print(f"Updated {SCREEN_PY_PATH} with paper bet comments.")
    else:
        print("Run with --apply-best to write changes, or --dry-run to preview.")

    return content


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Literature-backed param update framework")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    parser.add_argument("--apply-best", action="store_true", help="Apply high-confidence proposals to screen.py")
    parser.add_argument("--min-confidence", type=float, default=0.0, help="Filter proposals below this confidence")
    parser.add_argument("--top-n", type=int, default=10, help="Show top-N proposals")
    args = parser.parse_args()

    print("Loading extracted metrics...")
    metrics = load_extracted_metrics()
    paper_db = load_paper_db()

    print(f"Loaded {len(metrics.get('papers', []))} papers with extractions")

    # Aggregate and build proposals
    aggregated = aggregate_param_suggestions(metrics)
    print(f"Found {len(aggregated)} unique literature parameters with suggestions")

    proposals = build_proposals(aggregated)
    ranked = rank_proposals(proposals)
    ranked = [p for p in ranked if p.avg_confidence >= args.min_confidence]

    print(f"\n{'='*70}")
    print(f"PARAMETER PROPOSALS (ranked by confidence)")
    print(f"{'='*70}")
    for i, p in enumerate(ranked[:args.top_n], 1):
        current = PARAM_MAP.get(p.screen_param, {}).get("current_value", "N/A")
        delta = f"→ {p.suggested_value}" if current != "N/A" else ""
        src_list = ", ".join(s["paper_id"] for s in p.sources)
        print(f"\n{i:2d}. {p.screen_param}")
        print(f"     Current: {current} {delta}")
        print(f"     Confidence: {p.avg_confidence:.2f} | Sources ({p.num_sources}): {src_list}")

    # Apply or dry-run
    if args.dry_run:
        apply_proposals_to_screen(ranked, dry_run=True)
    elif args.apply_best:
        apply_proposals_to_screen(ranked, apply_all=True)
    else:
        print(f"\n{'='*70}")
        print("Run with --dry-run to preview, --apply-best to write paper bet comments to screen.py")


if __name__ == "__main__":
    main()
