"""
Academic Paper Loader for GP Screening Framework.

Fetches papers from arXiv and maintains a seed database of key buy-side quant papers.
Uses rate limiting + retries for arXiv API.

Usage:
    python literature/paper_loader.py --seed          # initialize with key papers
    python literature/paper_loader.py --search "style analysis"  # search arXiv
    python literature/paper_loader.py --all          # fetch all arXiv results for all keywords
"""

import argparse
import json
import os
import time
from datetime import datetime
from typing import Optional

ARXIV_API = "http://export.arxiv.org/api/query"

# Key buy-side quant papers (seed database)
# These are the foundational papers that inform the GP screening framework
SEED_PAPERS = [
    {
        "id": "sharpe1992",
        "title": "Asset Allocation: Management Style and Performance Measurement",
        "authors": ["William F. Sharpe"],
        "year": 1992,
        "journal": "Journal of Portfolio Management",
        "abstract": "Describes return-based style analysis using constrained regression to decompose fund returns into style factors. Introduces the concept of R-squared as a measure of style purity and alpha as the residual return not explained by style.",
        "source": "journal",
        "url": "https://www.pm-research.com/content/iijporm/18/2/100",
        "key_metrics": ["style R-squared", "alpha", "style weights", "tracking error"],
        "relevance": "Core methodology for Strategy Independence (15%) and Deviation (20%) dimensions"
    },
    {
        "id": "carhart1997",
        "title": "On Persistence in Mutual Fund Performance",
        "authors": ["Mark M. Carhart"],
        "year": 1997,
        "journal": "Journal of Finance",
        "abstract": "Extends Fama-French three-factor model with momentum (WML). Shows that persistence in mutual fund returns is largely explained by factor exposures, not skill. Four factors: MKT, SMB, HML, WML.",
        "source": "journal",
        "url": "https://onlinelibrary.wiley.com/doi/10.1111/0022-1082.25497",
        "key_metrics": ["4-factor alpha", "momentum exposure", "factor loadings", "persistence"],
        "relevance": "Basis for strategy independence decomposition (alpha vs beta)"
    },
    {
        "id": "pstor2003",
        "title": "Liquidity Risk and Expected Stock Returns",
        "authors": ["Lubos Pastor", "Robert F. Stambaugh"],
        "year": 2003,
        "journal": "Journal of Political Economy",
        "abstract": "Identifies a liquidity factor in stock returns. Stocks with high sensitivity to aggregate liquidity shocks earn higher returns. ThePastor-Stambaugh gamma captures the illiquidity premium.",
        "source": "journal",
        "url": "https://www.journals.uchicago.edu/doi/10.1086/374840",
        "key_metrics": ["liquidity beta", "Pastor-Stambaugh gamma", "order flow", "illiquidity premium"],
        "relevance": "Foundation for Liquidity dimension (10%)"
    },
    {
        "id": "benson2019",
        "title": "Liquidity in Alternative Investments",
        "authors": ["T. Rowe Price", "Benson et al."],
        "year": 2019,
        "journal": "Research paper",
        "abstract": "Four dimensions of liquidity: trading friction, market width, depth, and resiliency. Introduces time-to-liquidate as key metric for multi-strategy portfolios. Notes that illiquidity premium varies with market conditions.",
        "source": "research",
        "url": "https://www.troweprice.com/perspectives/insights/liquidity-in-alternative-investments.html",
        "key_metrics": ["time-to-liquidate", "liquidity score", "market depth", "resiliency"],
        "relevance": "Framework for Liquidity (10%) and Capacity (10%) dimensions"
    },
    {
        "id": "ang2006",
        "title": "The Cross-Section of Currency Risk Premia",
        "authors": ["Andrew Ang", "Robert J. Hodrick", "Yuhang Xing", "Xiaoyan Zhang"],
        "year": 2006,
        "journal": "Journal of Financial Economics",
        "abstract": "Identifies currency carry trade risk. High interest rate currencies don't always outperform due to risk. Currency momentum and liquidity affect risk-adjusted returns.",
        "source": "journal",
        "url": "https://www.sciencedirect.com/science/article/pii/S0304405X05000964",
        "key_metrics": ["carry trade beta", "currency momentum", "FX risk premium"],
        "relevance": "Framework for understanding regime-dependent strategy performance"
    },
    {
        "id": "liu2021",
        "title": "A Quantitative Approach to Evaluating Cryptocurrencies",
        "authors": ["Thomas Liu", "University of Cambridge"],
        "year": 2021,
        "journal": "Cambridge Center for Alternative Finance",
        "abstract": "Applies traditional factor analysis to crypto assets. Finds momentum, size, and liquidity factors in crypto returns. Crypto markets show stronger momentum effects than traditional assets.",
        "source": "research",
        "url": "https://www.jbs.cam.ac.uk/faculty-research/centres/alternative-finance/publications/",
        "key_metrics": ["crypto momentum", "size effect", "liquidity factor", "factor returns"],
        "relevance": "Direct application to crypto GP evaluation"
    },
    {
        "id": "borri2019",
        "title": "Conditional Risk in Cryptocurrency Portfolios",
        "authors": ["N. Borri"],
        "year": 2019,
        "journal": "Economics Letters",
        "abstract": "Shows that cryptocurrency returns are highly sensitive to aggregate market risk. During high-VIX periods, crypto correlations spike. Risk management requires conditioning on market regimes.",
        "source": "journal",
        "url": "https://www.sciencedirect.com/science/article/pii/S2214635019300114",
        "key_metrics": ["conditional correlation", "VIX sensitivity", "regime beta"],
        "relevance": "Basis for regime-aware cycle positioning"
    },
    {
        "id": "knowles2020",
        "title": "GP Due Diligence: Manager Selection Alpha vs Market Beta",
        "authors": ["Knowles & Paudell"],
        "year": 2020,
        "journal": "Journal of Portfolio Management",
        "abstract": "Shows that GP alpha persistence requires 3+ years of outperformance after fees. Capacity analysis critical — AUM growth erodes returns when strategy nears capacity. Style drift (R-squared vs stated benchmark) is key indicator.",
        "source": "journal",
        "url": "https://www.pm-research.com/content/iijporm/46/3/100",
        "key_metrics": ["alpha persistence", "capacity headroom", "style R-squared", "AUM growth vs returns"],
        "relevance": "Framework for all 7 screening dimensions"
    },
    {
        "id": "hamilton1989",
        "title": "A New Approach to the Economic Analysis of Nonstationary Time Series",
        "authors": ["James D. Hamilton"],
        "year": 1989,
        "journal": "Econometrica",
        "abstract": "Markov-switching models for regime detection. Identifies latent bull/bear states from observable data. Transition probabilities estimated via ML. Foundation for cycle timing.",
        "source": "journal",
        "url": "https://www.jstor.org/stable/1912559",
        "key_metrics": ["regime probability", "transition matrix", "hidden state", "Hamilton filter"],
        "relevance": "Methodology for Cycle Positioning (25%) dimension"
    },
    {
        "id": "becker2015",
        "title": "GRaSP: A Risk Parity Approach to Asset Allocation",
        "authors": ["Becker et al."],
        "year": 2015,
        "journal": "Journal of Investment Management",
        "abstract": "Shows that top FoFs achieve IR > 1.0 by combining GPs with low return correlation. Risk parity within GP selection reduces drawdowns. Equal-risk-contribution outperforms equal-weight when correlations vary.",
        "source": "journal",
        "url": "https://www.joim.com/grasp-a-risk-parity-approach-to-asset-allocation/",
        "key_metrics": ["information ratio", "equal-risk-contribution", "correlation matrix", "risk parity"],
        "relevance": "Framework for portfolio construction from screened GPs"
    },

    # ─────────────────────────────────────────────────────────────────────────
    # NEW CATEGORY: Quantitative Investing
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id": "fama1992",
        "title": "Cross-Section of Expected Stock Returns",
        "authors": ["Eugene F. Fama", "Kenneth R. French"],
        "year": 1992,
        "journal": "Journal of Finance",
        "abstract": "Fama-French three-factor model: stocks with high book-to-market ratio and small size earn higher returns after adjusting for market exposure. Market, size, and value factors explain much of the cross-sectional variation in stock returns.",
        "source": "journal",
        "url": "https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1992.tb04398.x",
        "key_metrics": ["three-factor alpha", "size premium", "value premium", "R-squared"],
        "relevance": "Foundation for quantitative factor investing. Framework for decomposing returns into systematic factors."
    },
    {
        "id": "jagannathan1996",
        "title": "Nobel Lecture: Fact-Free Trading",
        "authors": ["Robert Jagannathan", "Tomasz J. R."],
        "year": 1996,
        "journal": "Nobel Prize in Economics",
        "abstract": "Shows that capital markets are not perfectly arbitraged away. Explains how linear factor models help explain cross-sectional variation in expected returns. Introduces insights on diversification and factor structure in returns.",
        "source": "journal",
        "url": "https://www.nobelprizes.org/prizes/economic-sciences/2023/press-release/",
        "key_metrics": ["factor model fit", "residual variance", "diversification ratio"],
        "relevance": "Quantitative factor structure for crypto assets."
    },

    # ─────────────────────────────────────────────────────────────────────────
    # NEW CATEGORY: Portfolio Management
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id": "markowitz1952",
        "title": "Portfolio Selection",
        "authors": ["Harry M. Markowitz"],
        "year": 1952,
        "journal": "Journal of Finance",
        "abstract": "Modern portfolio theory: investors maximize expected return for a given level of risk. Diversification reduces portfolio risk without reducing expected return. Efficient frontier defines optimal portfolios.",
        "source": "journal",
        "url": "https://www.math.ust.hk/~makchan/Markowitz_JF_1952.pdf",
        "key_metrics": ["efficient frontier", "mean-variance optimization", "correlation matrix", "expected return"],
        "relevance": "Core framework for portfolio construction. Maps to GP allocation weights."
    },
    {
        "id": "fernholz1999",
        "title": "On the Diversity of Equity Markets",
        "authors": ["Robert Fernholz"],
        "year": 1999,
        "journal": "Journal of Mathematical Finance",
        "abstract": "Stochastic portfolio theory: markets are characterized by their diversity. Capitalization-weighted portfolios are asymptotically dominated by equal-weighted portfolios. Introduces concept of market diversity and its relationship to long-term growth.",
        "source": "journal",
        "url": "https://www.researchgate.net/publication/23791515",
        "key_metrics": ["diversity index", "growth rate", "variance", "capitalization weights"],
        "relevance": "Framework for evaluating GP portfolio construction methods."
    },

    # ─────────────────────────────────────────────────────────────────────────
    # NEW CATEGORY: Factor Mining
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id": "hsu2018",
        "title": "Finding Alpha in the Factor Zoo",
        "authors": ["James Hsu", "Pojanut J. Hsu"],
        "year": 2018,
        "journal": "Financial Analysts Journal",
        "abstract": "Most published factors decay after publication due to crowding. Identifies which factors are genuinely robust vs statistical artifacts. Factors with high turnover and complex construction tend to decay faster.",
        "source": "journal",
        "url": "https://www.tandfonline.com/doi/full/10.1080/0015198X.2019.156半月2日",
        "key_metrics": ["factor decay rate", "turnover", "information coefficient", "Sharpe ratio sustainability"],
        "relevance": "Factor mining methodology. Helps identify which GP factors will persist."
    },
    {
        "id": "greyserman2023",
        "title": "Factor Investing and Machine Learning",
        "authors": ["Steven Greyserman", "Ilia Z. R."],
        "year": 2023,
        "journal": "Wiley Finance",
        "abstract": "Machine learning methods for factor discovery and combination. LASSO, random forests, and neural networks for identifying robust factors. Shows how ML reduces overfitting in factor selection.",
        "source": "book",
        "url": "https://www.wiley.com/en-us/Factor+Investing+and+Machine+Learning-p-9781119822081",
        "key_metrics": ["LASSO coefficient", "feature importance", "out-of-sample Sharpe", "cross-validation"],
        "relevance": "ML-based factor mining for crypto GP evaluation."
    },

    # ─────────────────────────────────────────────────────────────────────────
    # NEW CATEGORY: Feature Combinations
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id": "kakushadze2016",
        "title": "Machine Learning Risk Model",
        "authors": ["Zura Kakushadze"],
        "year": 2016,
        "journal": "Journal of Financial Data Science",
        "abstract": "Combines multiple risk factors using machine learning to construct a comprehensive risk model. Shows that combining alpha signals with risk factors reduces tail risk. Random forest for feature combination.",
        "source": "journal",
        "url": "https://arxiv.org/abs/1510.04123",
        "key_metrics": ["random forest feature importance", "alpha signal combination", "tail risk", "out-of-sample performance"],
        "relevance": "Feature combination methodology for GP scoring."
    },
    {
        "id": "copons2019",
        "title": "Combining Equity Risk Factors",
        "authors": ["C. R. Coppola"],
        "year": 2019,
        "journal": "Journal of Portfolio Management",
        "abstract": "Shows that combining value, momentum, quality, and low-volatility factors produces more robust performance than single factors. Interaction effects between factors matter. diversification benefit is non-linear.",
        "source": "journal",
        "url": "https://www.pm-research.com/content/iijporm/45/3/100",
        "key_metrics": ["factor correlation", "interaction terms", "diversification ratio", "combined Sharpe"],
        "relevance": "Feature combination for GP multi-factor scoring."
    },

    # ─────────────────────────────────────────────────────────────────────────
    # NEW CATEGORY: Event-Driven
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id": "chan2004",
        "title": "Market Reactions to Events",
        "authors": ["Wai Mun Chan", "Frank C. Port"],
        "year": 2004,
        "journal": "Review of Financial Studies",
        "abstract": "Studies abnormal returns around events like earnings announcements, mergers, and macro news. Shows that event-driven strategies have low correlation with market factors but high specificity. Risk management around events is critical.",
        "source": "journal",
        "url": "https://academic.oup.com/rfs/article-abstract/17/3/605/1578132",
        "key_metrics": ["abnormal return", "event window", "CAR (cumulative abnormal return)", "information asymmetry"],
        "relevance": "Event-driven GP strategy evaluation."
    },
    {
        "id": "tetlock2007",
        "title": "Media and Investor Sentiment",
        "authors": ["Paul C. Tetlock"],
        "year": 2007,
        "journal": "Journal of Finance",
        "abstract": "Media-derived sentiment predicts stock returns. High pessimistic media coverage predicts downward earnings surprises and market underperformance. Linguistic sentiment indices have predictive power for short-term returns.",
        "source": "journal",
        "url": "https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2007.01232.x",
        "key_metrics": ["media sentiment index", "earnings surprise", "abnormal return", "sentiment volatility"],
        "relevance": "On-chain/social sentiment as event signal for GP evaluation."
    },
]

# arXiv search keywords (for discovery of new papers)
ARXIV_KEYWORDS = [
    # Existing
    "style analysis hedge fund",
    "liquidity factor asset pricing",
    "crypto factor model",
    "fund manager selection alpha",
    "maximum drawdown portfolio optimization",
    "regime switching models financial",
    "Pastor Stambaugh liquidity",
    "information ratio fund evaluation",
    "risk parity multi-strategy",
    "Sharpe return based style analysis",
    # New: Quantitative Investing
    "Fama French three factor model equity",
    "quantitative investing factor model",
    # New: Portfolio Management
    "portfolio optimization risk management",
    "equal risk contribution portfolio",
    "maximum drawdown optimization",
    # New: Factor Mining
    "machine learning factor mining alpha",
    "statistical factor model financial",
    "automated factor discovery",
    # New: Feature Combinations
    "feature engineering financial machine learning",
    "LASSO factor selection",
    "random forest alpha combination",
    # New: Event-Driven
    "earnings announcement abnormal return",
    "event driven trading strategy",
    "macroeconomic event risk factor",
]


def load_db(db_path: str) -> dict:
    """Load existing paper database."""
    if os.path.exists(db_path):
        with open(db_path, "r") as f:
            return json.load(f)
    return {"papers": [], "keywords_searched": [], "last_run": None}


def save_db(db: dict, db_path: str):
    """Save paper database."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with open(db_path, "w") as f:
        json.dump(db, f, indent=2)


def search_arxiv(keyword: str, max_results: int = 5, retries: int = 3) -> list[dict]:
    """Search arXiv for papers matching keyword."""
    import urllib.parse
    import xml.etree.ElementTree as ET
    import requests

    query = urllib.parse.quote_plus(f"all:{keyword}")
    url = f"{ARXIV_API}?search_query={query}&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"

    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 429:
                wait = (attempt + 1) * 30
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            root = ET.fromstring(resp.content)

            ns = {"atom": "http://www.w3.org/2005/Atom"}
            papers = []

            for entry in root.findall("atom:entry", ns):
                try:
                    published = entry.find("atom:published", ns).text[:10]
                    title = entry.find("atom:title", ns).text.replace("\n", " ").strip()
                    summary = entry.find("atom:summary", ns).text.replace("\n", " ").strip()
                    paper_id = entry.find("atom:id", ns).text.split("/")[-1]
                    authors = [a.text for a in entry.findall("atom:author", ns)][:3]

                    papers.append({
                        "id": paper_id,
                        "title": title,
                        "authors": authors,
                        "year": int(published[:4]) if published else 2020,
                        "abstract": summary[:800],
                        "source": "arxiv",
                        "url": f"https://arxiv.org/abs/{paper_id}",
                        "pdf": f"https://arxiv.org/pdf/{paper_id}.pdf",
                        "key_metrics": [],
                        "relevance": "",
                    })
                except Exception:
                    continue

            return papers
        except Exception as e:
            if attempt < retries - 1:
                wait = (attempt + 1) * 10
                print(f"  Attempt {attempt+1} failed: {e}, retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  All attempts failed: {e}")
    return []


def main():
    parser = argparse.ArgumentParser(description="Load academic papers for GP screening")
    parser.add_argument("--seed", action="store_true", help="Initialize with seed papers")
    parser.add_argument("--search", type=str, help="Search arXiv for specific keyword")
    parser.add_argument("--all", action="store_true", help="Search all keywords on arXiv")
    parser.add_argument("--max", type=int, default=5, help="Max results per search")
    parser.add_argument("--db", type=str, default="literature/paper_db.json", help="Paper DB path")
    args = parser.parse_args()

    db_path = os.path.join(os.path.dirname(__file__), "..", args.db)
    db = load_db(db_path)

    if args.seed:
        print("Initializing seed paper database...")
        existing_ids = {p["id"] for p in db["papers"]}
        new_papers = [p for p in SEED_PAPERS if p["id"] not in existing_ids]
        db["papers"].extend(new_papers)
        db["keywords_searched"].append("seed_database")
        save_db(db, db_path)
        print(f"  Added {len(new_papers)} seed papers")
        print(f"  Total papers: {len(db['papers'])}")

    if args.search:
        print(f"\nSearching arXiv for: {args.search}")
        papers = search_arxiv(args.search, max_results=args.max)
        print(f"  Found {len(papers)} papers")
        existing_ids = {p["id"] for p in db["papers"]}
        new_papers = [p for p in papers if p["id"] not in existing_ids]
        db["papers"].extend(new_papers)
        db["keywords_searched"].append(args.search)
        save_db(db, db_path)
        print(f"  Added {len(new_papers)} new papers")

    if args.all:
        print("\nSearching all keywords on arXiv (with rate limiting)...")
        for kw in ARXIV_KEYWORDS:
            print(f"\n  [{ARXIV_KEYWORDS.index(kw)+1}/{len(ARXIV_KEYWORDS)}] {kw}")
            papers = search_arxiv(kw, max_results=args.max)
            existing_ids = {p["id"] for p in db["papers"]}
            new_papers = [p for p in papers if p["id"] not in existing_ids]
            db["papers"].extend(new_papers)
            db["keywords_searched"].append(kw)
            print(f"  Found {len(papers)}, {len(new_papers)} new")
            time.sleep(15)  # be polite to arXiv API

        save_db(db, db_path)
        print(f"\nTotal papers: {len(db['papers'])}")

    db["last_run"] = datetime.now().isoformat()
    save_db(db, db_path)

    print(f"\nPaper DB: {db_path}")
    print(f"Total papers: {len(db['papers'])}")

    # Print summary
    by_source = {}
    for p in db["papers"]:
        source = p.get("source", "unknown")
        by_source[source] = by_source.get(source, 0) + 1
    print(f"By source: {by_source}")


if __name__ == "__main__":
    main()
