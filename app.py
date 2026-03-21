from flask import Flask, request, jsonify, render_template
import sqlite3
import re
import json
import datetime
import hashlib
import random
import math
from urllib.request import urlopen, Request
from urllib.error import URLError
from urllib.parse import quote_plus
from html.parser import HTMLParser

app = Flask(__name__)
DB_PATH = "database/factcheck.db"

# ─── NLP helpers (pure-stdlib, no spaCy/NLTK needed) ──────────────────────────

STOP_WORDS = {
    "a","an","the","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","of","in","on","at","to",
    "for","with","by","from","up","about","into","through","during",
    "and","or","but","if","as","that","this","these","those","it",
    "its","we","he","she","they","you","i","me","him","her","them",
    "what","which","who","whom","whose","when","where","why","how",
    "not","no","nor","so","yet","both","either","neither","each",
    "few","more","most","other","some","such","than","then","also",
}

CLAIM_SIGNALS = [
    "says","claims","reports","announced","confirmed","denied","revealed",
    "stated","declared","alleged","insists","argues","believes","according",
]

HEDGE_WORDS = [
    "might","may","could","possibly","perhaps","allegedly","reportedly",
    "supposedly","apparently","seems","appears","likely","unlikely",
    "rumored","unverified","unconfirmed","speculated",
]

STRONG_CLAIM_WORDS = [
    "proves","confirmed","fact","true","false","debunked","verified",
    "official","government","study","research","data","statistics",
]

def preprocess_text(text: str) -> dict:
    """Tokenise, extract keywords, detect language hints, return stats."""
    text_clean = re.sub(r"[^\w\s]", " ", text.lower())
    tokens = [t for t in text_clean.split() if t and t not in STOP_WORDS and len(t) > 2]
    
    # Simple language detection: ratio of ASCII chars
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    language = "en" if ascii_ratio > 0.85 else "multilingual"
    
    hedges   = [w for w in HEDGE_WORDS       if w in text.lower()]
    signals  = [w for w in CLAIM_SIGNALS     if w in text.lower()]
    strong   = [w for w in STRONG_CLAIM_WORDS if w in text.lower()]
    
    return {
        "tokens":   tokens,
        "keywords": list(set(tokens))[:12],
        "language": language,
        "hedges":   hedges,
        "signals":  signals,
        "strong":   strong,
        "length":   len(tokens),
    }

def score_claim(nlp_result: dict, search_results: list) -> dict:
    """Heuristic credibility scoring (0–100)."""
    base = 50.0

    # Length penalty/bonus
    length = nlp_result["length"]
    if length < 4:   base -= 10
    elif length > 8: base += 5

    # Hedging lowers confidence that claim is definitively true/false
    base -= len(nlp_result["hedges"]) * 4

    # Strong authoritative words
    base += len(nlp_result["strong"]) * 3

    # Source corroboration
    trusted_hits = sum(1 for r in search_results if r.get("trusted", False))
    untrusted    = sum(1 for r in search_results if not r.get("trusted", False))
    base += trusted_hits * 8
    base -= untrusted   * 3

    # Snippet sentiment / keyword match
    keywords = set(nlp_result["keywords"])
    match_score = 0
    for r in search_results:
        snippet_words = set(re.sub(r"[^\w\s]", " ", r.get("snippet","").lower()).split())
        overlap = len(keywords & snippet_words)
        match_score += overlap
    base += min(match_score * 1.5, 15)

    # Clamp
    score = max(0, min(100, base))

    if score >= 70:
        verdict, color = "Likely Credible",   "#22c55e"
    elif score >= 45:
        verdict, color = "Unverified / Mixed", "#f59e0b"
    else:
        verdict, color = "Likely Misleading",  "#ef4444"

    confidence = abs(score - 50) / 50   # 0 → uncertain, 1 → very confident

    return {
        "score":      round(score, 1),
        "verdict":    verdict,
        "color":      color,
        "confidence": round(confidence * 100, 1),
    }

# ─── DB helpers ───────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS checks (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            claim       TEXT NOT NULL,
            score       REAL,
            verdict     TEXT,
            keywords    TEXT,
            language    TEXT,
            sources     TEXT,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS trusted_sources (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            domain  TEXT UNIQUE NOT NULL,
            weight  REAL DEFAULT 1.0
        )
    """)
    trusted = [
        ("reuters.com",       1.5),
        ("bbc.com",           1.5),
        ("apnews.com",        1.5),
        ("factcheck.org",     2.0),
        ("snopes.com",        2.0),
        ("politifact.com",    2.0),
        ("thehindu.com",      1.3),
        ("ndtv.com",          1.2),
        ("hindustantimes.com",1.2),
        ("indianexpress.com", 1.2),
        ("timesofindia.com",  1.1),
        ("altnews.in",        1.8),
        ("boomlive.in",       1.8),
        ("vishvasnews.com",   1.6),
        ("factly.in",         1.7),
        ("who.int",           1.8),
        ("pib.gov.in",        1.4),
    ]
    c.executemany(
        "INSERT OR IGNORE INTO trusted_sources (domain, weight) VALUES (?,?)",
        trusted
    )
    conn.commit()
    conn.close()

def get_trusted_domains():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT domain, weight FROM trusted_sources").fetchall()
    conn.close()
    return {row[0]: row[1] for row in rows}

def save_check(claim, score_data, nlp_result, sources):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO checks (claim, score, verdict, keywords, language, sources)
           VALUES (?,?,?,?,?,?)""",
        (
            claim,
            score_data["score"],
            score_data["verdict"],
            json.dumps(nlp_result["keywords"]),
            nlp_result["language"],
            json.dumps([s.get("url","") for s in sources[:5]]),
        )
    )
    conn.commit()
    conn.close()

# ─── Simple HTML stripper ─────────────────────────────────────────────────────

class _MLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self._out = []
    def handle_data(self, d):
        self._out.append(d)
    def get_text(self):
        return " ".join(self._out)

def strip_html(html: str) -> str:
    s = _MLStripper()
    s.feed(html)
    return s.get_text()

# ─── Web search (DuckDuckGo HTML scrape, no API key) ─────────────────────────

def search_web(query: str, num_results: int = 6) -> list:
    """Scrape DuckDuckGo HTML results for the query."""
    trusted_domains = get_trusted_domains()
    results = []
    try:
        encoded = quote_plus(query[:150])
        url = f"https://html.duckduckgo.com/html/?q={encoded}"
        req = Request(url, headers={"User-Agent": "Mozilla/5.0 (FactChecker/1.0)"})
        with urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="replace")

        # Extract result blocks: <div class="result__body">
        blocks = re.findall(
            r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
            r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
            html, re.DOTALL
        )
        for href, title_html, snippet_html in blocks[:num_results]:
            # DDG wraps with redirect; extract real URL
            m = re.search(r'uddg=([^&"]+)', href)
            real_url = m.group(1) if m else href
            real_url = re.sub(r"%([0-9A-Fa-f]{2})", lambda x: chr(int(x.group(1),16)), real_url)

            domain = re.sub(r"https?://(www\.)?", "", real_url).split("/")[0]
            title   = strip_html(title_html).strip()
            snippet = strip_html(snippet_html).strip()

            is_trusted = any(td in domain for td in trusted_domains)
            weight     = next((w for td, w in trusted_domains.items() if td in domain), 0.5)

            results.append({
                "title":   title   or domain,
                "url":     real_url,
                "snippet": snippet,
                "domain":  domain,
                "trusted": is_trusted,
                "weight":  weight,
            })
    except Exception as e:
        app.logger.warning(f"Search error: {e}")
    return results

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/check", methods=["POST"])
def check_claim():
    data  = request.get_json(silent=True) or {}
    claim = (data.get("claim") or "").strip()
    if not claim:
        return jsonify({"error": "No claim provided"}), 400
    if len(claim) > 1000:
        return jsonify({"error": "Claim too long (max 1000 chars)"}), 400

    nlp       = preprocess_text(claim)
    query     = " ".join(nlp["keywords"][:6]) + " fact check"
    sources   = search_web(query)
    scoring   = score_claim(nlp, sources)

    save_check(claim, scoring, nlp, sources)

    return jsonify({
        "claim":    claim,
        "score":    scoring["score"],
        "verdict":  scoring["verdict"],
        "color":    scoring["color"],
        "confidence": scoring["confidence"],
        "language": nlp["language"],
        "keywords": nlp["keywords"],
        "hedges":   nlp["hedges"],
        "strong_words": nlp["strong"],
        "sources":  sources[:6],
        "analysis": {
            "source_count":   len(sources),
            "trusted_count":  sum(1 for s in sources if s["trusted"]),
            "hedge_penalty":  len(nlp["hedges"]) * 4,
            "source_bonus":   sum(1 for s in sources if s["trusted"]) * 8,
        }
    })

@app.route("/api/history")
def history():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT claim, score, verdict, language, created_at FROM checks ORDER BY id DESC LIMIT 20"
    ).fetchall()
    conn.close()
    return jsonify([
        {"claim": r[0], "score": r[1], "verdict": r[2],
         "language": r[3], "created_at": r[4]}
        for r in rows
    ])

@app.route("/api/stats")
def stats():
    conn = sqlite3.connect(DB_PATH)
    total    = conn.execute("SELECT COUNT(*) FROM checks").fetchone()[0]
    credible = conn.execute("SELECT COUNT(*) FROM checks WHERE score >= 70").fetchone()[0]
    mixed    = conn.execute("SELECT COUNT(*) FROM checks WHERE score >= 45 AND score < 70").fetchone()[0]
    mislead  = conn.execute("SELECT COUNT(*) FROM checks WHERE score < 45").fetchone()[0]
    conn.close()
    return jsonify({
        "total": total,
        "credible": credible,
        "mixed": mixed,
        "misleading": mislead,
    })

if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)
