# FactoMeter

**The automated fact-checker for vernacular news.** Enter a news statement in a regional language and get a verdict, a credibility score, an explanation and a corrected statement where the evidence supports one.

## Features
- Accepts Indian regional languages and English
- Searches Wikipedia, and optionally Google Fact Check Tools, for evidence
- Uses an NVIDIA-hosted AI model to judge the claim against that evidence
- Shows the pages it consulted
- Dark, simple interface
- Basic spam protection and temporary caching

## Tech stack
| Part | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, FastAPI |
| Database | SQLite (temporary cache) |
| AI | NVIDIA API (default: `nvidia/nemotron-3.5-lightning-30b-a3b`) |
| Hosting | Vercel |

## How it works
1. The user enters a statement.
2. The text is cleaned and its language is detected from the script.
3. Related pages and fact checks are retrieved.
4. The AI compares the claim with them.
5. The app shows the verdict: **True**, **False**, **Misleading** or **Unverified**.

## Project structure
```
facto/
├── app.py              # Backend and API
├── train.py            # Optional ML training
├── requirements.txt
├── .gitignore
└── public/             # Frontend, logo, privacy page, SEO files
```

## Run locally (Windows)
```
py -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -m uvicorn app:app --reload --port 8080
```



## Limitations
- Results can be wrong. Always check important claims with trusted sources.
- Wikipedia may not cover recent or local news.
- The cache is temporary and the spam limit is basic.
- The optional `train.py` model judges writing style, not truth.

## Privacy
Submitted statements are sent to third-party services for analysis. Do not enter personal information.
