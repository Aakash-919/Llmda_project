"""
Download and cache *The Adventures of Sherlock Holmes* from Project Gutenberg.
Falls back gracefully if the file already exists.
"""
import os
import requests
from pathlib import Path


URL = "https://www.gutenberg.org/files/1661/1661-0.txt"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_PATH = DATA_DIR / "sherlock_raw.txt"
CLEAN_PATH = DATA_DIR / "sherlock_clean.txt"


def clean_text(txt: str) -> str:
# Basic cleanup: normalize whitespace and quotes, strip header/footer.
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK THE ADVENTURES OF SHERLOCK HOLMES ***"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK THE ADVENTURES OF SHERLOCK HOLMES ***"
    lo = txt
    if start_marker.lower() in lo.lower():
        idx = lo.lower().index(start_marker.lower())
        lo = lo[idx + len(start_marker):]
    if end_marker.lower() in lo.lower():
        idx = lo.lower().index(end_marker.lower())
        lo = lo[:idx]
    lo = lo.replace("\r\n", "\n")
    lo = lo.replace("“", "\"").replace("”", "\"").replace("’", "'").replace("–", "-")
    lo = "\n".join(line.strip() for line in lo.splitlines())
    return lo.strip()


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists() and CLEAN_PATH.exists():
        print(f"[ok] Using cached files under {DATA_DIR}")
        return
    print(f"[dl] Downloading from {URL}")
    resp = requests.get(URL, timeout=30)
    resp.raise_for_status()
    RAW_PATH.write_text(resp.text, encoding="utf-8")
    CLEAN_PATH.write_text(clean_text(resp.text), encoding="utf-8")
print(f"[ok] Saved: {RAW_PATH.name}, {CLEAN_PATH.name}")


if __name__ == "__main__":
    main()