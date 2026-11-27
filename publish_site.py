"""Macro Scorer(TM) by Vetrivj - copy the built dashboard to the web root (GitHub Pages serves this repo's root).

    python publish_site.py

page/index.html  -> index.html  (local-only ../out/data.js tag removed, noindex added)
out/data.js, out/state.json, out/history.json -> repo root
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent

html = (ROOT / "page" / "index.html").read_text(encoding="utf-8")
html = re.sub(r'<script src="\.\./out/data\.js"></script>\r?\n?', "", html)
if 'name="robots"' not in html:
    html = html.replace('<meta name="author"', '<meta name="robots" content="noindex,nofollow">\n<meta name="author"', 1)
(ROOT / "index.html").write_text(html, encoding="utf-8", newline="\n")
for f in ("data.js", "state.json", "history.json"):
    shutil.copyfile(ROOT / "out" / f, ROOT / f)
(ROOT / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8", newline="\n")
(ROOT / ".nojekyll").touch()
print("site: copied page and data to the web root")
