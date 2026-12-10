"""Build docs/index.html from docs/post.md, docs/template.html and docs/figures/*.svg.

Run from the repo root:
    uv run --no-project --with markdown python docs/build.py
(--no-project keeps uv from syncing the repo's own heavy dependencies; markdown is the only one needed.)

post.md conventions:
- The first "# " line is the page title; the first paragraph after it becomes the lede.
- A line "{{figure:NAME}}" inlines docs/figures/NAME.svg as <figure class="wide">. If the next
  non-blank line is an italic paragraph (*...*), it becomes the <figcaption>, labelled "Figure N".
- "{{repo_url}}" becomes the GitHub URL (a bare one becomes a link reading github.com/...).
"""
import html
import re
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
REPO_URL = "https://github.com/AnshuBhadiyadra/omni-embed-nemotron-efficient-inference"
DATE, MONTH = "10 December 2026", "December 2026"

FIG_RE = re.compile(r"^\{\{figure:([\w-]+)\}\}\s*$")
CAPTION_RE = re.compile(r"^\*(?!\*)(.+?)(?<!\*)\*\s*$")


def typo(text: str) -> str:
    """Typographic times and minus in prose only (never inside pre, code, svg, script or style)."""
    parts = re.split(r"(<[^>]+>)", text)
    depth = 0
    for k, part in enumerate(parts):
        if part.startswith("<"):
            if m := re.match(r"<(/?)(pre|code|svg|script|style)\b", part, re.I):
                depth += -1 if m.group(1) else 1
            continue
        if depth == 0:
            part = re.sub(r"(?<=\d)x\b", "\u00d7", part)  # 4.01x -> 4.01×
            part = re.sub(r"(?<![\w.\-])-(?=\d)", "\u2212", part)  # -0.0124 -> −0.0124
            parts[k] = part
    return "".join(parts)


def inline_md(text: str) -> str:
    out = typo(markdown.markdown(text, extensions=["smarty"]))
    return re.sub(r"^<p>(.*)</p>$", r"\1", out.strip(), flags=re.S)


def load_svg(name: str) -> str:
    svg = (DOCS / "figures" / f"{name}.svg").read_text(encoding="utf-8")
    svg = re.sub(r"<\?xml[^>]*\?>|<!DOCTYPE[^>]*>", "", svg).strip()
    # Let CSS size the figure: drop fixed width/height on the root element only (viewBox stays).
    svg = re.sub(r"^<svg\b[^>]*>", lambda m: re.sub(r'\s(width|height)="[^"]*"', "", m.group(0)), svg, count=1)
    # Namespace ids so several inlined SVGs cannot collide.
    for old in set(re.findall(r'\bid="([^"]+)"', svg)):
        new = f"{name}-{old}"
        svg = svg.replace(f'id="{old}"', f'id="{new}"').replace(f"url(#{old})", f"url(#{new})")
        svg = svg.replace(f'href="#{old}"', f'href="#{new}"')
    return svg


def main() -> None:
    lines = (DOCS / "post.md").read_text(encoding="utf-8").splitlines()

    title, out, figures = "", [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not title and line.startswith("# "):
            title = line[2:].strip()
        elif m := FIG_RE.match(line):
            caption = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and (c := CAPTION_RE.match(lines[j].strip())):
                caption, i = inline_md(c.group(1)), j
            n = len(figures) + 1
            label = f'<span class="fig-label">Figure {n}</span>'
            figures.append(
                f'<figure class="wide" id="figure-{n}">\n{load_svg(m.group(1))}\n'
                f"<figcaption>{label}{caption}</figcaption>\n</figure>"
            )
            out += ["", f"FIGUREPLACEHOLDER{n - 1}", ""]
        else:
            out.append(line)
        i += 1

    text = "\n".join(out)
    text = re.sub(r"(?<=\]\()\{\{repo_url\}\}", REPO_URL, text)  # inside [text](...)
    text = text.replace("{{repo_url}}", f"[{REPO_URL.removeprefix('https://')}]({REPO_URL})")

    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "footnotes", "sane_lists", "smarty"])
    body = typo(md.convert(text))
    for n, fig in enumerate(figures):
        body = body.replace(f"<p>FIGUREPLACEHOLDER{n}</p>", fig)
    body = re.sub(r"<table>", '<div class="wide table-wrap"><table>', body).replace("</table>", "</table></div>")
    body = body.replace("<p>", '<p class="lede">', 1)

    lede = re.search(r'<p class="lede">(.*?)</p>', body, re.S)
    desc = re.sub(r"<[^>]+>", "", lede.group(1)) if lede else title
    desc = html.escape(html.unescape(desc)[:200].rsplit(" ", 1)[0] + "...", quote=True)

    toc = "\n".join(
        f'<li><a href="#{t["id"]}"><span class="n">{k}</span><span class="leader"></span>'
        f'<span class="t">{t["name"]}</span></a></li>'
        for k, t in enumerate(
            [t for top in md.toc_tokens for t in ([top] if top["level"] == 2 else top["children"]) if t["level"] == 2],
            start=1,
        )
    )
    page = (DOCS / "template.html").read_text(encoding="utf-8")
    for key, val in {
        "title": html.escape(typo(title)),
        "description": desc,
        "date": DATE,
        "month": MONTH,
        "repo_url": REPO_URL,
        "toc": f"<ol>\n{toc}\n</ol>",
        "body": body,
    }.items():
        page = page.replace("{{" + key + "}}", val)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {DOCS / 'index.html'}: {len(figures)} figures, {toc.count('<li>')} sections")


if __name__ == "__main__":
    main()
