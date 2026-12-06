"""Check that GitHub renders all formulas of the Markdown pages.

    python tools/check_github_math.py

Each page (README.md, examples/README.md, docs/*.md, docs/api/index.md) is
rendered with GitHub's Markdown renderer through the GitHub CLI
(``gh api markdown``, which needs network access), and the dollar signs that
remain outside formulas and code are listed. The exit status is 1 if there
are any.

Formulas that GitHub leaves unrendered, although MyST accepts them:

- an inline formula that continues on the next line;
- an inline formula in parentheses that ends with a closing parenthesis,
  ``($a = f(k)$)``;
- an opening dollar sign after a hyphen, as in ``$t$-$J$``;
- underscores after punctuation (``I^+_i``, ``[A, B]_\\eta``) when another
  underscore that can close emphasis follows in the paragraph; write
  ``I_i^+``, or use a display formula.
"""
import html
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", ROOT / "examples" / "README.md",
         *sorted((ROOT / "docs").glob("*.md")), ROOT / "docs" / "api" / "index.md"]


def stray_dollars(path):
    """Number of rendered formulas, and the text around each dollar sign
    that is left outside formulas and code."""
    out = subprocess.run(["gh", "api", "markdown", "-F", f"text=@{path}", "-f", "mode=gfm"],
                         capture_output=True, text=True, check=True).stdout
    formulas = len(re.findall(r"<math-renderer", out))
    for tag in ("math-renderer", "pre", "code"):
        out = re.sub(rf"<{tag}.*?</{tag}>", "", out, flags=re.S)
    text = html.unescape(re.sub(r"<[^>]+>", "", out))
    return formulas, [m.group(0).strip() for m in re.finditer(r".{0,50}\$.{0,50}", text)]


def main():
    total = 0
    for page in PAGES:
        formulas, stray = stray_dollars(page)
        total += len(stray)
        print(f"{str(page.relative_to(ROOT)):28s} formulas {formulas:3d}   not rendered {len(stray)}")
        for s in stray:
            print("      ", s)
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
