"""
Parse an arXiv LaTeX source folder with plasTeX and return a plain dict.

    parse_paper("path/to/1234.00000/main.tex")

    {
      "arxiv_id": "1234.00000",          # name of the folder containing main.tex
      "title": str | None,
      "authors": [str, ...],
      "date": str | None,
      "abstract": str | None,
      "sections": {"Introduction": str, "Introduction / Motivation": str, ...},
    }

"""
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path

from plasTeX.Logging import disableLogging
from plasTeX.TeX import TeX, TeXDocument

disableLogging() # comment in case of latex errors



_plastex_kpsewhich = TeX.kpsewhich # redefine it because it is not available on Windows


def _kpsewhich(self, name):
    folders = [Path.cwd()]                       # parse_paper() chdirs into the paper folder
    try:
        folders.append(Path(self.filename).resolve().parent)   # folder of the file being read
    except Exception:
        pass
    for folder in folders:
        candidate = folder / name
        if candidate.is_file():
            return str(candidate)

    program = self.ownerDocument.config["general"]["kpsewhich"]
    if shutil.which(program) is None:            # no TeX distribution installed
        raise FileNotFoundError("Could not find any file named: %s" % name)
    return _plastex_kpsewhich(self, name)


TeX.kpsewhich = _kpsewhich

SECTION_LEVELS = {"section", "subsection", "paragraph",}
SKIP_ALWAYS = {"label", "includegraphics", "thanks", "ref", "pageref"}
FIGURES = {"figure", "figure*", "wrapfigure", "subfigure"}
MATH = {"math", "displaymath", "equation", "equation*", "eqnarray", "eqnarray*","align", "align*", "gather", "gather*", "multline", "multline*"}


@contextmanager
def working_dir(path):
    """plasTeX resolves \\input{...} / \\include{...} relative to the cwd."""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def to_text(node, keep_captions=False):
    """Recursively turn a plasTeX node into readable text.

    - \\cite{a,b}  -> [a, b]       (plasTeX's textContent drops citations)
    - math         -> original LaTeX source (textContent drops ^ and _)
    - figures      -> removed (or just their caption if keep_captions=True)
    """
    name = node.nodeName

    if name == "#text":
        return str(node)
    if name == "active::~":                       # non-breaking space
        return " "
    if name in SKIP_ALWAYS:
        return ""
    if name in FIGURES:
        if not keep_captions:
            return ""
        return "".join(to_text(c, keep_captions) for c in node.getElementsByTagName("caption"))
    if name in MATH:
        return node.source
    if name.startswith(("cite", "nocite")) or "bibkeys" in (node.attributes or {}):
        keys = (node.attributes or {}).get("bibkeys") or []
        if isinstance(keys, str):
            keys = [keys]
        return "[" + ", ".join(keys) + "]" if keys else ""

    inner = "".join(to_text(c, keep_captions) for c in node.childNodes)
    if name == "par":
        return inner + "\n\n"
    return inner


def clean(text):
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_sections(node, path, out, keep_captions):
    """Fill `out` with {"Parent / Child": own_text}. Subsections are NOT duplicated
    inside their parent's text; the hierarchy lives in the key instead."""
    for child in node.childNodes:
        if child.nodeName in SECTION_LEVELS:
            title = clean(to_text(child.title, keep_captions)) if child.title else ""
            new_path = path + [title]
            own = [c for c in child.childNodes if c.nodeName not in SECTION_LEVELS]
            out[" / ".join(new_path)] = clean("".join(to_text(c, keep_captions) for c in own))
            extract_sections(child, new_path, out, keep_captions)
        elif child.nodeName not in ("par", "#text") and child.childNodes:
            extract_sections(child, path, out, keep_captions)


def parse_paper(main_tex_path: str, keep_captions: bool = False) -> dict:
    main_tex = Path(main_tex_path).resolve()

    with working_dir(main_tex.parent):
        document = TeX(TeXDocument(), file=main_tex.name).parse()

    sections = {}
    for body in document.getElementsByTagName("document"):
        extract_sections(body, [], sections, keep_captions)

    return sections