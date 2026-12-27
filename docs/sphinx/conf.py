"""Build the manual: the repository's Markdown guides and the API of the installed package.

PAGES names the Markdown file of each page, so the repository and the site share one text.
Install the package with its `examples` extra first.

LDPC_BENCHMARKS names the folder of the online comparison with other decoders, which this repository does not hold. A
page of the folder's page/ takes the place of the manual's benchmark page of that name or stands beside it; its scripts,
styles and pictures come with it.
"""

import os
import re
from importlib.metadata import version as package_version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

project = "ldpc"
version = release = package_version(project)
author = "Stergios Koutsioumpas, Holly Farler and Joschka Roffe"
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
myst_heading_anchors = 6
myst_enable_extensions = ["alert"]  # the note boxes of GitHub: > [!NOTE]
toc_object_entries_show_parents = "hide"
autodoc_default_options = {"members": True}
autodoc_member_order = "bysource"
napoleon_google_docstring = False
napoleon_use_ivar = True
# Keep array dimensions in NumPy parameter types as plain text.
napoleon_use_param = False
napoleon_use_rtype = False
html_baseurl = "https://qec.codes/ldpc/"
html_theme = "furo"
html_title = f"{project} {release}"
RESULTS = Path(os.environ["LDPC_BENCHMARKS"]).resolve() if os.environ.get("LDPC_BENCHMARKS") else None
html_static_path = ["_static", *([str(RESULTS / "page/_static")] if RESULTS else [])]
html_css_files = ["manual.css"]
# The manual's colours: navy, teal and burgundy. manual.css takes the last three names of each list.
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#0e5a6b", "color-brand-content": "#0e5a6b", "color-brand-visited": "#0e5a6b",
        "color-sidebar-background": "#f4f7f9", "color-sidebar-caption-text": "#7a1f3d",
        "color-sidebar-link-text--top-level": "#0e5a6b", "color-sidebar-brand-text": "#ffffff",
        "color-table-header-background": "#e1eff1", "color-accent": "#7a1f3d", "color-band": "#0c2340",
        "color-current": "#e1eff1",
    },
    "dark_css_variables": {
        "color-brand-primary": "#74c6d4", "color-brand-content": "#74c6d4", "color-brand-visited": "#74c6d4",
        "color-sidebar-background": "#181c20", "color-sidebar-caption-text": "#e694ab",
        "color-sidebar-link-text--top-level": "#74c6d4", "color-sidebar-brand-text": "#ffffff",
        "color-table-header-background": "#17343b", "color-accent": "#e694ab", "color-band": "#12305a",
        "color-current": "#17343b",
    },
}
html_copy_source = False
html_show_copyright = False

# A link to a file outside the manual opens that file in the repository, at the branch or tag LDPC_DOCS_REF.
REPOSITORY = "https://github.com/qec-codes/ldpc"
REF = os.environ.get("LDPC_DOCS_REF") or "main"

# Every Markdown page of the manual and the file it shows, from the repository root: a file that moves changes its one
# line here. NAVIGATION lists the pages by group, in reading order.
PAGES = {
    "index": "README.md",
    "guides/installation": "docs/installation.md",
    "guides/usage": "docs/usage.md",
    "guides/choosing": "docs/choosing.md",
    "guides/from_v2": "docs/from_v2.md",
    "guides/bp": "docs/bp.md",
    "guides/layers": "docs/layers.md",
    "guides/repair": "docs/repair.md",
    "guides/sector_passing": "docs/sector_passing.md",
    "guides/vibe": "docs/vibe.md",
    "guides/windows": "docs/windows.md",
    "guides/sinter": "docs/sinter.md",
    "guides/gpu": "docs/gpu.md",
    "guides/cpp": "docs/cpp.md",
    "guides/results": "docs/results.md",
    "benchmarks/timings": "docs/benchmarks.md",
    "guides/options": "docs/options.md",
    "guides/quantization": "docs/quantization.md",
}
NAVIGATION = {
    "Getting started": ["/guides/installation", "/guides/usage", "/guides/choosing", "/guides/from_v2"],
    "User guide": ["/guides/bp", "/guides/repair", "/guides/sector_passing", "/guides/vibe", "/guides/layers",
                   "/guides/windows", "/guides/sinter", "/guides/gpu", "/guides/cpp", "/guides/results"],
    "API reference": ["/api/index"],
    "Benchmarks": ["/benchmarks/timings"],
    "Reference": ["/guides/options", "/guides/quantization", "References </references>"],
}
FILES = {name: ROOT / file for name, file in PAGES.items()}
if RESULTS:
    FILES |= {f"benchmarks/{file.stem}": file for file in sorted((RESULTS / "page").glob("*.md"))}
    NAVIGATION["Benchmarks"] += [f"/{name}" for name in FILES if name not in PAGES]
exclude_patterns = ["**.md"]  # a Markdown file in this folder is a page through PAGES only

# Code is matched first, so a link is never rewritten inside it.
LINK = re.compile(r"^ *```.*?^ *```|(`+)(?!`).*?(?<!`)\1(?!`)|(\]\(|^\[[^\]\n]+\]: +)([^)\s]+)", re.M | re.S)
ANCHOR = re.compile(r'^<a id="([^"]+)"></a>\n?', re.M)


def add_pages(app, env, added, changed, removed):
    """Give Sphinx the Markdown files as pages of the manual."""
    for name, file in FILES.items():
        env.project.docnames.add(name)
        env.project._path_to_docname[file] = name
        env.project._docname_to_path[name] = Path(os.path.relpath(file, HERE))
    return list(FILES)


def prepare_page(app, name, source):
    """Send links to files outside the manual to the repository and give the start page the navigation."""
    if name not in FILES:
        return
    online = FILES[name] != ROOT / PAGES.get(name, "")   # its links read as those of a page in docs/
    folder = ROOT / "docs" if online else FILES[name].parent

    def target(match):
        head, link = match[2], match[3]
        if head is None or re.match(r"#|\w+:", link):
            return match[0]
        path, hash_, anchor = link.partition("#")
        if path.endswith("references.rst") and anchor:
            return f"{head}#refs-{anchor}"  # the label above that section
        file = (folder / path).resolve()
        shown = next((FILES[page] for page, own in PAGES.items() if file == ROOT / own), file)
        if shown != file or online and (file in FILES.values() or file.suffix == ".rst"):
            file = shown
            return f"{head}{Path(os.path.relpath(file, FILES[name].parent)).as_posix()}{hash_}{anchor}"
        if file in FILES.values() or file.suffix in (".rst", ".svg", ".png") or not file.exists():
            return match[0]
        kind = "tree" if file.is_dir() else "blob"
        return f"{head}{REPOSITORY}/{kind}/{REF}/{file.relative_to(ROOT).as_posix()}{hash_}{anchor}"

    source[0] = ANCHOR.sub(r"(\1)=\n", LINK.sub(target, source[0]))
    if name == "index":
        for caption, pages in NAVIGATION.items():
            source[0] += "\n\n```{toctree}\n:hidden:\n" + f":caption: {caption}\n\n" + "\n".join(pages) + "\n```\n"


def plain_docstring(app, what, name, obj, options, lines):
    """Keep what a reader of the manual needs: help() also shows the notes of a docstring."""
    if what == "class" and name.startswith(f"{project}._core._"):
        lines.clear()  # the public class holds the parameters
    for title in ("Notes", "Examples") if what == "class" else ("Notes",):  # the page opens with its own example
        if title not in lines:
            continue
        start = lines.index(title)
        end = next((i for i in range(start + 2, len(lines) - 1) if re.fullmatch("-{3,}", lines[i + 1])), len(lines))
        del lines[start:end]
    if what == "class":
        while any(line.startswith(">>>") for line in lines):
            start = next(i for i, line in enumerate(lines) if line.startswith(">>>"))
            del lines[start:lines.index("", start) + 1]
    for i, line in enumerate(lines):  # names that share an entry stay one word, or Sphinx reads the first as a type
        names, colon, kind = line.partition(" : ")
        if colon and re.fullmatch(r"\w+(, \w+)+", names):
            lines[i] = names.replace(", ", ",") + colon + kind
    if what == "property":
        if lines and lines[0].startswith("(self) ->"):
            lines.clear()
        app.property_docs[name] = list(lines)


def whole_property(app, what, name, obj, options, lines):
    """Undo napoleon on a property, whose first line it reads as "type: text"."""
    kept = app.property_docs.get(name, []) if what == "property" else []
    if any(":" in line for line in kept) and not any(re.fullmatch("-{3,}", line.strip()) for line in kept):
        lines[:] = kept


def plain_signature(app, what, name, obj, options, signature, returns):
    """Name array types without the shapes and wrappers of the extension's signatures."""
    def plain(text):
        text = re.sub(r"Annotated\[NDArray\[numpy\.(\w+)\], dict\(.*?\)\]", r"NDArray[\1]", text or "")
        text = re.sub(r"numpy\.ndarray\[dtype=(\w+)[^\]]*\]", r"NDArray[\1]", text)
        return re.sub(r"\b(?:collections\.abc|typing)\.", "", text) or None
    return plain(signature), plain(returns)


def add_charts(app, name, template, context, doctree):
    """Load the chart of the online comparison on the page that holds its picture."""
    if RESULTS and "overview_latency" in (context.get("body") or ""):
        app.add_css_file("benchmarks.css")
        app.add_js_file("comparison_rows.js", loading_method="defer")
        app.add_js_file("benchmarks.js", loading_method="defer")


def setup(app):
    app.connect("html-page-context", add_charts)
    app.connect("env-get-outdated", add_pages)
    app.connect("source-read", prepare_page)
    app.connect("autodoc-process-docstring", plain_docstring, priority=400)  # before napoleon
    app.property_docs = {}
    app.connect("autodoc-process-docstring", whole_property, priority=600)  # after napoleon
    app.connect("autodoc-process-signature", plain_signature)
