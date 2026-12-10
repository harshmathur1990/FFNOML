"""MkDocs hooks.

1. Links to files outside docs/ (code, examples, the package's own docs), which the README files that some pages include
   use, point to the repository on GitHub.
2. The Python configuration page must name every setting of ffno/config.py: a setting missing from
   docs/python-config.md is a warning, so `mkdocs build --strict` (and Read the Docs, fail_on_warning) fails.
"""
import logging
import os
import re

REPO = "https://github.com/harshmathur1990/FFNOML/blob/main/"
LINK = re.compile(r"(\]\()([^)\s#]+)(#[^)\s]*)?(\))")
SERVED = (".md", ".pdf", ".svg", ".png")
NOT_SERVED = ("ffno_model_flowchart.md",)
# pages that include a file from elsewhere in the repository: their relative links are relative to that file's directory
INCLUDED_FROM = {"inversion-reference.md": "FFNOInversion.jl", "olivia.md": "examples/inversion_run"}
# repository files that are pages of this site: links to them stay in the site
PAGE_OF = {"FFNOInversion.jl/README.md": "inversion-reference.md", "examples/inversion_run/START_HERE.md": "olivia.md"}
SETTING = re.compile(r"^([A-Z][A-Z0-9_]*)\s*=", re.M)
log = logging.getLogger("mkdocs.hooks")


def _rewrite(markdown, page):
    src = page.file.src_uri
    base = INCLUDED_FROM.get(src, os.path.join("docs", os.path.dirname(src)))

    def fix(m):
        target, anchor = m.group(2), m.group(3) or ""
        if re.match(r"^[a-z]+:", target) or target.startswith("/"):
            return m.group(0)
        repo_path = os.path.normpath(os.path.join(base, target))
        if repo_path in PAGE_OF:
            return f"{m.group(1)}{PAGE_OF[repo_path]}{anchor}{m.group(4)}"
        in_docs = repo_path.startswith("docs" + os.sep)
        if in_docs and repo_path.endswith(SERVED) and os.path.basename(repo_path) not in NOT_SERVED:
            return f"{m.group(1)}{os.path.relpath(repo_path, os.path.join('docs', os.path.dirname(src)))}{anchor}{m.group(4)}"
        return f"{m.group(1)}{REPO}{repo_path}{anchor}{m.group(4)}"

    return LINK.sub(fix, markdown)


def _check_python_config(markdown, config):
    src = os.path.join(os.path.dirname(config["config_file_path"]), "ffno", "config.py")
    names = sorted(set(SETTING.findall(open(src, encoding="utf-8").read())))
    missing = [n for n in names if f"`{n}`" not in markdown]
    if missing:
        log.warning("python-config.md does not document %s (ffno/config.py)", ", ".join(missing))


def on_page_markdown(markdown, page, config, **kwargs):
    if page.file.src_uri == "python-config.md":
        _check_python_config(markdown, config)
    return _rewrite(markdown, page)
