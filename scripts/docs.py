"""Share the PyPI introduction and bundled agent guide with MkDocs and text exports."""

import re
from pathlib import Path
from urllib.parse import urljoin


def on_page_markdown(markdown, *, page, config, files):
    """Include shared Markdown before MkDocs renders the page."""
    if source := page.meta.get("prepend"):
        if source not in {"PYPI.md", "src/survprice/agents.md"}:
            raise ValueError(f"Unknown shared document: {source}")
        path = Path(config.docs_dir).parent / source
        return path.read_text(encoding="utf-8").rstrip() + "\n\n" + markdown
    return markdown


def on_template_context(context, *, template_name, config):
    """Keep links in the combined guide pointing to the original pages and assets."""
    if template_name != "llms-full.txt":
        return context

    urls = {page.file.src_uri: page.canonical_url for page in context["nav"].pages}

    def full_text(page):
        def link(match):
            target, separator, fragment = match[1].partition("#")
            source = urljoin(page.file.src_uri, target) if target else page.file.src_uri
            url = urls.get(source, urljoin(config.site_url, source))
            return f"]({url}{separator}{fragment})"

        # Leave executable examples and their expected output untouched.
        parts = page.markdown.strip().split("```")
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(r"\]\(([^)\s]+)\)", link, parts[i])
        return "```".join(parts)

    context["full_text"] = full_text
    return context
