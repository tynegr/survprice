"""Verify the built site and its Markdown exports without network access."""

import os
import re
from pathlib import Path
from urllib.parse import urljoin
from xml.etree import ElementTree


def main() -> None:
    site = Path("site")
    base = os.environ.get("SURVPRICE_SITE_URL", "http://127.0.0.1:8000/").rstrip("/") + "/"
    sitemap = ElementTree.parse(site / "sitemap.xml")
    locations = {loc.text for loc in sitemap.findall(".//{*}loc")}
    index = (site / "llms.txt").read_text(encoding="utf-8")
    full = (site / "llms-full.txt").read_text(encoding="utf-8")
    pages = sorted(site.rglob("index.html"))
    assert len(locations) == len(pages) > 0
    assert f"({base}llms-full.txt)" in index
    for source in ("PYPI.md", "src/survprice/agents.md"):
        assert Path(source).read_text(encoding="utf-8").strip() in full, source

    titles = set()
    descriptions = set()
    for page in pages:
        url = urljoin(base, page.parent.relative_to(site).as_posix() + "/")
        html = page.read_text(encoding="utf-8")
        assert url in locations, url
        assert f"]({url})" in index, url
        assert f'<link rel="canonical" href="{url}">' in html, page
        (title,) = re.findall(r"<title>(.+?)</title>", html)
        (description,) = re.findall(r'<meta name="description" content="(.+?)">', html)
        assert title not in titles, page
        assert description not in descriptions, page
        titles.add(title)
        descriptions.add(description)

    prose = "\n".join(full.split("```")[::2])
    for link in re.findall(r"\]\(([^)\s]+)\)", prose):
        target, _, anchor = link.partition("#")
        if target.startswith(base):
            path = site / target.removeprefix(base)
            if path.is_dir():
                path /= "index.html"
            assert path.is_file(), link
            if anchor:
                assert f'id="{anchor}"' in path.read_text(encoding="utf-8"), link
        else:
            assert target.startswith("https://"), link


if __name__ == "__main__":
    main()
