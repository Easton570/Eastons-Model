"""Default page copy, including hidden status and accessibility text, is English."""

from html.parser import HTMLParser
from pathlib import Path
import re


WEB = Path(__file__).resolve().parents[1] / "web"
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


class PageCopy(HTMLParser):
    def __init__(self):
        super().__init__()
        self.language = None
        self.copy = []

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == "html":
            self.language = attributes.get("lang")
        for name in ("title", "placeholder", "aria-label", "alt"):
            if attributes.get(name):
                self.copy.append(attributes[name])
        if tag == "meta" and attributes.get("name") == "description":
            self.copy.append(attributes.get("content", ""))

    def handle_data(self, text):
        if text.strip():
            self.copy.append(text.strip())


def test_default_page_copy_and_accessibility_language_are_english():
    page = PageCopy()
    page.feed((WEB / "index.html").read_text(encoding="utf-8"))
    assert page.language == "en"
    assert page.copy, "The page must contain its default interface copy."
    assert not [text for text in page.copy if CJK.search(text)]


def test_runtime_status_error_and_empty_reply_copy_has_no_chinese_defaults():
    source = (WEB / "app.js").read_text(encoding="utf-8")
    # Developer comments are not interface copy; user/model text is inserted at runtime.
    source_without_comments = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.DOTALL)
    assert not CJK.search(source_without_comments)
