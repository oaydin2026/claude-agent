#!/usr/bin/env python3
"""Bundle.app AI news analyzer with one-shot file-based report output."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

LOG = logging.getLogger(__name__)

DEFAULT_SOURCE_URL = "https://bundle.app/"

AI_KEYWORDS = [
    "yapay zeka",
    "yapay zekâ",
    "machine learning",
    "deep learning",
    "neural network",
    "llm",
    "large language model",
    "gpt",
    "chatgpt",
    "openai",
    "google",
    "anthropic",
    "generative",
    "computer vision",
    "natural language processing",
    "nlp",
    "robotics",
    "autonomous",
    "mlops",
    "yapay zeka etik",
    "yapay zeka güvenliği",
]

CATEGORY_MAP = {
    "large language model": "Large Language Models",
    "llm": "Large Language Models",
    "gpt": "Large Language Models",
    "chatgpt": "Large Language Models",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "neural": "Deep Learning",
    "computer vision": "Computer Vision",
    "natural language": "Natural Language Processing",
    "nlp": "Natural Language Processing",
    "robot": "Robotics",
    "autonomous": "Robotics",
    "ethic": "AI Ethics",
    "safety": "AI Safety",
    "agent": "AI Agents",
    "tool": "AI Tools",
    "product": "AI Products",
}

POSITIVE_WORDS = ["leading", "breakthrough", "improve", "boost", "advance", "strong", "win", "success"]
NEGATIVE_WORDS = ["fail", "concern", "risk", "attack", "vulnerability", "delay", "lawsuit", "ban"]


@dataclass
class AppConfig:
    source_url: str
    report_output_path: str = "bundle_ai_news_report.txt"
    report_subject: str = "Bundle.app AI News Report"

    @classmethod
    def from_env(cls) -> "AppConfig":
        def get(name: str, default: str = "") -> str:
            return os.getenv(name, default).strip()

        return cls(
            source_url=get("BUNDLE_SOURCE_URL", DEFAULT_SOURCE_URL),
            report_output_path=get("REPORT_OUTPUT_PATH", "bundle_ai_news_report.txt"),
            report_subject=get("REPORT_SUBJECT", "Bundle.app AI News Report"),
        )

    @classmethod
    def from_file(cls, path: str) -> "AppConfig":
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls(
            source_url=data.get("BUNDLE_SOURCE_URL", DEFAULT_SOURCE_URL),
            report_output_path=data.get("REPORT_OUTPUT_PATH", "bundle_ai_news_report.txt"),
            report_subject=data.get("REPORT_SUBJECT", "Bundle.app AI News Report"),
        )

    def validate(self) -> None:
        if not self.report_output_path:
            raise ValueError("Missing required configuration value: REPORT_OUTPUT_PATH")


class BundleAppParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._inside_anchor = False
        self._current_href = ""
        self._current_text: list[str] = []
        self.news_items: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            href = next((value for name, value in attrs if name == "href" and value), "")
            if href and not href.startswith("#"):
                self._inside_anchor = True
                self._current_href = href
                self._current_text = []

    def handle_data(self, data: str) -> None:
        if self._inside_anchor:
            self._current_text.append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._inside_anchor:
            title = " ".join(part for part in self._current_text if part).strip()
            if title:
                self.news_items.append({"title": title, "url": self._current_href})
            self._inside_anchor = False
            self._current_href = ""
            self._current_text = []


def fetch_html(url: str, timeout: int = 20) -> str:
    request = Request(url, headers={"User-Agent": "BundleAIAnalyzer/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset("utf-8")
            return response.read().decode(charset, errors="replace")
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"Failed to fetch news from {url}: {exc}")


def extract_news_items(html: str) -> list[dict[str, str]]:
    parser = BundleAppParser()
    parser.feed(html)
    unique = []
    seen = set()
    for item in parser.news_items:
        key = (item["title"].strip().lower(), item["url"].strip())
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def normalize_url(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.scheme:
        return url.split("#")[0]
    return parsed._replace(fragment="").geturl()


def is_same_site(candidate: str, base: str) -> bool:
    return urlparse(candidate).netloc == urlparse(base).netloc


class LinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            href = next((value for name, value in attrs if name == "href" and value), "")
            if href:
                self.links.append(href)


def extract_links(html: str, base_url: str) -> list[str]:
    parser = LinkExtractor()
    parser.feed(html)
    urls: list[str] = []
    for href in parser.links:
        absolute = urljoin(base_url, href)
        normalized = normalize_url(absolute)
        if normalized and is_same_site(normalized, base_url):
            urls.append(normalized)
    return urls


def extract_page_title(html: str) -> str:
    class TitleParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.in_title = False
            self.title_text: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() == "title":
                self.in_title = True

        def handle_data(self, data: str) -> None:
            if self.in_title:
                self.title_text.append(data.strip())

        def handle_endtag(self, tag: str) -> None:
            if tag.lower() == "title":
                self.in_title = False

    parser = TitleParser()
    parser.feed(html)
    return " ".join(part for part in parser.title_text if part).strip()


def fetch_article_content(url: str, timeout: int = 10) -> str:
    """Fetch the full content of an article or page for deeper analysis."""
    try:
        request = Request(url, headers={"User-Agent": "BundleAIAnalyzer/1.0"})
        with urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset("utf-8")
            return response.read().decode(charset, errors="replace")
    except (HTTPError, URLError):
        return ""


def extract_paragraphs_from_html(html: str) -> list[str]:
    """Extract text paragraphs, headings, and list items from HTML."""

    class ParagraphExtractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.in_block = False
            self.blocks: list[str] = []
            self.current: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() in ("p", "div", "li", "article", "section", "h1", "h2", "h3", "h4", "h5", "h6"):
                self.in_block = True
                self.current = []

        def handle_data(self, data: str) -> None:
            if self.in_block:
                text = data.strip()
                if text:
                    self.current.append(text)

        def handle_endtag(self, tag: str) -> None:
            if tag.lower() in ("p", "div", "li", "article", "section", "h1", "h2", "h3", "h4", "h5", "h6") and self.in_block:
                paragraph = " ".join(self.current).strip()
                if paragraph:
                    self.blocks.append(paragraph)
                self.in_block = False
                self.current = []

    parser = ParagraphExtractor()
    parser.feed(html)
    return parser.blocks


def summarize_page(paragraphs: list[str]) -> str:
    lower_paragraphs = [paragraph.lower() for paragraph in paragraphs]
    for paragraph in paragraphs:
        if any(keyword in paragraph.lower() for keyword in AI_KEYWORDS):
            return paragraph.strip()
    if paragraphs:
        return paragraphs[0].strip()
    return ""


def crawl_site(start_url: str, max_depth: int = 2, max_pages: int = 100) -> list[dict[str, str]]:
    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(normalize_url(start_url), 0)]
    pages: list[dict[str, str]] = []

    while queue and len(pages) < max_pages:
        url, depth = queue.pop(0)
        if url in visited or depth > max_depth:
            continue
        visited.add(url)

        html = fetch_html(url)
        title = extract_page_title(html) or url
        paragraphs = extract_paragraphs_from_html(html)
        summary = summarize_page(paragraphs)
        content = " ".join(paragraphs)
        pages.append({"url": url, "title": title, "content": content, "summary": summary})

        if depth < max_depth:
            for link in extract_links(html, url):
                if link not in visited and link not in (u for u, _ in queue):
                    queue.append((link, depth + 1))

    return pages


def enrich_news_items(items: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    enriched = []
    for item in items:
        enriched.append({
            "title": item["title"],
            "url": item["url"],
            "content": item.get("content", item["title"]),
            "summary": item.get("summary", item["title"]),
        })
    return enriched


def normalize_text(text: str) -> str:
    return text.lower().strip()


def compute_relevance(title: str, summary: str = "") -> float:
    content = normalize_text(title + " " + summary)
    keyword_hits = sum(1 for keyword in AI_KEYWORDS if keyword in content)
    return min(10.0, 1.0 + keyword_hits * 1.5)


def pick_category(text: str) -> str:
    normalized = normalize_text(text)
    for fragment, category in CATEGORY_MAP.items():
        if fragment in normalized:
            return category
    return "AI News"


def analyze_sentiment(text: str) -> str:
    normalized = normalize_text(text)
    positive = sum(1 for token in POSITIVE_WORDS if token in normalized)
    negative = sum(1 for token in NEGATIVE_WORDS if token in normalized)
    if positive > negative:
        return "Positive"
    if negative > positive:
        return "Negative"
    return "Neutral"


def filter_ai_news(items: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    filtered = []
    for item in items:
        content = item.get("content", item["title"])
        summary = item.get("summary", "")
        if any(keyword in normalize_text(content) or keyword in normalize_text(summary) for keyword in AI_KEYWORDS):
            filtered.append(item)
    return filtered


def enrich_items(items: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    enriched = []
    for item in items:
        title = item["title"]
        content = item.get("content", title)
        summary = item.get("summary", title)
        category = pick_category(content)
        sentiment = analyze_sentiment(content)
        relevance = compute_relevance(title, content)
        enriched.append(
            {
                "title": title,
                "url": item["url"],
                "category": category,
                "sentiment": sentiment,
                "relevance": relevance,
                "summary": summary,
            }
        )
    return sorted(enriched, key=lambda entry: entry["relevance"], reverse=True)


def generate_report_body(items: list[dict[str, str]], run_date: datetime) -> str:
    if not items:
        return (
            f"Bundle.app AI News Daily Report for {run_date:%Y-%m-%d}\n\n"
            "No AI-related stories were detected from the configured source today. "
            "Please verify your source URL or update the agent settings."
        )

    lines = [f"Bundle.app AI News Daily Report for {run_date:%Y-%m-%d}", ""]
    lines.append("Top AI stories:")
    lines.append("")
    for index, item in enumerate(items[:10], start=1):
        lines.extend(
            [
                f"{index}. {item['title']}",
                f"   Category: {item['category']}",
                f"   Sentiment: {item['sentiment']}",
                f"   Relevance: {item['relevance']:.1f}/10",
                f"   Summary: {item['summary']}",
                f"   Link: {item['url']}",
                "",
            ]
        )
    lines.append("Generated by Bundle.app AI News Analyzer.")
    return "\n".join(lines)


def write_report_file(config: AppConfig, body: str, run_date: datetime) -> str:
    output_path = config.report_output_path
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    LOG.info("Writing report to %s", output_path)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(body)
    return output_path


def build_daily_report(config: AppConfig) -> str:
    crawled_pages = crawl_site(config.source_url, max_depth=2, max_pages=100)
    enriched_pages = enrich_news_items(crawled_pages)
    ai_pages = filter_ai_news(enriched_pages)
    analyzed = enrich_items(ai_pages)
    return generate_report_body(analyzed, datetime.now())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bundle.app AI news analyzer - one-shot report generator.")
    parser.add_argument("--config", help="Path to JSON configuration file.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    config = AppConfig.from_env()
    if args.config:
        config = AppConfig.from_file(args.config)

    try:
        config.validate()
    except ValueError as exc:
        logging.error(str(exc))
        return 1

    run_date = datetime.now()
    body = build_daily_report(config)
    output_path = write_report_file(config, body, run_date)
    logging.info("Report generated: %s", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
