"""
Tools for the research agents.
- web_search: finds relevant pages on the web (Tavily)
- scrape_url: reads the full text of a page (requests + BeautifulSoup)
"""

import os

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

MAX_SNIPPET_CHARS = 300    # length of each search snippet
MAX_PAGE_CHARS = 1500      # limit page text so the LLM doesn't exceed token limits


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic. Returns titles, URLs and snippets."""
    try:
        response = tavily.search(query=query, max_results=5)
    except Exception as e:
        return f"Error: Web search failed ({e})"

    results = response.get("results", [])
    if not results:
        return f"No results found for: {query}"

    formatted = []
    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")[:MAX_SNIPPET_CHARS]
        formatted.append(f"Title: {title}\nURL: {url}\nSnippet: {snippet}")

    return "\n----\n".join(formatted)


@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    headers = {"User-Agent": "Mozilla/5.0 (ResearchAgent)"}

    try:
        response = requests.get(url, timeout=8, headers=headers)
        response.raise_for_status()   # stop if the page returned an error (404, 500...)
    except requests.RequestException as e:
        return f"Error: Could not open {url} ({e})"

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove parts of the page that are not real content
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)

    if len(text) < 200:
        return f"Error: Not enough readable text found on {url} (page may need JavaScript)."

    return text[:MAX_PAGE_CHARS]


# ---------- Quick test: runs only with `python tools.py` ----------
if __name__ == "__main__":
    print("===== WEB SEARCH =====")
    print(web_search.invoke({"query": "latest AI agents news"}))

    print("\n===== SCRAPE URL =====")
    print(scrape_url.invoke({"url": "https://en.wikipedia.org/wiki/Intelligent_agent"})[:500])