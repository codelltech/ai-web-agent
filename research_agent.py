import json
import os
from dotenv import load_dotenv
from datetime import datetime
from pathlib import Path

import ollama
import requests
from bs4 import BeautifulSoup

load_dotenv()
API_KEY = os.getenv("OLLAMA_API_KEY")
SEARCH_URL = "https://ollama.com/api/web_search"
MODEL = "qwen3.5:4b"
OUTPUT_DIRECTORY = Path("research_digests")


def search_web(query: str) -> list[dict]:
    """Search the web using Ollama's web-search API."""
    if not API_KEY:
        raise RuntimeError(
            "OLLAMA_API_KEY is not set. "
            "Set it before running the script."
        )

    response = requests.post(
        SEARCH_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "query": query,
            "max_results": 5,
        },
        timeout=30,
    )

    response.raise_for_status()

    data = response.json()
    return data.get("results", [])


def fetch_text(url: str) -> str:
    """Download a webpage and extract its readable text."""
    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 Chrome/144 Safari/537.36"
                )
            },
            timeout=15,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"Could not fetch {url}: {error}")
        return ""

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(
        ["script", "style", "nav", "footer", "header", "noscript"]
    ):
        tag.decompose()

    return soup.get_text(separator="\n", strip=True)


def generate_digest(user_prompt: str, pages: list[dict]) -> str:
    """Ask the local Ollama model to create the research digest."""
    pages_json = json.dumps(pages, ensure_ascii=False, indent=2)

    prompt = f"""
You are a research assistant.

User request:
{user_prompt}

Use the supplied search results and webpage content to answer the user's
request.

Requirements:
- Write the response in Markdown.
- Provide a clear, organized answer.
- Cite sources using Markdown links.
- Do not invent facts not supported by the supplied data.
- Mention when a page could not be fetched or contained insufficient data.
- Include a Sources section at the end.

Research data:
{pages_json}
""".strip()

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return response.message.content


def save_digest(digest: str) -> Path:
    """Save the generated digest to a Markdown file."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = OUTPUT_DIRECTORY / f"research_digest_{timestamp}.md"

    output_path.write_text(digest, encoding="utf-8")

    return output_path


def main() -> None:
    user_prompt = input("Enter your research query: ").strip()

    if not user_prompt:
        print("No query provided. Exiting.")
        return

    try:
        results = search_web(user_prompt)
    except requests.RequestException as error:
        print(f"Web search failed: {error}")
        return
    except RuntimeError as error:
        print(error)
        return

    if not results:
        print("No search results were returned.")
        return

    pages = []

    for item in results:
        url = item.get("url")

        if not url:
            continue

        print(f"Fetching content from: {url}")
        page_text = fetch_text(url)

        pages.append(
            {
                "title": item.get("title", "No Title"),
                "url": url,
                "snippet": item.get("snippet", ""),
                "page_text": page_text,
            }
        )

    if not pages:
        print("No usable web pages were found.")
        return

    print(f"Generating digest with {MODEL}...")

    try:
        digest = generate_digest(user_prompt, pages)
    except ollama.ResponseError as error:
        print(f"Ollama model request failed: {error}")
        return

    output_path = save_digest(digest)

    print(f"Digest saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()