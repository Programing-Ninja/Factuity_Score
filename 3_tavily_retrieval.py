import asyncio
import os

import aiohttp
from dotenv import load_dotenv
from rich.progress import Progress

from utils import load_json, save_json

try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass

load_dotenv()

API_KEY = os.getenv("TAVILY_API_KEY")
INPUT_FILE = os.getenv("ATOMIC_FACTS_FILE", "outputs/atomic_facts.json")
OUT_FILE = os.getenv("EVIDENCE_FILE", "outputs/retrieved_evidence.json")
TAVILY_URL = os.getenv("TAVILY_URL", "https://api.tavily.com/search")
MAX_CONCURRENT = int(os.getenv("TAVILY_MAX_CONCURRENT", "10"))
MAX_RESULTS = int(os.getenv("TAVILY_MAX_RESULTS", "5"))
TIMEOUT_SECONDS = int(os.getenv("TAVILY_TIMEOUT_SECONDS", "60"))


async def retrieve_fact(session, sem, row_idx, fact):
    payload = {
        "api_key": API_KEY,
        "query": fact,
        "search_depth": "advanced",
        "max_results": MAX_RESULTS,
        "include_raw_content": False,
    }

    async with sem:
        try:
            async with session.post(TAVILY_URL, json=payload) as resp:
                body = await resp.json(content_type=None)
                if resp.status >= 400:
                    return row_idx, fact, [], {"status": resp.status, "body": body}
                return row_idx, fact, body.get("results", []), None
        except Exception as exc:
            return row_idx, fact, [], {"error": str(exc)}


async def main():
    if not API_KEY:
        raise RuntimeError("TAVILY_API_KEY is required for evidence retrieval.")

    data = load_json(INPUT_FILE)
    results = [{**row, "evidence": []} for row in data]
    tasks = []
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    timeout = aiohttp.ClientTimeout(total=TIMEOUT_SECONDS)
    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        for row_idx, row in enumerate(data):
            for fact in row.get("atomic_facts", []):
                tasks.append(asyncio.create_task(retrieve_fact(session, sem, row_idx, fact)))

        with Progress() as progress:
            task_bar = progress.add_task("Retrieving evidence...", total=len(tasks))
            for task in asyncio.as_completed(tasks):
                row_idx, fact, evidence, error = await task
                item = {"fact": fact, "results": evidence}
                if error is not None:
                    item["error"] = error
                results[row_idx]["evidence"].append(item)
                progress.advance(task_bar)

    save_json(OUT_FILE, results)
    print(f"Saved to {OUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
