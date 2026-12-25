from tavily import TavilyClient

from crag.store import Doc


def tavily_search(query: str) -> list[Doc]:
    results = TavilyClient().search(query, max_results=3)["results"]
    return [Doc(content=r["content"], source=r["url"], page=0) for r in results]
