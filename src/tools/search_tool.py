"""
Search Tool — DuckDuckGo web search for company research.
No API key required. Falls back gracefully if offline.
"""

from src.utils.logger import get_logger

logger = get_logger(__name__)


def search_company(company_name: str, max_results: int = 5) -> str:
    """
    Search for company info using DuckDuckGo.

    Args:
        company_name: Company to research
        max_results:  Number of results

    Returns:
        Concatenated search snippets as string
    """
    query = f"{company_name} company overview mission culture 2024 2025"

    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        if not results:
            return f"No results found for {company_name}."

        snippets = [f"[{r.get('title','')}]\n{r.get('body','')}" for r in results]
        logger.info(f"Search: {len(results)} results for '{company_name}'")
        return "\n\n".join(snippets)

    except ImportError:
        logger.warning("duckduckgo_search not installed — using fallback")
        return f"{company_name} is a company. Please provide context manually."

    except Exception as e:
        logger.error(f"Search failed: {e}")
        return f"Search unavailable for {company_name}. Agent will proceed with available context."
