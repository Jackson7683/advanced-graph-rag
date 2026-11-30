from typing import Any, Dict

from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from graph.state import GraphState


def web_search(state: GraphState) -> Dict[str, Any]:
    """
    Search the web for the question and add the results to the documents as one document.

    Args:
        state (GraphState): The current state of the graph. Uses:
            - question (str): The user's question, used as the search query.
            - documents (List[Document], optional): Documents kept so far (e.g. after grading).

    Returns:
        Dict[str, Any]: The updated state with:
            - question (str): The unchanged question, returned for readability and debugging.
            - documents (List[Document]): The existing documents plus one Document that
              combines the content of the web search results.
    """

    print("Searching the web for question:", state["question"])
    question = state["question"]
    search = TavilySearch(max_results=3)
    results = search.invoke({"query": question})

    if isinstance(results, dict):
        results = results.get("results", [results])
    result_text = "\n".join(
        result.get("content", "") for result in results if isinstance(result, dict)
    )

    print(f"---WEB SEARCH: {len(results)} RESULTS FOUND---")
    web_document = Document(page_content=result_text)

    documents = list(state.get("documents") or [])
    documents.append(web_document)
    
    return {
        "question": question,
        "documents": documents,
    }
