from typing import List, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict):
    """
    A TypedDict representing the state of a graph.

    Attributes:
        question: str: The question associated with the graph.
        generated_answer: str: The answer generated for the question.
        should_web_search: bool: Whether a web search is needed.
        documents: List[Document]: The documents used as context for the question.
    """

    question: str
    generated_answer: str
    should_web_search: bool
    documents: List[Document]
