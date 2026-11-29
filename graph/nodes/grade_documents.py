from typing import Any, Dict

from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState


def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Keep relevant documents and request a web search if any document is irrelevant.

    Args:
        state (GraphState): The current state of the graph. Uses:
            - question (str): The user's question.
            - documents (List[Document]): Documents retrieved for the question.
            - should_web_search (bool, optional): Whether a web search is already needed.

    Returns:
        Dict[str, Any]: The updated state with:
            - question (str): The unchanged question, returned for readability.
            - documents (List[Document]): Only the documents graded as relevant.
            - should_web_search (bool): True if any document was graded irrelevant,
              or if no relevant documents are left.
    """

    print("Grading documents for question:", state["question"])
    question = state["question"]
    filtered_documents = []
    should_web_search = state.get("should_web_search", False)

    for document in state["documents"]:
        # retrieval_grader returns True if the document is relevant, otherwise False.
        is_relevant = retrieval_grader.invoke(
            {"question": question, "document": document.page_content}
        )

        if is_relevant:
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_documents.append(document)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            should_web_search = True

    # With no relevant documents left (or none retrieved), the answer must come from the web.
    if not filtered_documents:
        print("---GRADE: NO RELEVANT DOCUMENTS, WEB SEARCH NEEDED---")
        should_web_search = True

    return {
        "question": question,
        "documents": filtered_documents,
        "should_web_search": should_web_search,
    }
