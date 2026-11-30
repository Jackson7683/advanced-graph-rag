
from typing import Any, Dict

from graph.state import GraphState
from ingestion import retriever


def retrieve(state: GraphState) -> Dict[str, Any]:
    """
    Retrieve documents based on the question in the state.

    Args:
        state (GraphState): The current state of the graph.

    Returns:
        Dict[str, Any]: The updated state with retrieved documents.
    """

    # Placeholder for document retrieval logic
    # In a real implementation, this would involve querying a database or an API
    print("Retrieving documents for question:", state['question'])
    question = state['question']

    documents = retriever.invoke(question)  
    results = {"documents": documents, "question": question}
    
    return results