import logging
from pathlib import Path

from langgraph.graph import END, StateGraph

from graph.chains.answer_grader import answer_grader_chain
from graph.chains.hallucination_grader import hallucination_grader_chain
from graph.chains.router import router_chain
from graph.consts import (
    GENERATE,
    GRADE_DOCUMENTS,
    RETRIEVE,
    WEB_SEARCH,
)
from graph.nodes import generate, grade_documents, retrieve, web_search
from graph.state import GraphState

logger = logging.getLogger(__name__)


def route_to_datasource(state: GraphState) -> str:
    """
    Decide which node to route to based on whether question is related to what's in vector database

    Args:
        state (GraphState): The current state of the graph. Uses:
            - question (str): The user's question.

    Returns:
        str: The decision mapping to next node in the graph, returns web_search or retrieve.
    """
    logger.info("--Routing to datasource for question: %s --", state["question"])
    question = state["question"]

    # router_chain returns a RouterQuery object, so read its datasource field.
    datasource = router_chain.invoke({"question": question}).datasource

    if datasource == "web_search":
        logger.info("Routing to %s because user question is not related to vector database content", WEB_SEARCH)
        return WEB_SEARCH
    
    logger.info("Routing to %s because user question is related to vector database content", RETRIEVE)
    return RETRIEVE

def decide_to_generate(state: GraphState) -> str:
    if state.get("should_web_search"):
        logger.info("Routing to %s because web search is needed", WEB_SEARCH)
        return WEB_SEARCH
    
    logger.info("Routing to %s because web search is not needed", GENERATE)
    return GENERATE


def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    """
    Decide which node to route to based on whether there is hallucination in the generated answer, and whether the answer is useful enough.

    Args:
        state (GraphState): The current state of the graph. Uses:
            - question (str): The user's question.
            - generated_answer (str): The answer generated for the question.
            - documents (List[Document]): Documents used as context for the question.

    Returns:
        str: The decision mapping to next node in the graph, returns helpful, not helpful, or hallucination.
    """

    logger.info("Checking hallucination in generated answer for question: %s", state["question"])
    # hallucination_grader_chain expects the answer under "generation" and returns a bool.
    is_grounded = hallucination_grader_chain.invoke(
        {
            "generation": state["generated_answer"],
            "documents": state["documents"],
        }
    )

    if is_grounded:
        logger.info("LLM answer is grounded, perform next usefulness check")
        # answer_grader_chain returns a GradeAnswer object (always truthy), so read its field.
        is_helpful = answer_grader_chain.invoke(
            {
                "question": state["question"],
                "generated_answer": state["generated_answer"],
            }
        ).is_helpful
        if is_helpful:
            logger.info("LLM answer is helpful!")
            return "helpful"
        else:
            logger.info("LLM answer is not helpful!")
            return "not helpful"
    else:
        logger.info("LLM answer is hallucinated!")
        return "hallucination"  

workflow = StateGraph(GraphState)
workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(WEB_SEARCH, web_search)
workflow.add_node(GENERATE, generate)

#workflow.set_entry_point(RETRIEVE)
workflow.set_conditional_entry_point(route_to_datasource, {RETRIEVE: RETRIEVE, WEB_SEARCH: WEB_SEARCH})
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    {WEB_SEARCH: WEB_SEARCH, GENERATE: GENERATE},
)
workflow.add_edge(WEB_SEARCH, GENERATE)
workflow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    {
        "helpful": END,
        "not helpful": WEB_SEARCH,
        "hallucination": GENERATE,
    },
)

app = workflow.compile()

# Write the diagram to the project root, whichever folder the program is started from.
with open(Path(__file__).resolve().parent.parent / "graph.png", "wb") as graph_image:
    graph_image.write(app.get_graph().draw_mermaid_png())
