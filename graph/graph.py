import logging
from pathlib import Path

from langgraph.graph import END, StateGraph

from graph.consts import (
	GENERATE,
	GRADE_DOCUMENTS,
	RETRIEVE,
	WEB_SEARCH,
)
from graph.nodes import generate, grade_documents, retrieve, web_search
from graph.state import GraphState

logger = logging.getLogger(__name__)


def decide_to_generate(state: GraphState) -> str:
	if state.get("should_web_search"):
		logger.info("Routing to %s because web search is needed", WEB_SEARCH)
		return WEB_SEARCH
	logger.info("Routing to %s because web search is not needed", GENERATE)
	return GENERATE


workflow = StateGraph(GraphState)
workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)
workflow.add_node(WEB_SEARCH, web_search)
workflow.add_node(GENERATE, generate)

workflow.set_entry_point(RETRIEVE)
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
	GRADE_DOCUMENTS,
	decide_to_generate,
	{WEB_SEARCH: WEB_SEARCH, GENERATE: GENERATE},
)
workflow.add_edge(WEB_SEARCH, GENERATE)
workflow.add_edge(GENERATE, END)

app = workflow.compile()

# Write the diagram to the project root, whichever folder the program is started from.
with open(Path(__file__).resolve().parent.parent / "graph.png", "wb") as graph_image:
	graph_image.write(app.get_graph().draw_mermaid_png())
