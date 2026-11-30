from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from pydantic import BaseModel, Field

from graph.chains.llm import get_structured_llm

class RouterQuery(BaseModel):
    """Route the user query to appropriate datasource."""

    datasource: Literal["web_search", "vector_db"] = Field(
        description="The datasource to use for answering the question. Options are 'web_search' or 'vector_db'."
    )

structured_llm_router = get_structured_llm(RouterQuery)

router_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a router that decides which datasource to use for answering a question. 
            You have two options: 'web_search' or 'vector_db',
            the vector database contains documents with information about agent, prompt engineering and adversiarial attacks. 
            The web search can be used to find more information about any topic when question is not related what's stored in the vector database.
            Choose the most appropriate datasource based on the question. Return only the datasource name without any explanation.
            """,
        ),
        ("human", "Question: {question}"),
    ]
)

router_chain: RunnableSequence = router_prompt | structured_llm_router
    