"""Chain for checking whether an answer is grounded in retrieved documents."""

import logging
from typing import List, Union

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from graph.chains.llm import get_structured_llm

logger = logging.getLogger(__name__)


class GradeHallucinations(BaseModel):
    """Binary grade returned for a generated answer."""

    is_grounded: bool = Field(
        description="True if the answer is grounded in the documents, otherwise False"
    )


# Use Gemini as the independent grader (see graph/chains/llm.py). Temperature 0 makes
# binary grading deterministic and, therefore, easier to debug and reproduce.
structured_llm_grader = get_structured_llm(GradeHallucinations)

# Role prompt: the grader compares the generated answer only against the supplied
# documents. It must not use outside knowledge or add an explanation.
system_prompt = """You are a hallucination grader for a retrieval-augmented question answering system.

Determine whether the answer is grounded in the documents.
An answer is grounded only if its factual claims are supported by the documents.

Give a binary grade:
- True: the answer is fully supported by the documents
- False: the answer contains unsupported, contradicted, or hallucinated facts

Give the grade only. Do not include any explanation."""

hallucination_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    (
        "human",
        "Documents:\n\n{documents}\n\nLLM-generated answer:\n\n{generation}",
    ),
])


def format_documents(documents: Union[str, List[Document]]) -> str:
    """Join Document contents with blank lines, as the generation chain does.

    Without this, a list of Documents would reach the prompt as Python object text
    (e.g. "[Document(metadata=..., page_content=...)]").
    """
    if isinstance(documents, str):
        return documents
    return "\n\n".join(document.page_content for document in documents)


# LangChain Expression Language (LCEL) chain modeled after the retrieval grader:
# format inputs -> prompt -> Gemini -> GradeHallucinations -> bool.
# Input: {"documents": List[Document] | str, "generation": str}
# Output: True if the answer is grounded in the documents, otherwise False.
hallucination_grader_chain = (
    {
        "documents": lambda inputs: format_documents(inputs["documents"]),
        "generation": lambda inputs: inputs["generation"],
    }
    | hallucination_prompt
    | structured_llm_grader
    | RunnableLambda(lambda grade: grade.is_grounded)
)

logger.debug("Initialized the Gemini hallucination/grading chain")
