from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


class GradeDocument(BaseModel):
    """A binary relevance grade for one retrieved document."""

    is_relevant: bool = Field(
        description="True if the document is relevant to the original question, otherwise False"
    )


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)
structured_grader = llm.with_structured_output(GradeDocument)

retrieval_grader_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a grader deciding whether a retrieved document is relevant to a question.
Do not rely on exact wording. Judge whether the document contains keywords or semantic meaning that relate to the question.
Return True only when the document is relevant; otherwise return False.""",
        ),
        (
            "human",
            "Original question:\n{question}\n\nRetrieved document:\n{document}",
        ),
    ]
)

retrieval_grader = (
    retrieval_grader_prompt
    | structured_grader
    | RunnableLambda(lambda grade: grade.is_relevant)
)
