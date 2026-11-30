import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from pydantic import BaseModel, Field

from graph.chains.llm import get_structured_llm

class GradeAnswer(BaseModel):
    """Binary grade returned for a generated answer."""

    is_helpful: bool = Field(
        description="True if the answer is helpful, otherwise False"
    )

structured_llm_grader = get_structured_llm(GradeAnswer)

system_prompt = """
                You are an answer grader for a retrieval-augmented question answering system.
                You are given a question and a generated answer. Your task is to determine if the answer addressed the question 
                """

answer_grader_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human",
     "Question:\n\n{question}\n\nGenerated Answer:\n\n{generated_answer}\n\n"),
])

answer_grader_chain: RunnableSequence = answer_grader_prompt | structured_llm_grader 