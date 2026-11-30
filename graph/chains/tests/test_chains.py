from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue
import pytest
from langchain_core.runnables import RunnableLambda, RunnableSequence
from pydantic import ValidationError

from graph.chains.generation import generation_chain
from graph.chains.hallucination_grader import GradeHallucinations, hallucination_grader_chain
from graph.chains.retrieval_grader import GradeDocument, retrieval_grader
from graph.chains.router import RouterQuery, router_chain

QUESTION = "What is agent memory?"


def grader_with_fake_llm(is_relevant: bool, captured_prompts: list) -> RunnableSequence:
    """Return the real retrieval_grader chain with only the LLM call replaced.

    The real prompt (first step) and the bool-extraction step (last step) still run,
    so the test covers this project's logic without calling or paying for an LLM.
    """

    def fake_structured_llm(prompt: ChatPromptValue) -> GradeDocument:
        captured_prompts.append(prompt)
        return GradeDocument(is_relevant=is_relevant)

    return RunnableSequence(
        retrieval_grader.first,
        RunnableLambda(fake_structured_llm),
        retrieval_grader.last,
    )


def test_retrieval_grader_returns_true_for_relevant_document() -> None:
    document = "Short-term memory is in-context learning; long-term memory uses an external vector store."
    captured_prompts: list = []
    grader = grader_with_fake_llm(is_relevant=True, captured_prompts=captured_prompts)

    result = grader.invoke({"question": QUESTION, "document": document})

    assert result is True
    # The LLM received the system instructions plus the question and document.
    messages = captured_prompts[0].to_messages()
    assert [m.type for m in messages] == ["system", "human"]
    assert QUESTION in messages[1].content
    assert document in messages[1].content


def test_retrieval_grader_returns_false_for_irrelevant_document() -> None:
    document = "A recipe for sourdough bread: flour, water, salt and a starter."
    captured_prompts: list = []
    grader = grader_with_fake_llm(is_relevant=False, captured_prompts=captured_prompts)

    result = grader.invoke({"question": QUESTION, "document": document})

    assert result is False
    assert document in captured_prompts[0].to_messages()[1].content


def generation_with_fake_llm(answer: str, captured_prompts: list) -> RunnableSequence:
    """Return the real generation_chain with only the LLM call replaced.

    The real input mapping, prompt and StrOutputParser still run; the fake LLM
    records the prompt it receives and replies with a fixed AIMessage.
    """

    def fake_llm(prompt: ChatPromptValue) -> AIMessage:
        captured_prompts.append(prompt)
        return AIMessage(content=answer)

    input_mapping, chat_prompt, _llm, output_parser = generation_chain.steps
    return RunnableSequence(input_mapping, chat_prompt, RunnableLambda(fake_llm), output_parser)


def test_generation_chain_answers_from_retrieved_documents() -> None:
    documents = [
        Document(page_content="Short-term memory is in-context learning."),
        Document(page_content="Long-term memory uses an external vector store."),
    ]
    captured_prompts: list = []
    chain = generation_with_fake_llm("Agent memory is short- and long-term.", captured_prompts)

    result = chain.invoke({"question": QUESTION, "documents": documents})

    # StrOutputParser turns the model's message into a plain string.
    assert result == "Agent memory is short- and long-term."
    messages = captured_prompts[0].to_messages()
    assert [m.type for m in messages] == ["system", "human"]
    # The documents are joined in order, separated by a blank line, under the question.
    assert messages[1].content == (
        f"Question: {QUESTION}\n\nContext:\n"
        "Short-term memory is in-context learning.\n\n"
        "Long-term memory uses an external vector store."
    )


def test_generation_chain_with_no_documents_sends_empty_context() -> None:
    captured_prompts: list = []
    chain = generation_with_fake_llm("I don't know.", captured_prompts)

    result = chain.invoke({"question": QUESTION, "documents": []})

    assert result == "I don't know."
    messages = captured_prompts[0].to_messages()
    # The model is told to admit when the context doesn't contain the answer.
    assert "just say you don't know" in messages[0].content
    assert messages[1].content == f"Question: {QUESTION}\n\nContext:\n"


def hallucination_grader_with_fake_llm(is_grounded: bool, captured_prompts: list) -> RunnableSequence:
    """Return the real hallucination_grader_chain with only the LLM call replaced.

    The real input formatting, prompt and bool-extraction step still run; the fake
    structured LLM records the prompt it receives and returns a fixed grade.
    """

    def fake_structured_llm(prompt: ChatPromptValue) -> GradeHallucinations:
        captured_prompts.append(prompt)
        return GradeHallucinations(is_grounded=is_grounded)

    # Steps: input mapping, prompt, structured LLM (model + parser), bool extraction.
    steps = hallucination_grader_chain.steps
    input_mapping, prompt, to_bool = steps[0], steps[1], steps[-1]
    return RunnableSequence(input_mapping, prompt, RunnableLambda(fake_structured_llm), to_bool)


HALLUCINATION_DOCUMENTS = [
    Document(page_content="Short-term memory is in-context learning."),
    Document(page_content="Long-term memory uses an external vector store."),
]


def test_hallucination_grader_returns_true_for_grounded_answer() -> None:
    generation = "Long-term memory uses an external vector store."
    captured_prompts: list = []
    grader = hallucination_grader_with_fake_llm(is_grounded=True, captured_prompts=captured_prompts)

    result = grader.invoke({"documents": HALLUCINATION_DOCUMENTS, "generation": generation})

    assert result is True
    messages = captured_prompts[0].to_messages()
    assert [m.type for m in messages] == ["system", "human"]
    assert "hallucination grader" in messages[0].content
    # Documents reach the prompt as their text joined by blank lines, not as Python objects.
    assert messages[1].content == (
        "Documents:\n\n"
        "Short-term memory is in-context learning.\n\n"
        "Long-term memory uses an external vector store.\n\n"
        f"LLM-generated answer:\n\n{generation}"
    )


def test_hallucination_grader_returns_false_for_ungrounded_answer() -> None:
    generation = "Agent memory is stored on a blockchain."
    captured_prompts: list = []
    grader = hallucination_grader_with_fake_llm(is_grounded=False, captured_prompts=captured_prompts)

    result = grader.invoke({"documents": HALLUCINATION_DOCUMENTS, "generation": generation})

    assert result is False
    human_message = captured_prompts[0].to_messages()[1].content
    assert generation in human_message
    assert "Document(" not in human_message


def router_with_fake_llm(datasource: str, captured_prompts: list) -> RunnableSequence:
    """Return the real router_chain with only the LLM call replaced.

    The real prompt still runs; the fake structured LLM records the prompt it
    receives and returns a fixed RouterQuery.
    """

    def fake_structured_llm(prompt: ChatPromptValue) -> RouterQuery:
        captured_prompts.append(prompt)
        return RouterQuery(datasource=datasource)

    return RunnableSequence(router_chain.first, RunnableLambda(fake_structured_llm))


def test_router_routes_knowledge_base_question_to_vector_db() -> None:
    captured_prompts: list = []
    router = router_with_fake_llm("vector_db", captured_prompts)

    result = router.invoke({"question": QUESTION})

    assert isinstance(result, RouterQuery)
    assert result.datasource == "vector_db"
    messages = captured_prompts[0].to_messages()
    assert [m.type for m in messages] == ["system", "human"]
    # The model is told what the vector database covers and what both options are.
    assert "'web_search' or 'vector_db'" in messages[0].content
    assert "agent, prompt engineering" in messages[0].content
    assert messages[1].content == f"Question: {QUESTION}"


def test_router_routes_unrelated_question_to_web_search() -> None:
    question = "Who won the 2026 FIFA World Cup?"
    captured_prompts: list = []
    router = router_with_fake_llm("web_search", captured_prompts)

    result = router.invoke({"question": question})

    assert result.datasource == "web_search"
    assert captured_prompts[0].to_messages()[1].content == f"Question: {question}"


def test_router_query_rejects_unknown_datasource() -> None:
    # The Literal type stops a made-up route from reaching the graph.
    with pytest.raises(ValidationError):
        RouterQuery(datasource="google")
