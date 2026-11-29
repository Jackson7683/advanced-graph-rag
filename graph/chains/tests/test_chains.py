from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda, RunnableSequence

from graph.chains.generation import generation_chain
from graph.chains.retrieval_grader import GradeDocument, retrieval_grader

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
