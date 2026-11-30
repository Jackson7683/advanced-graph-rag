from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from graph.chains.llm import get_llm


prompt = ChatPromptTemplate.from_messages(
	[
		(
			"system",
			"You are an assistant for question-answering tasks. Use only the "
			"retrieved context to answer the question. If you don't know the "
			"answer from the context, just say you don't know. Keep your answer "
			"concise.",
		),
		("human", "Question: {question}\n\nContext:\n{context}"),
	]
)

llm = get_llm()

generation_chain = (
	{
		"question": lambda state: state["question"],
		"context": lambda state: "\n\n".join(
			document.page_content for document in state["documents"]
		),
	}
	| prompt
	| llm
	| StrOutputParser()
)
