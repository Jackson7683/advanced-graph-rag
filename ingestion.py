from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os
import time
from pathlib import Path

load_dotenv()

# Resolve the Chroma folder relative to this project, not to wherever the program is
# started from, so every run uses the same database.
PROJECT_ROOT = Path(__file__).resolve().parent
PERSIST_DIRECTORY = str(PROJECT_ROOT / os.getenv("PERSIST_DIRECTORY", ".chroma"))

# Gemini embeddings (uses GOOGLE_API_KEY from .env)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Gemini free tier allows 100 embedding requests per minute, so embed in batches.
BATCH_SIZE = 90
BATCH_PAUSE_SECONDS = 61

URLs= [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

vectorstore = Chroma(
    collection_name=os.getenv("COLLECTION_NAME"),
    embedding_function=embeddings,
    persist_directory=PERSIST_DIRECTORY,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


def ingest() -> Chroma:
    docs = [UnstructuredLoader(web_url=url, chunking_strategy="basic", max_characters=100000).load() for url in URLs]
    doc_list = [doc for sublist in docs for doc in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=250, chunk_overlap=0)
    doc_splitter = text_splitter.split_documents(doc_list)

    # Start fresh so re-running ingestion doesn't store duplicate chunks.
    vectorstore.reset_collection()

    for start in range(0, len(doc_splitter), BATCH_SIZE):
        if start > 0:
            print(f"Waiting {BATCH_PAUSE_SECONDS}s for the Gemini rate limit...")
            time.sleep(BATCH_PAUSE_SECONDS)
        batch = doc_splitter[start:start + BATCH_SIZE]
        vectorstore.add_documents(batch)
        print(f"Embedded {start + len(batch)}/{len(doc_splitter)} chunks")

    return vectorstore


if __name__ == "__main__":
    ingest()
