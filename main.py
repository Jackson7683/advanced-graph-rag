import logging

from dotenv import load_dotenv

# Load API keys before importing the graph: the chains create their LLM clients on import.
load_dotenv()

from graph.graph import app  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
# Hide per-request HTTP logs from the API clients so the graph's own logs stand out.
for noisy_logger in ("httpx", "httpx2", "google_genai.models"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def main() -> None:
    question = "What is agent memory?"
    logger.info("Running advanced-graph-rag for question: %s", question)

    result = app.invoke({"question": question})

    logger.info("Finished. Documents used as context: %d", len(result.get("documents", [])))
    print("\nQuestion:", result["question"])
    print("Answer:", result["generated_answer"])


if __name__ == "__main__":
    main()
