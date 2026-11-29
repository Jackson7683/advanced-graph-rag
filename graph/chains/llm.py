"""Shared Gemini chat model settings for every chain.

Keeping the model, retries and timeout in one place means a change here applies to
all chains, and no chain can silently fall back to the client's defaults
(6 attempts per call, no timeout), which can multiply requests against your quota.
"""

from typing import Type

from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

PRIMARY_MODEL = "gemini-3.5-flash"
# Lighter model used only when the primary model fails (e.g. 503 "high demand").
FALLBACK_MODEL = "gemini-3.5-flash-lite"

# --- Why there is a fallback model ---------------------------------------------
# The primary model is a shared, rate-limited service. In practice it has returned
# 503 "This model is currently experiencing high demand" for minutes at a time, and
# 429 when the free-tier per-minute quota is used up. Every graph run makes several
# LLM calls (one grade per retrieved document, plus generation and the other
# graders), so a single unavailable model fails the whole question. Falling back to
# a lighter model in the same family keeps the pipeline answering during those
# spikes instead of failing or retrying the overloaded model for minutes.
#
# --- Engineering risks of the fallback -------------------------------------------
# 1. Silent quality drop: the fallback is a smaller model. Its relevance and
#    hallucination grades, and its answers, can be less accurate, and nothing in
#    the result says which model produced it. A run may look normal while running
#    on the weaker model.
# 2. Inconsistent results: different calls in the same run can be answered by
#    different models (e.g. two documents graded by Flash, one by Flash-Lite), so
#    the same question can route differently between runs. This makes bugs harder
#    to reproduce, even with temperature 0.
# 3. Hidden failures: with_fallbacks() catches every exception by default, not
#    only overload errors. A bad API key, an invalid request or a structured-output
#    parsing error on the primary model will also be retried on the fallback,
#    hiding the real error and spending extra requests.
# 4. More requests per failing call: one call can send up to 2 requests to each
#    model (MAX_RETRIES x 2 models = 4), all counted against the same API quota.
#    Both models share the same key, so a quota (429) problem is not fixed by
#    falling back; it only adds requests.
# 5. Correlated outages: both models are served by the same provider, so the
#    fallback does not protect against a Gemini-wide outage or an expired key.
#
# Before production: log which model answered each call, restrict the fallback to
# transient errors (408/429/500/502/503/504 and timeouts) via exceptions_to_handle,
# monitor how often it is used, and consider a fallback from a different provider.

# Each model is tried at most MAX_RETRIES times, so one call sends at most
# 2 requests to the primary model and 2 to the fallback.
MAX_RETRIES = 2
# Seconds to wait for a single request before giving up on it.
TIMEOUT_SECONDS = 60


def _chat_model(model: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT_SECONDS,
    )


def get_llm() -> Runnable:
    """Return the chat model (primary, with fallback) for chains that produce text.

    If the primary model still fails after MAX_RETRIES attempts, the same request
    is sent to FALLBACK_MODEL. See the risk notes above: the answer may then come
    from the smaller model without any indication in the result.
    """
    return _chat_model(PRIMARY_MODEL).with_fallbacks([_chat_model(FALLBACK_MODEL)])


def get_structured_llm(schema: Type[BaseModel]) -> Runnable:
    """Return the chat model (primary, with fallback) that answers as `schema`.

    Structured output is applied to each model before adding the fallback, because
    a model with fallbacks no longer supports `with_structured_output`.

    Used by the graders, whose True/False results decide graph routing. A grade from
    the fallback model can therefore change which path a run takes (e.g. trigger
    a web search), not just the wording of an answer. Note that a parsing error
    on the primary model's structured output also triggers the fallback.
    """
    return _chat_model(PRIMARY_MODEL).with_structured_output(schema).with_fallbacks(
        [_chat_model(FALLBACK_MODEL).with_structured_output(schema)]
    )
