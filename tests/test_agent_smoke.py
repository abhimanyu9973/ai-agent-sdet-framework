from pydantic import BaseModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ExactMatchMetric
from deepeval import assert_test


class AgentResponse(BaseModel):
    intent: str
    confidence: float
    reply: str


def test_agent_schema_and_exact_match():
    # 1. Validate structured JSON output from an AI agent using Pydantic
    raw_output = {
        "intent": "order_status",
        "confidence": 0.96,
        "reply": "Your order #402 is out for delivery.",
    }
    parsed = AgentResponse(**raw_output)
    assert parsed.confidence >= 0.85

    # 2. Run a deterministic DeepEval assertion (no API key needed)
    test_case = LLMTestCase(
        input="Where is order #402?",
        actual_output=parsed.reply,
        expected_output="Your order #402 is out for delivery.",
    )
    assert_test(test_case, [ExactMatchMetric()])
