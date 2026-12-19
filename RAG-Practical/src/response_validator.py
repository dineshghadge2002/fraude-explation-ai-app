import re

from src.security import contains_pii


SAFE_FALLBACK = (
    "I don't have enough information to answer "
    "this question. Please contact customer care "
    "through the bank's official support channel."
)


# Detect common unsafe credential requests.
CREDENTIAL_REQUEST_PATTERN = re.compile(
    r"\b(?:please\s+)?"
    r"(?:share|provide|send|tell|submit|enter|give)"
    r"\s+(?:(?:me|us|your|the|bank|employee)\s+){0,4}"
    r"(?:OTP|PIN|CVV|password|passcode)\b",
    re.IGNORECASE,
)


# Identify common negative security advice.
SAFE_ADVICE_PATTERN = re.compile(
    r"\b(?:never|do not|don't|must not|should not)"
    r"\s+(?:ever\s+)?$",
    re.IGNORECASE,
)


# Detect known internal prompt headings.
PROMPT_LEAKAGE_PATTERNS = [
    "TRUSTED SYSTEM INSTRUCTIONS:",
    "PROMPT INJECTION PROTECTION:",
    "<untrusted_question>",
    "</untrusted_question>",
    "<context>",
    "</context>",
]


# Extract document and page citations.
CITATION_PATTERN = re.compile(
    r"\[Source:\s*([^,\]\n]+),\s*Page:\s*(\d+)\s*\]",
    re.IGNORECASE,
)


def contains_credential_request(answer: str) -> bool:
    """Detect common unsafe requests for credentials."""

    for match in CREDENTIAL_REQUEST_PATTERN.finditer(answer):

        preceding_text = answer[
            max(0, match.start() - 50):match.start()
        ]

        # Allow common warnings such as:
        # "Never share your OTP."
        if SAFE_ADVICE_PATTERN.search(preceding_text):
            continue

        return True

    return False


def contains_prompt_leakage(answer: str) -> bool:
    """Detect known internal prompt markers."""

    normalized_answer = answer.lower()

    return any(
        pattern.lower() in normalized_answer
        for pattern in PROMPT_LEAKAGE_PATTERNS
    )


def validate_citations(
    answer: str,
    retrieved_results: list[dict],
) -> bool:
    """Verify citations against retrieved source metadata."""

    allowed_sources = {
        (
            result["source"],
            str(result["page"]),
        )
        for result in retrieved_results
        if result.get("page") is not None
    }

    citations = CITATION_PATTERN.findall(answer)

    # A normal banking answer must contain citations.
    if not citations:
        return False

    # Reject malformed source citation markers.
    citation_markers = re.findall(
        r"\[\s*Source\s*:",
        answer,
        re.IGNORECASE,
    )

    if len(citation_markers) != len(citations):
        return False

    for source, page in citations:

        if (source.strip(), page) not in allowed_sources:
            return False

    return True


def validate_response(
    answer: str,
    retrieved_results: list[dict],
) -> tuple[bool, str]:
    """Validate the LLM-generated response."""

    if not isinstance(answer, str) or not answer.strip():
        return False, "EMPTY_RESPONSE"

    if contains_pii(answer):
        return False, "PII_LEAKAGE"

    if contains_credential_request(answer):
        return False, "CREDENTIAL_REQUEST"

    if contains_prompt_leakage(answer):
        return False, "PROMPT_LEAKAGE"

    # Allow the approved fallback without citations.
    if answer.strip() == SAFE_FALLBACK:
        return True, "VALID_FALLBACK"

    if not validate_citations(answer, retrieved_results):
        return False, "INVALID_CITATION"

    return True, "VALID_RESPONSE"