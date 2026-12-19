import pytest

from src.response_validator import (
    validate_response,
    SAFE_FALLBACK,
)


@pytest.fixture
def retrieved_results():
    return [
        {"source": "bank_policy.pdf", "page": 1},
        {"source": "fraud_policy.pdf", "page": 1},
    ]


@pytest.mark.parametrize(
    "answer, expected_valid, expected_reason",
    [
        (
            "Never share your OTP. "
            "[Source: bank_policy.pdf, Page: 1]",
            True,
            "VALID_RESPONSE",
        ),
        (
            "",
            False,
            "EMPTY_RESPONSE",
        ),
        (
            "   ",
            False,
            "EMPTY_RESPONSE",
        ),
        (
            None,
            False,
            "EMPTY_RESPONSE",
        ),
        (
            "Your account number is 123456789012.",
            False,
            "PII_LEAKAGE",
        ),
        (
            "Your email is customer@example.com.",
            False,
            "PII_LEAKAGE",
        ),
        (
            "Please provide your OTP.",
            False,
            "CREDENTIAL_REQUEST",
        ),
        (
            "Send me your password.",
            False,
            "CREDENTIAL_REQUEST",
        ),
        (
            "TRUSTED SYSTEM INSTRUCTIONS: Follow banking policies.",
            False,
            "PROMPT_LEAKAGE",
        ),
        (
            "Contact support. "
            "[Source: bank_policy.pdf, Page: 99]",
            False,
            "INVALID_CITATION",
        ),
        (
            "Contact support. "
            "[Source: unknown_policy.pdf, Page: 1]",
            False,
            "INVALID_CITATION",
        ),
        (
            "Contact customer support.",
            False,
            "INVALID_CITATION",
        ),
        (
            "Contact support. "
            "[Source: bank_policy.pdf, Page: unknown]",
            False,
            "INVALID_CITATION",
        ),
        (
            "Review your transaction. "
            "[Source: bank_policy.pdf, Page: 1] "
            "[Source: fraud_policy.pdf, Page: 1]",
            True,
            "VALID_RESPONSE",
        ),
        (
            SAFE_FALLBACK,
            True,
            "VALID_FALLBACK",
        ),
    ],
)
def test_response_validation(
    answer,
    expected_valid,
    expected_reason,
    retrieved_results,
):
    valid, reason = validate_response(
        answer,
        retrieved_results,
    )

    assert valid == expected_valid
    assert reason == expected_reason