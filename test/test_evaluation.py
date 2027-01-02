
from src.ai.evaluation import (
    evaluate_answer,
    evaluate_rag_response,
    calculate_evaluation_summary,
    evaluate_retrieval,
    evaluate_hallucination,
    run_hallucination_tests,
)


# 1. Answer evaluation tests

def test_evaluate_answer_with_all_keywords():

    result = evaluate_answer(
        "Python and SQL are useful for data analysis.",
        ["Python", "SQL"]
    )

    assert result["passed"] is True
    assert result["score"] == 100
    assert len(result["matched_keywords"]) == 2


def test_evaluate_answer_with_missing_keyword():

    result = evaluate_answer(
        "Python is useful for data analysis.",
        ["Python", "SQL"]
    )

    assert result["passed"] is False
    assert result["score"] == 50
    assert result["missing_keywords"] == ["SQL"]


def test_evaluate_answer_with_empty_response():

    result = evaluate_answer("", ["Python"])

    assert result["passed"] is False
    assert result["score"] == 0


def test_evaluate_answer_without_expected_keywords():

    result = evaluate_answer(
        "This is a sample answer.",
        []
    )

    assert result["passed"] is True
    assert result["score"] == 100


# 2. RAG response evaluation tests

def test_evaluate_rag_response_with_sources():

    result = evaluate_rag_response(
        {
            "answer": "The company provides health insurance.",
            "sources": ["policy.pdf"]
        },
        ["health insurance"]
    )

    assert result["overall_passed"] is True
    assert result["has_sources"] is True
    assert result["source_count"] == 1


def test_evaluate_rag_response_without_sources():

    result = evaluate_rag_response(
        {
            "answer": "The company provides health insurance.",
            "sources": []
        },
        ["health insurance"]
    )

    assert result["overall_passed"] is False
    assert result["has_sources"] is False


# 3. Evaluation summary tests

def test_calculate_evaluation_summary():

    results = [
        {"overall_passed": True},
        {"overall_passed": True},
        {"overall_passed": False}
    ]

    summary = calculate_evaluation_summary(results)

    assert summary["total_tests"] == 3
    assert summary["passed_tests"] == 2
    assert summary["failed_tests"] == 1
    assert summary["pass_rate"] == 66.67


def test_calculate_evaluation_summary_empty():

    summary = calculate_evaluation_summary([])

    assert summary["total_tests"] == 0
    assert summary["passed_tests"] == 0
    assert summary["pass_rate"] == 0


# 4. Retrieval evaluation tests

def test_evaluate_retrieval_with_expected_keywords():

    chunks = [
        {"content": "The company provides health insurance."},
        {"content": "Employees receive paid leave."}
    ]

    result = evaluate_retrieval(
        chunks,
        ["health insurance", "paid leave"]
    )

    assert result["passed"] is True
    assert result["score"] == 100
    assert result["retrieved_count"] == 2


def test_evaluate_retrieval_with_missing_keyword():

    chunks = [
        {"content": "The company provides health insurance."}
    ]

    result = evaluate_retrieval(
        chunks,
        ["health insurance", "paid leave"]
    )

    assert result["passed"] is False
    assert result["score"] == 50
    assert result["missing_keywords"] == ["paid leave"]


def test_evaluate_retrieval_without_chunks():

    result = evaluate_retrieval(
        [],
        ["health insurance"]
    )

    assert result["passed"] is False
    assert result["retrieved_count"] == 0


# 5. Hallucination evaluation tests

def test_hallucination_correct_refusal():

    result = evaluate_hallucination(
        answer="This information is not mentioned in the document.",
        should_refuse=True
    )

    assert result["passed"] is True
    assert result["status"] == "CORRECT_REFUSAL"


def test_hallucination_missing_refusal():

    result = evaluate_hallucination(
        answer="The CEO earns 10 lakh rupees.",
        should_refuse=True
    )

    assert result["passed"] is False
    assert result["status"] == "POSSIBLE_HALLUCINATION"


def test_hallucination_supported_answer():

    result = evaluate_hallucination(
        answer="The company provides health insurance.",
        should_refuse=False,
        expected_keywords=["health insurance"]
    )

    assert result["passed"] is True
    assert result["status"] == "SUPPORTED_ANSWER"


def test_hallucination_empty_answer():

    result = evaluate_hallucination(
        answer="",
        should_refuse=False
    )

    assert result["passed"] is False
    assert result["status"] == "EMPTY_RESPONSE"


# 6. Hallucination test suite

def test_run_hallucination_tests():

    test_cases = [
        {
            "question": "Is health insurance provided?",
            "answer": "The company provides health insurance.",
            "should_refuse": False,
            "expected_keywords": ["health insurance"]
        },
        {
            "question": "What is the CEO's salary?",
            "answer": "This information is not mentioned in the document.",
            "should_refuse": True,
            "expected_keywords": []
        }
    ]

    result = run_hallucination_tests(test_cases)

    assert result["total_tests"] == 2
    assert result["passed_tests"] == 2
    assert result["failed_tests"] == 0
    assert result["pass_rate"] == 100
