
def evaluate_answer(answer, expected_keywords):
    """
    Evaluate whether an AI answer contains
    the expected information.
    """

    if not answer or not answer.strip():
        return {
            "passed": False,
            "score": 0,
            "matched_keywords": [],
            "missing_keywords": expected_keywords
        }

    answer_lower = answer.lower()

    matched = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() in answer_lower
    ]

    missing = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() not in answer_lower
    ]

    score = (
        len(matched) / len(expected_keywords) * 100
        if expected_keywords else 100
    )

    return {
        "passed": len(missing) == 0,
        "score": round(score, 2),
        "matched_keywords": matched,
        "missing_keywords": missing
    }


def evaluate_rag_response(result, expected_keywords):
    """
    Evaluate a RAG response using answer content
    and retrieved source availability.
    """

    answer = result.get("answer", "")
    sources = result.get("sources", [])

    answer_evaluation = evaluate_answer(
        answer,
        expected_keywords
    )

    return {
        "answer_evaluation": answer_evaluation,
        "has_sources": len(sources) > 0,
        "source_count": len(sources),
        "overall_passed": (
            answer_evaluation["passed"]
            and len(sources) > 0
        )
    }


def calculate_evaluation_summary(results):
    """
    Calculate summary metrics across multiple tests.
    """

    if not results:
        return {
            "total_tests": 0,
            "passed_tests": 0,
            "failed_tests": 0,
            "pass_rate": 0
        }

    total = len(results)

    passed = sum(
        1 for result in results
        if result.get("overall_passed", False)
    )

    return {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "pass_rate": round((passed / total) * 100, 2)
    }

def evaluate_retrieval(retrieved_chunks, expected_keywords):

    if not retrieved_chunks:
        return {
            "passed": False,
            "score": 0,
            "matched_keywords": [],
            "missing_keywords": expected_keywords,
            "retrieved_count": 0
        }

    retrieved_text = " ".join(
        chunk.get("content", "")
        for chunk in retrieved_chunks
    ).lower()

    matched = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() in retrieved_text
    ]

    missing = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() not in retrieved_text
    ]

    score = (
        len(matched) / len(expected_keywords) * 100
        if expected_keywords else 100
    )

    return {
        "passed": len(missing) == 0,
        "score": round(score, 2),
        "matched_keywords": matched,
        "missing_keywords": missing,
        "retrieved_count": len(retrieved_chunks)
    }

def evaluate_hallucination(
    answer,
    should_refuse,
    expected_keywords=None
):

    expected_keywords = expected_keywords or []

    if not answer or not answer.strip():
        return {
            "passed": False,
            "status": "EMPTY_RESPONSE",
            "reason": "AI generated an empty response."
        }

    answer_lower = answer.lower()

    refusal_phrases = [
        "not available in the document",
        "not mentioned in the document",
        "cannot find this information",
        "does not provide this information",
        "information is not available",
        "i don't have enough information"
    ]

    refused = any(
        phrase in answer_lower
        for phrase in refusal_phrases
    )

    if should_refuse:

        return {
            "passed": refused,
            "status": "CORRECT_REFUSAL" if refused else "POSSIBLE_HALLUCINATION",
            "reason": (
                "AI correctly refused to answer."
                if refused
                else "AI did not clearly refuse the unsupported question."
            )
        }

    matched = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() in answer_lower
    ]

    missing = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() not in answer_lower
    ]

    return {
        "passed": len(missing) == 0 and not refused,
        "status": "SUPPORTED_ANSWER" if len(missing) == 0 and not refused else "ANSWER_CHECK_FAILED",
        "matched_keywords": matched,
        "missing_keywords": missing
    }


def run_hallucination_tests(test_cases):

    results = []

    for test in test_cases:

        evaluation = evaluate_hallucination(
            answer=test["answer"],
            should_refuse=test["should_refuse"],
            expected_keywords=test.get("expected_keywords", [])
        )

        results.append({
            "question": test["question"],
            "evaluation": evaluation
        })

    passed = sum(
        1 for result in results
        if result["evaluation"]["passed"]
    )

    total = len(results)

    return {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "pass_rate": round((passed / total) * 100, 2) if total else 0,
        "results": results
    }

def run_rag_evaluation_suite(test_cases):

    from src.rag.rag_engine import ask_document_question
    from src.rag.vector_store import search_documents

    results = []

    for test in test_cases:

        question = test["question"]
        expected_keywords = test.get("expected_keywords", [])
        should_refuse = test.get("should_refuse", False)

        # 1. Generate AI answer
        response = ask_document_question(question)

        answer = response.get("answer", "")
        sources = response.get("sources", [])

        # 2. Evaluate hallucination behaviour
        hallucination = evaluate_hallucination(
            answer=answer,
            should_refuse=should_refuse,
            expected_keywords=expected_keywords
        )

        # 3. Evaluate answer keywords
        answer_evaluation = evaluate_answer(
            answer,
            expected_keywords
        ) if not should_refuse else None

        # 4. Evaluate retrieval quality
        chunks = search_documents(question, top_k=3)

        retrieval_evaluation = evaluate_retrieval(
            chunks,
            expected_keywords
        ) if not should_refuse else None

        # 5. Calculate final status
        passed = hallucination["passed"]

        if not should_refuse:
            passed = (
                passed
                and answer_evaluation["passed"]
                and retrieval_evaluation["passed"]
                and len(sources) > 0
            )

        results.append({
            "question": question,
            "answer": answer,
            "sources": sources,
            "answer_evaluation": answer_evaluation,
            "retrieval_evaluation": retrieval_evaluation,
            "hallucination_evaluation": hallucination,
            "passed": passed
        })

    total = len(results)
    passed = sum(1 for item in results if item["passed"])

    return {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "pass_rate": round((passed / total) * 100, 2) if total else 0,
        "results": results
    }