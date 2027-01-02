def evaluate_answer(answer, expected_keywords):
    """
    Evaluate whether an AI answer contains expected information.
    """

    expected_keywords = expected_keywords or []

    if not isinstance(answer, str) or not answer.strip():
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
    Evaluate a RAG response using answer quality and source availability.
    """

    result = result or {}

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
    Calculate evaluation metrics across multiple tests.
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
    """
    Evaluate whether retrieved document chunks contain
    the expected information.
    """

    expected_keywords = expected_keywords or []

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
    """
    Basic rule-based evaluation of hallucination behaviour.

    Note: This is a baseline check, not a guarantee of factual accuracy.
    """

    expected_keywords = expected_keywords or []

    if not isinstance(answer, str) or not answer.strip():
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
        "i don't have enough information",
        "not enough information",
        "unable to find this information",
        "the provided documents do not mention",
        "cannot answer based on the provided context"
    ]

    refused = any(
        phrase in answer_lower
        for phrase in refusal_phrases
    )

    if should_refuse:

        return {
            "passed": refused,
            "status": (
                "CORRECT_REFUSAL"
                if refused
                else "POSSIBLE_HALLUCINATION"
            ),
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

    passed = len(missing) == 0 and not refused

    return {
        "passed": passed,
        "status": (
            "SUPPORTED_ANSWER"
            if passed
            else "ANSWER_CHECK_FAILED"
        ),
        "matched_keywords": matched,
        "missing_keywords": missing
    }


def run_hallucination_tests(test_cases):
    """
    Run predefined hallucination test cases.
    """

    results = []

    for test in test_cases:

        try:
            evaluation = evaluate_hallucination(
                answer=test.get("answer", ""),
                should_refuse=test.get("should_refuse", False),
                expected_keywords=test.get("expected_keywords", [])
            )

            results.append({
                "question": test.get("question", ""),
                "evaluation": evaluation
            })

        except Exception as error:

            results.append({
                "question": test.get("question", ""),
                "evaluation": {
                    "passed": False,
                    "status": "EVALUATION_ERROR",
                    "reason": str(error)
                }
            })

    total = len(results)

    passed = sum(
        1 for result in results
        if result["evaluation"].get("passed", False)
    )

    return {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "pass_rate": round(
            (passed / total) * 100, 2
        ) if total else 0,
        "results": results
    }


def run_rag_evaluation_suite(
    test_cases,
    workspace_id="default"
):
    """
    Complete RAG evaluation pipeline.

    Evaluates:
    1. AI answer generation
    2. Hallucination/refusal behaviour
    3. Answer keyword coverage
    4. Document retrieval quality
    5. Source availability

    Workspace ID is passed to maintain document isolation.
    """

    from src.rag.rag_engine import ask_document_question
    from src.rag.vector_store import (
        search_documents,
        validate_workspace
    )

    validate_workspace(workspace_id)

    results = []

    for test in test_cases:

        question = test.get("question", "")
        expected_keywords = test.get("expected_keywords", [])
        should_refuse = test.get("should_refuse", False)

        if not question.strip():

            results.append({
                "question": question,
                "answer": "",
                "sources": [],
                "answer_evaluation": None,
                "retrieval_evaluation": None,
                "hallucination_evaluation": {
                    "passed": False,
                    "status": "INVALID_QUESTION",
                    "reason": "Question cannot be empty."
                },
                "passed": False
            })

            continue

        try:

            # 1. Generate AI answer using the selected workspace
            response = ask_document_question(
                question,
                top_k=3,
                workspace_id=workspace_id
            )

            answer = response.get("answer", "")
            sources = response.get("sources", [])

            # 2. Evaluate hallucination/refusal behaviour
            hallucination = evaluate_hallucination(
                answer=answer,
                should_refuse=should_refuse,
                expected_keywords=expected_keywords
            )

            # 3. Evaluate answer keyword coverage
            answer_evaluation = None

            if not should_refuse:
                answer_evaluation = evaluate_answer(
                    answer,
                    expected_keywords
                )

            # 4. Evaluate document retrieval quality
            retrieval_evaluation = None

            if not should_refuse:

                chunks = search_documents(
                    question,
                    top_k=3,
                    workspace_id=workspace_id
                )

                retrieval_evaluation = evaluate_retrieval(
                    chunks,
                    expected_keywords
                )

            # 5. Calculate final test status
            if should_refuse:

                passed = hallucination["passed"]

            else:

                passed = (
                    hallucination["passed"]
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

        except Exception as error:

            results.append({
                "question": question,
                "answer": "",
                "sources": [],
                "answer_evaluation": None,
                "retrieval_evaluation": None,
                "hallucination_evaluation": {
                    "passed": False,
                    "status": "EVALUATION_ERROR",
                    "reason": str(error)
                },
                "passed": False
            })

    # 6. Final evaluation summary
    total = len(results)

    passed = sum(
        1 for item in results
        if item["passed"]
    )

    return {
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": total - passed,
        "pass_rate": round(
            (passed / total) * 100, 2
        ) if total else 0,
        "results": results
    }