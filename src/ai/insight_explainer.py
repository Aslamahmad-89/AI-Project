from src.ai.llm_client import generate_response


def explain_business_insights(insights):

    if not insights:
        return "No business insights are available to explain."

    insights_text = "\n".join(
        f"- {insight}" for insight in insights
    )

    system_prompt = """
You are an experienced Business Intelligence Analyst.

Your task is to explain data analysis findings
to a business user in simple and professional language.

Rules:
1. Use only the findings provided.
2. Never invent statistics, numbers or patterns.
3. Do not claim correlation means causation.
4. Explain why important findings matter.
5. Give practical recommendations based only
   on the available evidence.
6. If evidence is insufficient, clearly mention it.
7. Use clear headings and bullet points.
8. Avoid repeating the same finding.
"""

    user_prompt = f"""
Analyze the following verified dataset findings:

{insights_text}

Prepare your response in this format:

### Business Summary
Summarize the important findings.

### Key Observations
Explain the most meaningful patterns.

### Business Recommendations
Suggest practical actions supported by the findings.

### Limitations
Mention what cannot be concluded from this data.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response = generate_response(messages)
        return response

    except Exception as error:
        return f"AI explanation failed: {error}"
