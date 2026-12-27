
from src.ai.context_builder import (
    build_dataset_context,
    context_to_text
)

from src.ai.prompt_templates import build_messages

from src.ai.llm_client import generate_response


def answer_question(df, user_question):

    """
    Answers a user's question using the uploaded dataset
    and a local Large Language Model.
    """

    # Step 1: Validate user question
    if not isinstance(user_question, str) or not user_question.strip():
        return "Please enter a valid question."

    # Step 2: Validate dataset
    if df is None or df.empty:
        return "Please upload a valid dataset first."

    try:
        # Step 3: Build dataset context
        context = build_dataset_context(df)

        # Step 4: Convert context into text
        context_text = context_to_text(context)

        # Step 5: Build LLM messages
        messages = build_messages(
            user_question=user_question,
            dataset_context=context_text
        )

        # Step 6: Generate AI response
        response = generate_response(messages)

        return response

    except Exception as error:
        return f"Unable to process your question: {error}"
