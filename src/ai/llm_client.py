
from ollama import chat


MODEL_NAME = "qwen2.5:3b"


def generate_response(messages):
    """
    Sends conversation messages to the local LLM
    and returns the generated response.
    """

    try:
        response = chat(
            model=MODEL_NAME,
            messages=messages
        )

        return response.message.content

    except Exception as error:
        return (
            "Unable to connect to the AI model. "
            f"Please check whether Ollama is running. Details: {error}"
        )


def test_connection():
    """
    Checks whether the local LLM is responding.
    """

    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant."
        },
        {
            "role": "user",
            "content": "Explain Generative AI in two simple sentences."
        }
    ]

    return generate_response(messages)
