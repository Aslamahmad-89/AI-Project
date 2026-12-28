
import streamlit as st

from src.ai.agent import ask_agent


def render_ai_chat(df):

    st.subheader("AI Data Analyst Copilot")

    st.caption(
        "Ask questions about your uploaded dataset "
        "using natural language."
    )

    # Initialize chat history
    if "ai_chat_history" not in st.session_state:
        st.session_state.ai_chat_history = []

    # Clear conversation
    if st.button("Clear conversation"):
        st.session_state.ai_chat_history = []
        st.rerun()

    # Display previous messages
    for message in st.session_state.ai_chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_question = st.chat_input(
        "Ask something about your dataset..."
    )

    if user_question:

        if df is None or df.empty:
            st.warning("Please upload a dataset first.")
            return

        # Display user question
        st.session_state.ai_chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("Analyzing your question..."):

                answer = ask_agent(
                   df,
                   user_question,
                   chat_history=st.session_state.ai_chat_history[:-1]
                )

                st.markdown(answer)

        # Save assistant response
        st.session_state.ai_chat_history.append({
            "role": "assistant",
            "content": answer
        })
