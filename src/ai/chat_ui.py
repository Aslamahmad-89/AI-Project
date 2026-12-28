import streamlit as st

from src.ai.agent import ask_agent


def render_ai_chat(df):

    st.subheader("AI Data Analyst Copilot")

    st.caption(
        "Ask questions about your uploaded dataset "
        "and generate charts using natural language."
    )

    # Initialize chat history
    if "ai_chat_history" not in st.session_state:
        st.session_state.ai_chat_history = []

    # Clear conversation
    if st.button("Clear conversation"):

        st.session_state.ai_chat_history = []
        st.rerun()

    # Display previous messages and charts
    for i, message in enumerate(st.session_state.ai_chat_history):

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("chart") is not None:

                st.plotly_chart(
                    message["chart"],
                    use_container_width=True,
                    key=f"history_chart_{i}"
                )

    # Chat input
    user_question = st.chat_input(
        "Ask something about your dataset..."
    )

    if user_question:

        if df is None or df.empty:
            st.warning("Please upload a dataset first.")
            return

        # Save and display user question
        st.session_state.ai_chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("Analyzing your question..."):

                response = ask_agent(
                    df,
                    user_question,
                    chat_history=st.session_state.ai_chat_history[:-1]
                )

                answer = response["answer"]
                chart = response["chart"]

                st.markdown(answer)

                # Display generated chart
                if chart is not None:

                    st.plotly_chart(
                        chart,
                        use_container_width=True,
                        key=f"new_chart_{len(st.session_state.ai_chat_history)}"
                    )

        # Save assistant response and chart
        st.session_state.ai_chat_history.append({
            "role": "assistant",
            "content": answer,
            "chart": chart
        })