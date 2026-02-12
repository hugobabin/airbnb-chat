import asyncio

import nest_asyncio
import streamlit as st

from main import agent

nest_asyncio.apply()

st.title("AirbnbChat")

st.session_state.agent = agent

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input(
    "Où souhaitez-vous partir? Combien êtes-vous? De quand à quand?"
):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    response = asyncio.run(
        st.session_state.agent.ainvoke(
            {"messages": [{"role": "user", "content": prompt}]},
            {"configurable": {"thread_id": "1"}},
        ),
    )

    assistant_response = response.get("messages")[-1].content
    st.markdown(assistant_response)

    st.session_state.messages.append(
        {"role": "assistant", "content": assistant_response},
    )
