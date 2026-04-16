## Search Engine with tools and agents

## importing libraries
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun,DuckDuckGoSearchRun
from langchain_community.utilities import ArxivAPIWrapper,WikipediaAPIWrapper
from langchain.agents import initialize_agent,AgentType
from langchain.callbacks import StreamlitCallbackHandler

load_dotenv()

## wrapper tools
api_wiki = WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=250)
wiki_wrap = WikipediaQueryRun(api_wrapper=api_wiki)

api_arxiv = ArxivAPIWrapper(top_k_results=1,doc_content_chars_max=250)
arxiv_wrap = ArxivQueryRun(api_wrapper=api_arxiv)

search = DuckDuckGoSearchRun(name="search")

## stream lit interface

st.title("🔎 LangChain - Chat with search")
"""
In this example, we're using `StreamlitCallbackHandler` to display the thoughts and actions of an agent in an interactive Streamlit app.
Try more LangChain 🤝 Streamlit Agent examples at [github.com/langchain-ai/streamlit-agent](https://github.com/langchain-ai/streamlit-agent).
"""

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your Groq api key",type="password")

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role" : "assistant","content":"Hi, I'm a chat bot who can search the web. How can I help you?"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg['role']).write(msg['content'])

if prompt:= st.chat_input("what is Machine Learning? "):
    st.session_state.messages.append({"role":"user","content":prompt})
    st.chat_message("user").write(prompt)

    llm = ChatGroq(model="llama-3.1-8b-instant",groq_api_key = api_key,streaming=True)

    tools = [search,wiki_wrap,arxiv_wrap]

    search_agent = initialize_agent(tools,llm,agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,handle_parsing_erros=True)

    with st.chat_message("assistant"):
        st_cb = StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
        response = search_agent.run(prompt,callbacks=[st_cb])
        st.session_state.messages.append({"role":"assistant","content":response})
        st.write(response)
