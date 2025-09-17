import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from decouple import config


# Initialize LLM
llm = ChatOpenAI(
    temperature=0.7,
    model="gpt-3.5-turbo",
    api_key=config("OPENAI_API_KEY")
)

# Streamlit page setup
st.set_page_config(page_title="ChatBot for Customer Support", page_icon="🤖", layout="centered")
st.title("ChatBot for Customer Support 🤖")
st.write("Ask questions related to customer support and get instant responses!")
st.write("Examples: 'How do I reset my password?', 'What is the return policy?', 'How can I track my order?'")

# --- Session state for storing chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []   # list of {"role": "user/assistant", "content": "..."}
if "history" not in st.session_state:
    st.session_state.history =  ChatMessageHistory()   # only the text for LangChain's history


# Define prompt with history placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful customer support assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Runnable with history management
conversation = RunnableWithMessageHistory(
    runnable=prompt | llm,
    get_session_history=lambda session_id: st.session_state.history,
    input_messages_key="input",
    history_messages_key="history",
)

# --- Display previous messages ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Handle new user input ---
if user_input := st.chat_input("Type your message here..."):
    # Save & display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Invoke model
    response = conversation.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": "default"}}
    )

    # Save & display assistant message
    st.session_state.messages.append({"role": "assistant", "content": response.content})
    with st.chat_message("assistant"):
        st.markdown(response.content)
