import streamlit as st
import time
from src.rag_ollama.query import load_knowledge, get_llm_response

# Streamlit UI
st.set_page_config(page_title="Onboarding Assistant", page_icon="💬")
st.title("Learn about the fictional story of Aarav 💬")

# Load Knowledge Base (FAISS index and chunks)
with st.spinner("Loading..."):
    index, chunks = load_knowledge()

# Personalized greeting or onboarding tips
st.info("🧭 I'm your guide and I will help you explore and understand the journey of Aarav\n" \
"—a fictional character whose adventures, challenges, and discoveries you'll uncover.")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "system", 
        "content": ""}]

# Display chat history (skipping the system prompt)
for message in st.session_state.messages:
    if message["role"] != "system":
        role, content = message["role"], message["content"]
        with st.chat_message(role):
            st.markdown(content)

user_input = st.chat_input("Explore Aarav's journey...")

# Process and display response if there's input
if user_input:
    # Append user's message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate assistant's response with context
    # context = retrieve(user_input, k=5)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            assistant_response = get_llm_response(user_input, index, chunks)
            st.markdown(assistant_response)

    st.session_state.messages.append({"role": "assistant", "content": assistant_response})