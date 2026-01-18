import streamlit as st
import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- Configuration ---
DB_PATH = "./ChromaDB"

# Page Config
st.set_page_config(page_title="Local RAG Chatbot", layout="wide")
st.title("🤖 Local RAG with Llama 3.2 & Chroma")


# --- Load Resources (Cached for performance) ---
@st.cache_resource
def load_rag_pipeline():
    # 1. Load Embedding Model
    embedding_model = OllamaEmbeddings(model="mxbai-embed-large")

    # 2. Load Existing ChromaDB
    if not os.path.exists(DB_PATH):
        return None, "Database not found. Please run ingest.py first."

    vector_db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding_model,
        collection_name="local_rag_collection"
    )

    # 3. Setup Retriever
    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}  # Retrieve top 5 relevant chunks
    )

    # 4. Setup LLM
    # In app.py

    llm = ChatOllama(
        model="llama3.2:3b",
        temperature=0.3,
        # INCREASE THIS: Default is 2048.
        # 8192 is usually enough for RAG, but Llama3.2 supports up to 128000.
        num_ctx=8192
    )

    # 5. Setup Chain
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer, say that you "
        "don't know. Keep the answer concise."
        "\n\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return rag_chain, "Success"


# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Main Logic ---
rag_chain, status = load_rag_pipeline()

if status != "Success":
    st.error(status)
else:
    # User Input
    if prompt := st.chat_input("Ask about your datasets..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate Response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = rag_chain.invoke({"input": prompt})
                answer = response['answer']
                st.markdown(answer)

        # Add assistant message to history
        st.session_state.messages.append({"role": "assistant", "content": answer})