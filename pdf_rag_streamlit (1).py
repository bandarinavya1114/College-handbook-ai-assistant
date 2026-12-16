"""Streamlit PDF RAG app using LangChain, FAISS and Gemini.

Run: streamlit run pdf_rag_streamlit.py
Dependencies: streamlit langchain-core langchain-community langchain-text-splitters
              langchain-google-genai faiss-cpu pypdf
"""
import os
import tempfile
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="PDF RAG Question Answering", page_icon="📄")
st.title("📄 PDF Question Answering with RAG")
st.caption("Upload a PDF, build a FAISS index, and ask questions grounded in its pages.")

secret_key = os.getenv("GOOGLE_API_KEY", "")
try:
    secret_key = secret_key or st.secrets.get("GOOGLE_API_KEY", "")
except (FileNotFoundError, KeyError):
    pass
api_key = st.sidebar.text_input("Gemini API key", value=secret_key, type="password")
model_name = st.sidebar.text_input("Gemini chat model", value="gemini-3.5-flash-lite")
st.sidebar.caption("If the model is unavailable for your key, enter a supported model name.")
uploaded_file = st.file_uploader("Upload a text-based PDF", type=["pdf"])

if not uploaded_file:
    st.info("Upload a PDF to begin.")
    st.stop()
if not api_key:
    st.warning("Enter your Gemini API key in the sidebar.")
    st.stop()

# Cache the index in the current Streamlit session; rebuild if the PDF or key changes.
file_bytes = uploaded_file.getvalue()
import hashlib
index_id = hashlib.sha256(file_bytes + api_key.encode()).hexdigest()

if st.button("Build / rebuild PDF index", type="primary"):
    st.session_state.pop("rag_index", None)

if st.session_state.get("rag_index_id") != index_id:
    st.session_state.pop("rag_index", None)

if "rag_index" not in st.session_state:
    with st.spinner("Reading PDF, splitting pages, and creating embeddings..."):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(file_bytes)
                temp_path = tmp.name
            documents = PyPDFLoader(temp_path).load()
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_documents(documents)
            chunks = [doc for doc in chunks if doc.page_content.strip()]
            if not chunks:
                st.error("No selectable text found. Try an OCR-processed PDF.")
                st.stop()
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001", google_api_key=api_key
            )
            store = FAISS.from_documents(chunks, embeddings)
            st.session_state.rag_index = store
            st.session_state.rag_index_id = index_id
            st.session_state.page_count = len(documents)
            st.session_state.chunk_count = len(chunks)
        except Exception as exc:
            st.error(f"Could not create index: {exc}")
            st.stop()
        finally:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)

st.success(f"Indexed {st.session_state.page_count} pages into {st.session_state.chunk_count} chunks.")
question = st.text_input("Ask a question", value="What is the minimum attendance requirement?")

if st.button("Get answer"):
    if not question.strip():
        st.warning("Enter a question first.")
        st.stop()
    try:
        retriever = st.session_state.rag_index.as_retriever(search_kwargs={"k": 3})
        llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)
        prompt = ChatPromptTemplate.from_template(
            "You answer questions using ONLY the context below. "
            "If the answer is not in the context, say 'Answer not found in the PDF.' "
            "Do not use outside knowledge or invent facts.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

        def format_docs(docs):
            return "\n\n".join(
                f"[Page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs
            )

        # LCEL retrieves once and carries the same documents into the answer and source display.
        chain = (
            {"docs": retriever, "question": RunnablePassthrough()}
            | RunnablePassthrough.assign(context=lambda x: format_docs(x["docs"]))
            | RunnablePassthrough.assign(
                answer=(
                    {"context": lambda x: x["context"], "question": lambda x: x["question"]}
                    | prompt | llm | StrOutputParser()
                )
            )
        )
        with st.spinner("Retrieving context and generating answer..."):
            result = chain.invoke(question.strip())
        st.subheader("Answer")
        st.write(result["answer"])
        st.subheader("Retrieved source pages")
        pages = sorted({d.metadata.get("page", 0) + 1 for d in result["docs"]})
        st.write(", ".join(map(str, pages)))
        st.caption("These are retrieved pages, not independently verified answer citations.")
        for doc in result["docs"]:
            page = doc.metadata.get("page", 0) + 1
            with st.expander(f"Page {page} · retrieved passage"):
                st.write(doc.page_content)
    except Exception as exc:
        st.error(f"Question answering failed: {exc}")
        st.info("Check your API key, model availability, and API quota.")
