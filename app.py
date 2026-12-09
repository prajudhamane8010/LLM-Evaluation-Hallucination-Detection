import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from datetime import datetime
from evaluator import evaluate_answer
from rag import index_documents, retrieve_context
from storage import init_db, save_evaluation, get_history
from reports import make_pdf_report

st.set_page_config(page_title="LLM Evaluation Lab", page_icon="🔎", layout="wide")
init_db()

st.title("🔎 LLM Evaluation & Hallucination Detection")
st.caption("Evaluate relevance, grounding, faithfulness and hallucination risk — with optional local Ollama support.")

with st.sidebar:
    st.header("⚙️ Settings")
    ollama_url = st.text_input("Ollama URL", "http://localhost:11434")
    model = st.text_input("Ollama model", "llama3.2:1b")
    use_llm = st.toggle("Use Ollama for evaluation explanation", value=False)
    st.info("Basic evaluation works without an API key or internet. Ollama is optional.")

tab_eval, tab_rag, tab_history, tab_about = st.tabs(
    ["🧪 Evaluate answer", "📚 RAG document test", "🗂️ History", "ℹ️ About"]
)

with tab_eval:
    st.subheader("Evaluate an AI-generated answer")
    question = st.text_area("Question", placeholder="What is photosynthesis?")
    context = st.text_area("Reference context (ground truth)", placeholder="Paste trusted information here...")
    answer = st.text_area("AI answer", placeholder="Paste the answer you want to evaluate...")
    if st.button("Evaluate answer", type="primary", use_container_width=True):
        if not question.strip() or not answer.strip():
            st.error("Please enter both a question and an AI answer.")
        else:
            result = evaluate_answer(question, context, answer)
            st.session_state["last_result"] = result
            save_evaluation(question, answer, result)
            st.rerun()

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        st.subheader("Evaluation results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Relevance", f'{result["relevance"]}/100')
        c2.metric("Faithfulness", f'{result["faithfulness"]}/100' if result["faithfulness"] is not None else "N/A")
        c3.metric("Grounding", "Yes" if result["grounded"] else "No")
        c4.metric("Hallucination risk", result["risk"])
        st.progress(result["relevance"] / 100, text="Question-answer relevance")
        st.write("**Explanation:**", result["explanation"])
        if result["unsupported"]:
            st.warning("Potentially unsupported terms or claims: " + ", ".join(result["unsupported"]))
        else:
            st.success("No obvious unsupported terms were detected by the basic checker.")
        st.caption("Scores are heuristic screening signals, not proof of factual correctness.")
        pdf = make_pdf_report(result)
        st.download_button("⬇️ Download evaluation report (PDF)", pdf,
                           file_name="llm_evaluation_report.pdf", mime="application/pdf")

with tab_rag:
    st.subheader("Test retrieval grounding with your own documents")
    st.write("Upload PDF or TXT files. The app extracts text, splits it into chunks, and retrieves relevant passages.")
    uploads = st.file_uploader("Upload documents", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Build document index", disabled=not uploads):
        docs = []
        for f in uploads:
            docs.append((f.name, f.getvalue()))
        chunks = index_documents(docs)
        st.session_state["rag_chunks"] = chunks
        st.success(f"Indexed {len(chunks)} text chunks.")
    rag_question = st.text_input("Ask a question about the uploaded documents")
    if st.button("Retrieve relevant context"):
        chunks = st.session_state.get("rag_chunks", [])
        if not chunks:
            st.warning("Upload documents and build the index first.")
        elif not rag_question.strip():
            st.warning("Enter a question first.")
        else:
            retrieved = retrieve_context(rag_question, chunks)
            st.session_state["retrieved"] = retrieved
    retrieved = st.session_state.get("retrieved", [])
    if retrieved:
        combined = "\n\n".join(x["text"] for x in retrieved)
        st.markdown("**Retrieved passages**")
        for i, item in enumerate(retrieved, 1):
            with st.expander(f'Passage {i} — {item["source"]} (similarity {item["score"]:.2f})'):
                st.write(item["text"])
        st.text_area("Copy this context into the evaluator above", combined, height=150)
        st.caption("Retrieval uses TF-IDF similarity locally; it is a lightweight baseline, not a production vector database.")

with tab_history:
    st.subheader("Past evaluations")
    history = get_history()
    if history:
        df = pd.DataFrame(history, columns=["ID", "Created", "Question", "Answer", "Relevance", "Faithfulness", "Risk"])
        st.dataframe(df, use_container_width=True, hide_index=True)
        chart_df = df[["ID", "Relevance"]].copy()
        st.plotly_chart(px.line(chart_df, x="ID", y="Relevance", title="Relevance scores over time"), use_container_width=True)
        st.download_button("Export history as CSV", df.to_csv(index=False).encode("utf-8"),
                           "evaluation_history.csv", "text/csv")
    else:
        st.info("No evaluations saved yet. Run an evaluation to create history.")

with tab_about:
    st.markdown("""
    ### What this project evaluates
    - **Relevance:** lexical overlap between the question and answer.
    - **Faithfulness:** overlap between reference context and answer.
    - **Grounding:** whether the answer has measurable support in the supplied context.
    - **Hallucination risk:** a heuristic risk label based on grounding and faithfulness.

    ### Important limitation
    This starter uses transparent, lightweight heuristics. It cannot establish truth or reliably understand every paraphrase. For stronger evaluation, integrate an LLM judge and benchmark it against human-labelled examples.
    """)
