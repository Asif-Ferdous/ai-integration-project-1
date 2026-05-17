# app.py - Streamlit UI for LegalMind AI RAG System
# Run with: streamlit run app.py

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA, StuffDocumentsChain, LLMChain, MapReduceDocumentsChain, ReduceDocumentsChain
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.schema import Document
import pdfplumber, re
from langchain.prompts import PromptTemplate

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# ─── Page config ─────────────────────────────────────────────
st.set_page_config(page_title="LegalMind AI", page_icon="⚖️", layout="wide")
st.title("⚖️ LegalMind AI")
st.caption("Ask questions about your legal documents. AI searches and answers with source citations.")

# ─── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    chunk_size    = st.slider("Chunk Size",      200, 2000, 1000,
                              help="Larger = keeps full legal sections intact. Recommended: 1000")
    chunk_overlap = st.slider("Chunk Overlap",     0,  300,  100,
                              help="Overlap between chunks so sections don't get cut.")
    k_results     = st.slider("Chunks to fetch",   1,   20,   10,
                              help="Used for normal similarity search. Surah/Section queries fetch ALL matching chunks automatically.")
    temperature   = st.slider("Temperature",     0.0,  1.0,  0.0,
                              help="0 = precise and factual (best for legal/Quran). Higher = more creative.")

    st.divider()
    st.subheader("📁 Search in documents")
    doc_files = os.listdir("documents") if os.path.exists("documents") else []
    if doc_files:
        selected_docs = st.multiselect(
            "Select documents to search:",
            options=doc_files,
            default=doc_files,
            help="Uncheck irrelevant documents to improve accuracy."
        )
        if len(selected_docs) < len(doc_files):
            st.info(f"🔍 Searching {len(selected_docs)} of {len(doc_files)} documents")
    else:
        selected_docs = []
        st.warning("No files found in /documents folder")

    st.divider()

    with st.expander("💡 How to ask better questions"):
        st.write("""
**Surah summary (fetches ALL chunks of that surah):**
- ✅ "Summarise Surah 18"
- ✅ "What is Surah Al-Kahf about?"
- ✅ "Give me full summary of surah 2"

**Legal sections:**
- ✅ "Summarise sections 168, 169, 170"
- ✅ "What does section 54 say about police powers?"

**General topics:**
- ✅ "What is the procedure for arrest without warrant?"
- ✅ "What themes are in surah ad-duha?"
        """)

    # Auto-rebuild if selected_docs changed
    if st.session_state.get("selected_docs") != selected_docs:
        for key in ["qa_chain", "vector_store", "all_chunks"]:
            if key in st.session_state:
                del st.session_state[key]

    if st.button("🔄 Reload documents", use_container_width=True):
        for key in ["qa_chain", "messages", "vector_store", "selected_docs", "all_chunks", "llm"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

# ─── Prompts ──────────────────────────────────────────────────

# Standard prompt (for normal similarity search)
STANDARD_PROMPT = PromptTemplate(
    template="""You are a research assistant helping with legal and religious documents.
Answer questions accurately using the context provided below.

RULES:
- If found in context, cite clearly:
  - Legal: mention Section number (e.g. "Under Section 54...")
  - Quran: mention Surah name and number (e.g. "In Surah Al-Kahf (18)...")
- If NOT in context but you know from general knowledge, label it:
  "⚠️ General knowledge (not in provided documents): ..."
- Never mix sources without labeling.
- Format with headings when covering multiple sections or surahs.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"]
)

# Map prompt — summarise each chunk individually
MAP_PROMPT = PromptTemplate(
    template="""You are summarising a portion of a legal or religious document.
Summarise the key points from this section clearly and concisely.
If it is from the Quran, mention the surah name/number if visible.
If it is a legal section, mention the section number.

Document portion:
{context}

Summary:""",
    input_variables=["context"]
)

# Reduce prompt — combine all chunk summaries into final answer
REDUCE_PROMPT = PromptTemplate(
    template="""You are a research assistant. Below are summaries of multiple portions 
of a document. Combine them into one comprehensive, well-structured answer.

RULES:
- Cite Surah names/numbers or Section numbers where mentioned.
- Use clear headings for different parts.
- If some parts were from general knowledge, label with ⚠️.
- Be thorough — this is a full summary request.

Summaries:
{context}

Original question: {question}

Final comprehensive answer:""",
    input_variables=["context", "question"]
)

# ─── Helper: extract Surah info from chunk text ──────────────
def extract_surah_info(text):
    """Try to extract Surah name and number from chunk text."""
    surah_num  = None
    surah_name = None

    m = re.search(r'S[uū]ra(?:h|t)?[\s\-]+([A-Za-z][A-Za-z\-\']+)', text, re.IGNORECASE)
    if m:
        surah_name = m.group(1).strip().title()

    m2 = re.search(r'\((\d{1,3})\)', text)
    if m2:
        surah_num = m2.group(1)

    if surah_name and surah_num:
        return f"Surah {surah_name} ({surah_num})", surah_num
    elif surah_name:
        return f"Surah {surah_name}", None
    elif surah_num:
        return f"Surah ({surah_num})", surah_num
    return None, None

# ─── Helper: detect if query is surah/section specific ───────
def detect_direct_query(question):
    """
    Returns ("surah", [numbers], names) or ("section", [numbers]) or None.
    Used to decide whether to bypass similarity search.
    """
    q = question.lower()

    # Surah number patterns: "surah 18", "surah eighteen", "al-kahf", "ad-duha"
    surah_num_match = re.findall(r'surah\s+(\d+)', q)
    if surah_num_match:
        return ("surah_num", [s.strip() for s in surah_num_match])

    # Surah name patterns: "surah al-kahf", "surah ad-duha", "al kahf"
    surah_name_match = re.findall(
        r'(?:surah\s+)?(?:al[\-\s]|ad[\-\s]|an[\-\s]|ar[\-\s]|as[\-\s]|at[\-\s]|az[\-\s])?([a-z][a-z\-\']{2,})',
        q
    )

    # Section number patterns: "section 54", "sections 168, 169", "sec 54"
    sec_match = re.findall(r'(?:section|sec)\.?\s*(\d+)', q)
    if sec_match:
        return ("section", [s.strip() for s in sec_match])

    return None

# ─── Helper: fetch chunks by surah number from all_chunks ────
def get_chunks_by_surah_num(surah_numbers, all_chunks):
    """Return all chunks whose surah_number metadata matches any of the given numbers."""
    matched = []
    for chunk in all_chunks:
        chunk_surah_num = chunk.metadata.get("surah_number", "")
        if chunk_surah_num and str(chunk_surah_num) in surah_numbers:
            matched.append(chunk)
    return matched

# ─── Helper: fetch chunks by section number ──────────────────
def get_chunks_by_section(section_numbers, all_chunks):
    """Return all chunks whose section metadata matches any of the given numbers."""
    matched = []
    for chunk in all_chunks:
        sec = chunk.metadata.get("section", "")
        if sec and str(sec) in section_numbers:
            matched.append(chunk)
    return matched

# ─── Helper: build reference label ───────────────────────────
def get_ref_label(src):
    name    = src.get("name", "Unknown")
    section = src.get("section", "")
    page    = src.get("page", "?")
    surah   = src.get("surah", "")

    if surah:
        return f"📄 **{name}** — {surah}"
    elif section and section != "0":
        return f"📄 **{name}** — Sec. {section}"
    else:
        return f"📄 **{name}** — p.{page}"

# ─── Helper: render compact references ───────────────────────
def render_references(sources, label="References"):
    seen_refs, ref_lines = set(), []
    for src in sources:
        ref = get_ref_label(src)
        if ref not in seen_refs:
            seen_refs.add(ref)
            ref_lines.append(ref)
    if ref_lines:
        with st.expander(f"📎 {label} ({len(ref_lines)})"):
            for ref in ref_lines:
                st.caption(ref)

# ─── Helper: run map-reduce over many chunks ─────────────────
def run_map_reduce(chunks, question, llm):
    """
    Summarise each chunk individually (map), then combine (reduce).
    Used when we have too many chunks for a single 'stuff' call.
    """
    # Map: summarise each chunk
    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        try:
            map_result = llm.invoke(
                MAP_PROMPT.format(context=chunk.page_content)
            )
            summary = map_result.content if hasattr(map_result, "content") else str(map_result)
            chunk_summaries.append(summary)
        except Exception:
            chunk_summaries.append(f"[Chunk {i+1} could not be summarised]")

    # Reduce: combine all summaries
    combined = "\n\n---\n\n".join(chunk_summaries)
    # If combined is still too long, truncate gracefully
    if len(combined) > 12000:
        combined = combined[:12000] + "\n\n[... additional content truncated due to length]"

    reduce_result = llm.invoke(
        REDUCE_PROMPT.format(context=combined, question=question)
    )
    return reduce_result.content if hasattr(reduce_result, "content") else str(reduce_result)

# ─── Build RAG chain ─────────────────────────────────────────
if "qa_chain" not in st.session_state:

    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        st.error("❌ GROQ_API_KEY not found. Add it to your .env file.")
        st.stop()

    if not os.path.exists("documents") or not doc_files:
        st.error("❌ No documents found in /documents folder.")
        st.stop()

    with st.spinner("🔄 Loading documents and building knowledge base..."):

        documents = []
        files_to_load = selected_docs if selected_docs else doc_files

        def load_pdf_by_section(filepath, filename):
            """Extract PDF text and split into one Document per legal section or Quran surah."""
            try:
                with pdfplumber.open(filepath) as pdf:
                    full_text = ""
                    for page in pdf.pages:
                        full_text += (page.extract_text() or "") + "\n"

                # Try legal section split first
                parts = re.split(r'(?=Sec\.\s+\d+[\.-])', full_text)

                # If only 1 part (no Sec. found), try Surah/chapter split
                if len(parts) <= 2:
                    parts = re.split(
                        r'(?=(?:S[uū]ra(?:h|t)?[\s\-]+[A-Z][a-zA-Z\-\']+|\bCHAPTER\b|\bSURAH\b))',
                        full_text
                    )

                docs = []
                for part in parts:
                    part = part.strip()
                    if len(part) < 30:
                        continue

                    # Legal section metadata
                    m = re.match(r'Sec\.\s+(\d+)', part)
                    sec_num = m.group(1) if m else "0"

                    # Surah metadata
                    surah_label, surah_num = extract_surah_info(part[:400])

                    docs.append(Document(
                        page_content=part,
                        metadata={
                            "source":       filename,
                            "section":      sec_num,
                            "page":         "—",
                            "surah":        surah_label or "",
                            "surah_number": surah_num or "",   # numeric string e.g. "18"
                        }
                    ))
                return docs
            except Exception as e:
                st.warning(f"Section-aware loading failed for {filename}, falling back. Error: {e}")
                return PyPDFLoader(filepath).load()

        for filename in files_to_load:
            filepath = os.path.join("documents", filename)
            try:
                if filename.endswith(".txt"):
                    docs = TextLoader(filepath, encoding="utf-8").load()
                elif filename.endswith(".pdf"):
                    docs = load_pdf_by_section(filepath, filename)
                else:
                    continue
                documents.extend(docs)
                st.write(f"  ✅ Loaded: {filename} → {len(docs)} sections/chunks")
            except Exception as e:
                st.warning(f"  ⚠️ Could not load {filename}: {e}")

        if not documents:
            st.error("❌ Could not load any documents.")
            st.stop()

        # Split only oversized chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\nSec.", "\nSec.", "\n\n", "\n", " ", ""]
        )
        final_chunks = []
        for doc in documents:
            if len(doc.page_content) > chunk_size * 2:
                split = text_splitter.split_documents([doc])
                # Propagate surah_number to sub-chunks so direct lookup still works
                for s in split:
                    s.metadata.setdefault("surah_number", doc.metadata.get("surah_number", ""))
                    s.metadata.setdefault("surah",        doc.metadata.get("surah", ""))
                    s.metadata.setdefault("section",      doc.metadata.get("section", "0"))
                final_chunks.extend(split)
            else:
                final_chunks.append(doc)
        chunks = final_chunks

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vector_store = FAISS.from_documents(chunks, embeddings)

        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=temperature,
            api_key=groq_key
        )

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k_results}
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": STANDARD_PROMPT}
        )

        st.session_state.qa_chain      = qa_chain
        st.session_state.vector_store  = vector_store
        st.session_state.all_chunks    = chunks          # store ALL chunks for direct lookup
        st.session_state.llm           = llm
        st.session_state.chunk_count   = len(chunks)
        st.session_state.doc_count     = len(documents)
        st.session_state.selected_docs = selected_docs

    st.success(
        f"✅ Ready — {st.session_state.doc_count} pages · "
        f"{st.session_state.chunk_count} chunks · "
        f"fetching top {k_results} per normal query · "
        f"ALL chunks fetched for surah/section summaries"
    )

# ─── Chat history ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_references(msg["sources"])

# ─── Chat input ───────────────────────────────────────────────
question = st.chat_input("Ask anything... e.g. 'Summarise Surah 18' or 'What does Section 54 say?'")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("⏳ Searching documents..."):
            try:
                # ── Build conversation context ──
                context_str = ""
                history = [m for m in st.session_state.messages if m["role"] != "system"]
                past_pairs = []
                for i in range(0, len(history) - 1, 2):
                    if i + 1 < len(history):
                        past_pairs.append((history[i]["content"], history[i+1]["content"]))
                if past_pairs:
                    context_str = "Previous conversation:\n"
                    for q, a in past_pairs[-2:]:
                        context_str += f"Q: {q}\nA: {a[:200]}...\n\n"

                enhanced_question = context_str + f"Current question: {question}" if context_str else question

                # ── Detect if this is a direct surah/section query ──
                direct = detect_direct_query(question)
                answer       = ""
                source_docs  = []
                retrieval_mode = "similarity"

                if direct and direct[0] == "surah_num":
                    # ── SMART MODE: fetch ALL chunks for this surah ──
                    surah_numbers = direct[1]
                    matched_chunks = get_chunks_by_surah_num(surah_numbers, st.session_state.all_chunks)

                    if matched_chunks:
                        retrieval_mode = f"direct_surah ({len(matched_chunks)} chunks)"
                        st.info(f"📖 Found {len(matched_chunks)} chunks for Surah {', '.join(surah_numbers)} — using full content")

                        # Use map-reduce if chunks > 6 (too many for single stuff call)
                        if len(matched_chunks) > 6:
                            answer = run_map_reduce(matched_chunks, question, st.session_state.llm)
                        else:
                            # Small enough — use normal stuff chain with all chunks
                            combined_text = "\n\n".join([c.page_content for c in matched_chunks])
                            if len(combined_text) > 10000:
                                combined_text = combined_text[:10000]
                            result = st.session_state.llm.invoke(
                                STANDARD_PROMPT.format(context=combined_text, question=question)
                            )
                            answer = result.content if hasattr(result, "content") else str(result)
                        source_docs = matched_chunks
                    else:
                        # Surah number not found in metadata — fall back to similarity
                        st.warning(f"⚠️ Surah {surah_numbers} not found in chunk metadata. Falling back to similarity search.")
                        result     = st.session_state.qa_chain.invoke({"query": enhanced_question})
                        answer     = result["result"]
                        source_docs = result["source_documents"]

                elif direct and direct[0] == "section":
                    # ── SMART MODE: fetch ALL chunks for this section ──
                    section_numbers = direct[1]
                    matched_chunks  = get_chunks_by_section(section_numbers, st.session_state.all_chunks)

                    if matched_chunks:
                        retrieval_mode = f"direct_section ({len(matched_chunks)} chunks)"
                        st.info(f"📋 Found {len(matched_chunks)} chunks for Section {', '.join(section_numbers)} — using full content")

                        if len(matched_chunks) > 6:
                            answer = run_map_reduce(matched_chunks, question, st.session_state.llm)
                        else:
                            combined_text = "\n\n".join([c.page_content for c in matched_chunks])
                            if len(combined_text) > 10000:
                                combined_text = combined_text[:10000]
                            result = st.session_state.llm.invoke(
                                STANDARD_PROMPT.format(context=combined_text, question=question)
                            )
                            answer = result.content if hasattr(result, "content") else str(result)
                        source_docs = matched_chunks
                    else:
                        st.warning(f"⚠️ Section {section_numbers} not found in chunk metadata. Falling back to similarity search.")
                        result      = st.session_state.qa_chain.invoke({"query": enhanced_question})
                        answer      = result["result"]
                        source_docs = result["source_documents"]

                else:
                    # ── NORMAL MODE: similarity search ──
                    result      = st.session_state.qa_chain.invoke({"query": enhanced_question})
                    answer      = result["result"]
                    source_docs = result["source_documents"]

                st.markdown(answer)

                # ── Deduplicate source docs ──
                seen, unique_sources = set(), []
                for doc in source_docs:
                    key = (doc.metadata.get("source", ""), doc.page_content[:80])
                    if key not in seen:
                        seen.add(key)
                        unique_sources.append(doc)

                sources = [{
                    "name":         os.path.basename(doc.metadata.get("source", "Unknown")),
                    "page":         doc.metadata.get("page", "?"),
                    "section":      doc.metadata.get("section", ""),
                    "surah":        doc.metadata.get("surah", ""),
                    "surah_number": doc.metadata.get("surah_number", ""),
                } for doc in unique_sources]

                render_references(sources)

                st.session_state.messages.append({
                    "role": "assistant", "content": answer, "sources": sources
                })

            except Exception as e:
                err = str(e)
                if "Connection" in err or "connection" in err:
                    st.error("❌ Connection error. Check your internet and GROQ_API_KEY.")
                elif "401" in err or "Authentication" in err:
                    st.error("❌ Invalid API key. Check GROQ_API_KEY in your .env file.")
                elif "429" in err or "RateLimit" in err:
                    st.error("❌ Too many requests. Wait 30 seconds and try again.")
                else:
                    st.error(f"❌ Error: {err}")
