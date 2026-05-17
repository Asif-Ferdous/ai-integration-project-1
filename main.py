# main.py - Project 1: RAG Q&A System
import os
import traceback
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader, PyPDFLoader

# FIX: Use new langchain-huggingface package instead of deprecated langchain_community.embeddings
# Run this if you haven't yet: pip install langchain-huggingface
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    # Fallback to old import if new package not installed yet
    from langchain_community.embeddings import HuggingFaceEmbeddings

# Load environment variables from .env file
load_dotenv()

# ========== STARTUP CHECK: Verify API key is loaded ==========
groq_key = os.getenv("GROQ_API_KEY")
if not groq_key:
    print("❌ GROQ_API_KEY not found in .env file!")
    print("   Make sure your .env file exists and contains: GROQ_API_KEY=your_key_here")
    exit(1)
else:
    print(f"✅ API key loaded (ends with: ...{groq_key[-6:]})\n")

# ========== STEP 1: Load and preprocess documents ==========
print("📂 Loading and preprocessing documents...")
documents = []

for filename in os.listdir('documents'):
    if filename.endswith('.txt'):
        filepath = os.path.join('documents', filename)
        loader = TextLoader(filepath, encoding='utf-8')
        docs = loader.load()
        documents.extend(docs)
        print(f"  ✅ Loaded {len(docs)} page(s) from {filename}")
    elif filename.endswith('.pdf'):
        filepath = os.path.join('documents', filename)
        loader = PyPDFLoader(filepath)
        docs = loader.load()
        documents.extend(docs)
        print(f"  ✅ Loaded {len(docs)} page(s) from {filename}")

# FIX 1: This print was incorrectly indented inside the elif block — now correctly outside the loop
print(f"\n📊 Total pages loaded: {len(documents)}\n")

# ========== STEP 2: Split documents into chunks ==========
print("✂️  Splitting documents into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

chunks = text_splitter.split_documents(documents)
print(f"  Total chunks created: {len(chunks)}\n")

# ========== STEP 3: Create embeddings ==========
print("🧠 Creating embeddings...")
print("  (First run downloads the model — takes a few seconds)\n")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ========== STEP 4: Build FAISS vector store ==========
print("🗄️  Building FAISS vector store...")
vector_store = FAISS.from_documents(chunks, embeddings)
print(f"  ✅ Vector database created with {len(chunks)} embeddings\n")

vector_store.save_local("faiss_index")
print("  💾 Saved to disk as 'faiss_index'\n")

# ========== STEP 5: Initialize LLM and Retriever ==========
print("🤖 Initializing Groq LLM...")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})
print("  ✅ Groq LLM and Retriever ready\n")

# ========== STEP 6: Build RAG chain ==========
print("⛓️  Creating RetrievalQA (RAG) chain...\n")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# ========== STEP 7: Interactive Q&A loop ==========
print("=" * 60)
print("🎯 RAG Q&A System Ready!")
print("=" * 60)
print("  Type 'exit' to quit")
print("  Type 'history' to see past questions")
print("  Type 'clear' to reset conversation memory\n")

conversation_history = []

while True:
    question = input("❓ Ask a question: ").strip()

    if not question:
        continue

    if question.lower() == "exit":
        print("👋 Goodbye!")
        break

    # FIX 2: Added useful commands
    if question.lower() == "history":
        if not conversation_history:
            print("  No history yet.\n")
        else:
            print("\n📜 Conversation History:")
            for i, (q, a) in enumerate(conversation_history, 1):
                print(f"  {i}. Q: {q}")
                print(f"     A: {a[:120]}...\n")
        continue

    if question.lower() == "clear":
        conversation_history = []
        print("  🧹 Conversation memory cleared.\n")
        continue

    try:
        print("\n⏳ Searching and generating answer...\n")

        # Build context from last 2 exchanges
        context = ""
        if conversation_history:
            context = "Previous conversation:\n"
            for q, a in conversation_history[-2:]:
                context += f"Q: {q}\nA: {a[:150]}...\n\n"

        enhanced_question = context + f"Current question: {question}"

        # FIX 3: Use .invoke() instead of deprecated .__call__()
        result = qa_chain.invoke({"query": enhanced_question})

        answer = result["result"]
        source_docs = result["source_documents"]

        conversation_history.append((question, answer))

        # Display answer
        print("📝 Answer:")
        print("-" * 60)
        print(answer)
        print("-" * 60)

        # FIX 4: Deduplicate sources before displaying
        seen_sources = set()
        unique_sources = []
        for doc in source_docs:
            key = (doc.metadata.get('source', 'Unknown'), doc.page_content[:80])
            if key not in seen_sources:
                seen_sources.add(key)
                unique_sources.append(doc)

        print("\n📎 Sources:")
        for i, doc in enumerate(unique_sources, 1):
            source_name = os.path.basename(doc.metadata.get('source', 'Unknown'))
            page = doc.metadata.get('page', '?')
            print(f"  {i}. {source_name}  (page {page})")
            print(f"     {doc.page_content[:120]}...")

        print()

    except Exception as e:
        print(f"❌ Error: {str(e)}\n")