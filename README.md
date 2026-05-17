# ⚖️ LegalMind AI - RAG System

A powerful **Retrieval-Augmented Generation (RAG)** system that processes and analyzes legal documents and religious texts using state-of-the-art AI technologies.

## 📋 Overview

LegalMind AI enables intelligent document processing and question-answering by combining:
- **Vector Search** with FAISS for efficient document retrieval
- **LLM** powered by Groq for high-speed inference
- **Embeddings** from HuggingFace for semantic understanding
- **LangChain** for orchestration and chain management
- **Streamlit** for an intuitive web interface

Ask questions about your documents, and the system retrieves relevant content and provides accurate answers with source citations.

## 🚀 Features

- **Multi-Document Support**: Process both PDF and TXT files
- **Vector Database**: FAISS-based indexing for fast similarity search
- **Source Attribution**: Get citations showing where answers come from
- **Configurable Parameters**: Adjust chunk size, overlap, temperature, and more
- **Document Selection**: Choose which documents to search
- **Interactive UI**: Clean Streamlit interface for easy interaction

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM** | Groq (Ultra-fast inference) |
| **Embeddings** | HuggingFace Sentence Transformers |
| **Vector DB** | FAISS |
| **Orchestration** | LangChain |
| **UI Framework** | Streamlit |
| **Document Loading** | PyPDFLoader, TextLoader |

## 📦 Installation

### Prerequisites
- Python 3.8+
- Groq API Key ([Get one here](https://console.groq.com/keys))

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/Asif-Ferdous/ai-integration-project-1.git
   cd ai-integration-project-1
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   Create a `.env` file in the project root:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

5. **Add your documents**
   Place PDF or TXT files in the `documents/` folder

6. **Run the application**
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure

```
ai-integration-project-1/
├── app.py                 # Streamlit UI application
├── main.py               # Core RAG processing logic
├── requirements.txt      # Project dependencies
├── .env                  # Environment variables (API keys)
├── .gitignore           # Git ignore rules
├── documents/           # Place your PDF/TXT files here
├── faiss_index/         # Vector database storage
│   └── index.faiss
├── data/                # Additional data storage
└── README.md            # This file
```

## 🔧 Usage

### Web Interface (Recommended)
```bash
streamlit run app.py
```
- Open your browser to `http://localhost:8501`
- Configure settings in the sidebar (chunk size, temperature, etc.)
- Select documents to search
- Ask questions about your documents

### Command Line
```bash
python main.py
```
Processes documents and creates a FAISS vector index for retrieval.

## ⚙️ Configuration Options

| Option | Range | Default | Purpose |
|--------|-------|---------|---------|
| **Chunk Size** | 200-2000 | 1000 | Segment size for document splitting |
| **Chunk Overlap** | 0-300 | 100 | Overlap between chunks |
| **Chunks to Fetch** | 1-20 | 10 | Number of relevant chunks to retrieve |
| **Temperature** | 0.0-1.0 | 0.0 | LLM creativity (0=precise, 1=creative) |

## 📚 Dependencies

- `groq` - LLM API
- `langchain` - LLM orchestration
- `langchain-community` - Document loaders and vectorstores
- `langchain-groq` - Groq integration
- `langchain-huggingface` - HuggingFace embeddings
- `faiss-cpu` - Vector similarity search
- `sentence-transformers` - Embedding models
- `pypdf` - PDF processing
- `python-dotenv` - Environment configuration
- `streamlit` - Web interface

See `requirements.txt` for exact versions.

## 🎯 How RAG Works

1. **Document Ingestion**: Load documents (PDF/TXT)
2. **Chunking**: Split documents into manageable pieces
3. **Embedding**: Convert chunks to vector embeddings
4. **Indexing**: Store embeddings in FAISS for fast retrieval
5. **Query**: Convert user question to embedding
6. **Retrieval**: Find most similar document chunks
7. **Generation**: Pass context to LLM for answer generation
8. **Attribution**: Return answer with source citations

## 🔐 Security Notes

- ⚠️ Never commit `.env` file with API keys
- The `.gitignore` is configured to exclude sensitive files
- API keys are loaded from environment variables only
- Keep your Groq API key confidential

## 🚦 Getting Started

1. Get your Groq API key from [console.groq.com](https://console.groq.com/keys)
2. Clone this repository
3. Install requirements and create `.env` file
4. Add your documents to the `documents/` folder
5. Run `streamlit run app.py`
6. Start asking questions!

## 📝 Example Queries

- "What are the main points in this document?"
- "Summarize the legal implications of..."
- "Find all references to [specific term]"
- "How does this section relate to..."

## 🐛 Troubleshooting

### API Key Not Found
- Ensure `.env` file exists in the project root
- Check that `GROQ_API_KEY=your_key` is set correctly

### No Documents Found
- Create a `documents/` folder if it doesn't exist
- Add PDF or TXT files to the folder
- Restart the application

### Out of Memory
- Reduce `chunk_size` parameter
- Process fewer documents at once
- Use `faiss-gpu` for GPU acceleration (advanced)

## 📖 Learn More

- [Groq Documentation](https://console.groq.com/docs)
- [LangChain Documentation](https://python.langchain.com)
- [FAISS GitHub](https://github.com/facebookresearch/faiss)
- [Streamlit Documentation](https://docs.streamlit.io)

## 📄 License

This project is open source. Feel free to use, modify, and distribute as needed.

## 👤 Author

Created by Asif Ferdous

## 📧 Support

For issues, questions, or suggestions, please open an issue on GitHub.

---

**Happy RAG-ing! 🚀**
