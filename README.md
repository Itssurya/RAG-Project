# Local RAG System

A Python-based Retrieval-Augmented Generation (RAG) system that allows you to process PDF documents and ask questions about their content locally, without requiring external API calls.

## 🚀 Features

- **Local Processing**: All operations run locally using sentence transformers
- **PDF Support**: Extract text from PDF documents and create searchable chunks
- **Vector Search**: Use FAISS for efficient similarity search
- **Interactive Q&A**: Ask questions about your PDF content in real-time
- **Page References**: Get approximate page numbers for retrieved information
- **No External APIs**: Completely offline operation

## 📁 Project Structure

```
Rag/
├── guide_and_code/
│   ├── rag/
│   │   ├── pdf-vector.py      # PDF processing and vector creation
│   │   ├── question-vector.py # Question answering system
│   │   ├── chunks.pkl         # Saved text chunks (generated)
│   │   ├── vectors.index      # FAISS vector index (generated)
│   │   └── venv/              # Virtual environment
│   ├── code_explanation.txt   # Detailed code walkthrough
│   └── rag_embeddings_guide.html
└── README.md                  # This file
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd Rag
   ```

2. **Set up virtual environment**:
   ```bash
   cd guide_and_code/rag
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install faiss-cpu sentence-transformers PyPDF2 numpy
   ```

## 📖 Usage

### Step 1: Process Your PDF

1. **Update the PDF path** in `pdf-vector.py`:
   ```python
   pdf_file = "/path/to/your/document.pdf"  # Update this path
   ```

2. **Run the PDF processor**:
   ```bash
   python pdf-vector.py
   ```

   This will:
   - Extract text from your PDF
   - Create overlapping chunks (500 chars, 400 char step)
   - Generate embeddings using `all-MiniLM-L6-v2` model
   - Save the vector index and chunks to files

### Step 2: Ask Questions

1. **Start the Q&A system**:
   ```bash
   python question-vector.py
   ```

2. **Interactive Commands**:
   - Ask any question about your PDF content
   - Type `info` to see database statistics
   - Type `bye`, `quit`, `exit`, or `q` to exit

## 🔧 How It Works

### PDF Processing (`pdf-vector.py`)
1. **Text Extraction**: Uses PyPDF2 to extract text from PDF pages
2. **Chunking**: Creates overlapping chunks (500 characters with 400-character steps)
3. **Embedding Generation**: Uses sentence-transformers to create vector embeddings
4. **Index Creation**: Builds a FAISS index for fast similarity search
5. **Data Persistence**: Saves chunks and vectors to `chunks.pkl` and `vectors.index`

### Question Answering (`question-vector.py`)
1. **Query Processing**: Converts questions to vector embeddings
2. **Similarity Search**: Uses FAISS to find most relevant chunks
3. **Context Building**: Retrieves top-k most similar chunks with page references
4. **Response Generation**: Returns context from relevant chunks

## 📊 Technical Details

- **Embedding Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **Chunk Size**: 500 characters with 400-character overlap
- **Search Algorithm**: FAISS IndexFlatIP (Inner Product)
- **Top-k Results**: 3 most similar chunks by default

## 🎯 Example Usage

```bash
# Process a PDF
python pdf-vector.py
# Output: ✅ Vector database created successfully!

# Ask questions
python question-vector.py
# ❓ Your question: What is machine learning?
# 🤖 Answer: Based on the most relevant chunks...
```

## 📝 Configuration

You can modify these parameters in `pdf-vector.py`:

```python
chunk_size = 500      # Size of each text chunk
step = 400           # Overlap between chunks
top_k = 3            # Number of chunks to retrieve
```

## 🔍 Troubleshooting

- **"Vector database not found"**: Run `pdf-vector.py` first to create the database
- **Memory issues**: Reduce chunk size or use a smaller embedding model
- **PDF extraction issues**: Ensure your PDF contains extractable text (not scanned images)

## 📚 Dependencies

- `faiss-cpu`: Vector similarity search
- `sentence-transformers`: Text embeddings
- `PyPDF2`: PDF text extraction
- `numpy`: Numerical operations
- `pickle`: Data serialization

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source. Feel free to use and modify as needed.

## 🙏 Acknowledgments

- [FAISS](https://github.com/facebookresearch/faiss) for vector search
- [Sentence Transformers](https://www.sbert.net/) for embeddings
- [PyPDF2](https://pypdf2.readthedocs.io/) for PDF processing
