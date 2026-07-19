# 📄 RAG-based PDF Processing & Semantic Search Pipeline

## 📌 Overview

This project is a Retrieval-Augmented Generation (RAG)-based document processing pipeline designed to process both **scanned** and **non-scanned** PDF documents.

The system automatically extracts text, images, and tables from PDF files, performs OCR on scanned documents, generates structured metadata, creates vector embeddings, stores them in a **Qdrant Vector Database**, and enables **semantic search** over the extracted content.

---

## ✨ Features

- Automatic handling of scanned and non-scanned PDF documents
- Text extraction from digital PDFs
- OCR-based text extraction for scanned PDFs
- English, Hindi, and Chinese OCR support
- Image extraction
- Table extraction
- Metadata generation
- Text chunking for RAG
- Vector embedding generation
- Qdrant Vector Database integration
- Semantic Search
- Incremental document processing
- Logging support

---

## 🏗️ Project Structure

```text
RAG/
│
├── Scanned/
│   ├── data/
│   ├── main.py
│   └── ...
│
├── non_scanned/
│   ├── data/
│   ├── main.py
│   └── ...
│
├── vector_db/
│   ├── chunking.py
│   ├── ingest.py
│   ├── qdrant_db.py
│   ├── search.py
│   └── ...
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Technologies Used

- Python
- EasyOCR
- PyMuPDF (fitz)
- pdfplumber
- Pandas
- OpenPyXL
- FastEmbed
- Qdrant
- Git
- GitHub

---

## 🔄 Pipeline Workflow

```text
                    PDF Documents
                          │
          ┌───────────────┴───────────────┐
          │                               │
   Non-Scanned PDFs               Scanned PDFs
          │                               │
          ▼                               ▼
   Text Extraction                 OCR Extraction
          │                               │
          └───────────────┬───────────────┘
                          │
                          ▼
            Image & Table Extraction
                          │
                          ▼
               Metadata Generation
                          │
                          ▼
                  Text Chunking
                          │
                          ▼
               Vector Embeddings
                          │
                          ▼
             Qdrant Vector Database
                          │
                          ▼
                 Semantic Search
```

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/IshikaChhikara/RAG.git
```

Move into the project directory:

```bash
cd RAG
```

Install all required dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Non-Scanned PDF Pipeline

```bash
python non_scanned/main.py
```

### Scanned PDF Pipeline

```bash
python Scanned/main.py
```

### Generate Embeddings

```bash
python vector_db/ingest.py
```

### Perform Semantic Search

```bash
python vector_db/search.py
```

---

## 📂 Output Structure

The extraction pipeline generates the following outputs:

```text
data/
│
├── extracted_raw/
│
├── cleaned/
│   ├── text.txt
│   ├── metadata.json
│   ├── images/
│   └── tables/
│
└── logs/
```

The generated embeddings are stored locally in the **Qdrant Vector Database**.

---

## 🚀 Future Enhancements

- Hybrid Search (Keyword + Semantic Search)
- Support for additional document formats
- Web-based user interface
- LLM-powered Question Answering
- Performance optimization for larger document collections

---

## 📚 Learning Outcomes

During this project, I gained hands-on experience with:

- PDF Processing
- OCR-based Document Extraction
- Metadata Generation
- Retrieval-Augmented Generation (RAG)
- Text Chunking
- Vector Embeddings
- Qdrant Vector Database
- Semantic Search
- Git & GitHub Workflow

---

## 👩‍💻 Author

**Ishika Chhikara**

---

⭐ If you found this project useful, feel free to star the repository.
