#  RAG Pipeline with LangChain + ChromaDB

A minimal RAG (Retrieval Augmented Generation) pipeline that answers questions from a custom knowledge base.

##  How it works

##  Tech Stack
- LangChain (LCEL)
- ChromaDB (vector store)
- OllamaEmbeddings (llama3.2)
- RecursiveCharacterTextSplitter

##  Run it
```bash
pip install langchain langchain-ollama langchain-chroma chromadb
ollama pull llama3.2
python rag_pipeline.py
```

##  Features
- Loads custom knowledge base from txt file
- Splits into 200 char chunks with 50 char overlap
- Stores vectors in ChromaDB (persisted to disk)
- Retrieves top 5 relevant chunks per question
- LLM answers ONLY from retrieved context

##  Key learning
- RAG = Retrieval + Augmented + Generation
- Embeddings convert text → numbers for similarity search
- LLM stays the same — only the context changes per question

##  Author
Kaushik — Mechanical Engineering @ SVNIT Surat, transitioning to AI Engineering