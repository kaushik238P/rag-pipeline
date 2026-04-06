from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---- Step 1: Load your document ----
print("Step 1: Loading document...")
with open("ai_notes.txt", "r") as f:
    raw_text = f.read()
print(f"Loaded {len(raw_text)} characters\n")

# ---- Step 2: Split into chunks ----
print("Step 2: Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,       # each chunk = 200 characters
    chunk_overlap=50      # 50 char overlap between chunks
)
chunks = splitter.create_documents([raw_text])
print(f"Created {len(chunks)} chunks\n")

# ---- Step 3: Create embeddings and store in ChromaDB ----
print("Step 3: Creating embeddings and storing in ChromaDB...")
embeddings = OllamaEmbeddings(model="llama3.2")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"   # saves to disk
)
print(f"Stored {len(chunks)} chunks in ChromaDB\n")

# ---- Step 4: Create retriever ----
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}   # return top 3 most relevant chunks
)

# ---- Step 5: Create RAG chain ----
llm = OllamaLLM(model="llama3.2")
parser = StrOutputParser()

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an AI tutor. Answer the question using 
     ONLY the context provided below. If the answer is not in 
     the context, say 'I don't have that information.'
     
     Context:
     {context}"""),
    ("human", "{question}")
])

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def rag_answer(question):
    # Retrieve relevant chunks
    relevant_docs = retriever.invoke(question)
    context = format_docs(relevant_docs)
    
    # Generate answer using context
    response = rag_prompt | llm | parser
    answer = response.invoke({
        "context": context,
        "question": question
    })
    
    return answer, relevant_docs

# ---- Step 6: Test your RAG system ----
print("=" * 50)
print("RAG SYSTEM READY — Testing queries")
print("=" * 50)

questions = [
    "What is RAG and how is it different from fine tuning?",
    "What is the ReAct pattern in AI agents?",
    "What is LCEL in LangChain?",
    "What is few shot prompting?"
]

for question in questions:
    print(f"\nQuestion: {question}")
    print("-" * 40)
    answer, docs = rag_answer(question)
    print(f"Answer: {answer}")
    print(f"\nRetrieved {len(docs)} relevant chunks:")
    for i, doc in enumerate(docs):
        print(f"  Chunk {i+1}: {doc.page_content[:80]}...")
    print("-" * 40)