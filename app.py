# -*- coding: utf-8 -*-
# app.py

import json
import logging
import os
import io
import hashlib
import uuid
from typing import List, Optional, Dict, Any
from pathlib import Path

# Import FastAPI libraries
from fastapi import FastAPI, HTTPException, Depends, File, UploadFile, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.exceptions import RequestValidationError
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

# Import LangChain and related libraries
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.llms import Ollama
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document as LangchainDocument
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Import สำหรับ OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Load environment variables from .env file
load_dotenv()

# --- Global Configurations ---
CHROMA_HOST = os.getenv("CHROMA_HOST", "10.10.32.78")
CHROMA_PORT = os.getenv("CHROMA_PORT", "8001")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# New: Define a path to store uploaded documents
DOC_STORAGE_PATH = Path("uploaded_documents")
DOC_STORAGE_PATH.mkdir(exist_ok=True) # Create the directory if it doesn't exist

# กำหนดโมเดลและ Embedding Model
if OPENAI_API_KEY:
    LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gpt-3.5-turbo")
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
else:
    LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.1:8b")
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "nomic-embed-text:latest")

# --- API Key Management Configuration ---
valid_api_keys = set()
# APIKeyHeader is the correct way to read from the 'x-api-key' header
api_key_header_auth = APIKeyHeader(name="x-api-key", auto_error=False)

def get_api_key(api_key: str = Depends(api_key_header_auth)):
    global valid_api_keys
    if not api_key or api_key not in valid_api_keys:
        raise HTTPException(status_code=401, detail="API Key ไม่ถูกต้อง")
    return api_key

# --- Global Instances ---
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # อนุญาตทุก Origin สำหรับการทดสอบ
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

embeddings = None
chroma_client = None
collection = None
vectorstore = None
retriever = None
llm_qa = None
llm_memory_summarizer = None
app.state.memories = {}

# --- Helper Functions ---
def get_pdf_text(pdf_file):
    pdf_reader = PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    return text

def get_docx_text(docx_file):
    document = Document(docx_file)
    text = ""
    for paragraph in document.paragraphs:
        text += paragraph.text + "\n"
    return text

def get_txt_text(txt_file):
    return txt_file.read().decode('utf-8')

def get_md_text(md_file):
    return md_file.read().decode('utf-8')

def get_memory(request: Request):
    session_id = request.session.get("session_id", "default_session_id")
    if session_id not in app.state.memories:
        print(f"Initializing new memory for session: {session_id}")
        if llm_memory_summarizer:
            app.state.memories[session_id] = ConversationSummaryBufferMemory(
                llm=llm_memory_summarizer,
                max_token_limit=1000,
                memory_key="chat_history",
                return_messages=True
            )
        else:
            raise HTTPException(status_code=500, detail="LLM สำหรับ Memory ยังไม่ได้ถูก Initialize")
    return app.state.memories[session_id]

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


# --- Event Listener for FastAPI startup ---
@app.on_event("startup")
async def startup_event():
    global embeddings, chroma_client, collection, vectorstore, retriever, llm_qa, llm_memory_summarizer, valid_api_keys

    # Step 1: Load API Keys from JSON file
    try:
        with open("api_keys.json", "r") as f:
            data = json.load(f)
            valid_api_keys = set(data.get("valid_keys", []))
            print(f"Loaded {len(valid_api_keys)} valid API keys.")
    except FileNotFoundError:
        print("WARNING: api_keys.json not found. API Key authentication will fail.")
        valid_api_keys = set()
    except json.JSONDecodeError:
        print("ERROR: api_keys.json is not a valid JSON file.")
        valid_api_keys = set()
    
    # Step 2: Initialize Embedding and LLM Models (Ollama or OpenAI)
    try:
        if OPENAI_API_KEY:
            embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL_NAME, openai_api_key=OPENAI_API_KEY)
            llm_qa = ChatOpenAI(model=LLM_MODEL_NAME, temperature=0.7, openai_api_key=OPENAI_API_KEY)
            llm_memory_summarizer = ChatOpenAI(model=LLM_MODEL_NAME, temperature=0.1, openai_api_key=OPENAI_API_KEY)
            print(f"Initialized models with OpenAI: {LLM_MODEL_NAME} & {EMBEDDING_MODEL_NAME}")
        else:
            embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)
            llm_qa = Ollama(base_url="http://localhost:11434", model=LLM_MODEL_NAME, temperature=0.7)
            llm_memory_summarizer = ChatOllama(base_url="http://localhost:11434", model=LLM_MODEL_NAME, temperature=0.1)
            print(f"Initialized models with Ollama: {LLM_MODEL_NAME} & {EMBEDDING_MODEL_NAME}")
    except Exception as e:
        print(f"FATAL ERROR: Could not initialize LLM or Embedding models. Error: {e}")
        embeddings = None
        llm_qa = None
        llm_memory_summarizer = None
    
    # Step 3: Connect to ChromaDB and initialize Vectorstore
    try:
        import chromadb
        chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=int(CHROMA_PORT))
        collection = chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
        print(f"Connected to ChromaDB at {CHROMA_HOST}:{CHROMA_PORT}, using collection: {CHROMA_COLLECTION_NAME}")
        print(f"Current documents in collection: {collection.count()}")

        if embeddings:
            vectorstore = Chroma(
                client=chroma_client,
                collection_name=CHROMA_COLLECTION_NAME,
                embedding_function=embeddings
            )
            retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        else:
            print("WARNING: Embeddings model not initialized, vectorstore and retriever will not be available.")
    except Exception as e:
        print(f"FATAL ERROR: Could not connect to ChromaDB at {CHROMA_HOST}:{CHROMA_PORT}. Error: {e}")
        chroma_client = None
        collection = None
        vectorstore = None
        retriever = None

# --- API Endpoints ---
@app.get("/")
async def root():
    return {"message": "Hello, this is the RAG API."}

# This endpoint now serves the HTML page WITHOUT an API key dependency
@app.get("/dashboard", response_class=HTMLResponse)
async def get_dashboard():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>RAG Document Dashboard</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            h1 { color: #333; }
            .container { max-width: 800px; margin: 0 auto; }
            .file-list { list-style-type: none; padding: 0; }
            .file-item {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 10px;
                border: 1px solid #ddd;
                margin-bottom: 5px;
                border-radius: 5px;
            }
            .file-name { font-size: 1.1em; flex-grow: 1; }
            .delete-btn {
                background-color: #f44336;
                color: white;
                border: none;
                padding: 8px 12px;
                text-align: center;
                text-decoration: none;
                display: inline-block;
                font-size: 14px;
                margin-left: 10px;
                cursor: pointer;
                border-radius: 4px;
            }
            .status-message {
                margin-top: 20px;
                padding: 10px;
                border-radius: 5px;
                display: none;
            }
            .status-message.success { background-color: #d4edda; color: #155724; }
            .status-message.error { background-color: #f8d7da; color: #721c24; }
            .api-key-input {
                margin-bottom: 20px;
            }
            .api-key-input input {
                width: 100%;
                padding: 8px;
                border: 1px solid #ddd;
                border-radius: 5px;
            }
            .api-key-input button {
                margin-top: 10px;
                width: 100%;
                padding: 10px;
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
                cursor: pointer;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>RAG Document Dashboard</h1>
            <p>Documents in your ChromaDB collection. You can view and delete them here.</p>

            <div class="api-key-input">
                <label for="apiKey">API Key:</label>
                <input type="password" id="apiKey" placeholder="กรุณากรอก API Key">
                <button id="fetchButton">โหลดเอกสาร</button>
            </div>

            <div class="status-message" id="statusMessage"></div>
            <ul id="fileList" class="file-list">
                <li>กรุณากรอก API Key เพื่อโหลดเอกสาร...</li>
            </ul>
        </div>

        <script>
            const fileListElement = document.getElementById('fileList');
            const statusMessageElement = document.getElementById('statusMessage');
            const apiKeyInput = document.getElementById('apiKey');
            const fetchButton = document.getElementById('fetchButton');

            fetchButton.addEventListener('click', fetchFiles);

            async function fetchFiles() {
                const apiKey = apiKeyInput.value;
                if (!apiKey) {
                    showMessage('กรุณากรอก API Key', 'error');
                    return;
                }

                fileListElement.innerHTML = '<li>กำลังโหลดไฟล์...</li>';
                
                try {
                    const response = await fetch('/files_list', {
                        headers: {
                            'x-api-key': apiKey
                        }
                    });

                    if (!response.ok) {
                        const errorData = await response.json();
                        throw new Error(errorData.detail || `HTTP error! status: ${response.status}`);
                    }
                    const files = await response.json();
                    renderFileList(files);
                } catch (error) {
                    console.error('Failed to fetch files:', error);
                    fileListElement.innerHTML = '<li>Error loading files.</li>';
                    showMessage(error.message, 'error');
                }
            }

            function renderFileList(files) {
                fileListElement.innerHTML = '';
                if (files.length === 0) {
                    fileListElement.innerHTML = '<li>No documents found in the collection.</li>';
                    return;
                }
                files.forEach(filename => {
                    const listItem = document.createElement('li');
                    listItem.className = 'file-item';
                    listItem.innerHTML = `
                        <span class="file-name">${filename}</span>
                        <button class="delete-btn" data-filename="${filename}">Delete</button>
                    `;
                    fileListElement.appendChild(listItem);
                });
                document.querySelectorAll('.delete-btn').forEach(button => {
                    button.addEventListener('click', handleDelete);
                });
            }

            async function handleDelete(event) {
                const filename = event.target.dataset.filename;
                const apiKey = apiKeyInput.value;
                if (!apiKey) {
                    showMessage('กรุณากรอก API Key ก่อนลบ', 'error');
                    return;
                }
                
                // Use custom modal instead of `confirm()`
                const userConfirmed = await new Promise(resolve => {
                    const modal = document.createElement('div');
                    modal.style.position = 'fixed';
                    modal.style.top = '50%';
                    modal.style.left = '50%';
                    modal.style.transform = 'translate(-50%, -50%)';
                    modal.style.backgroundColor = 'white';
                    modal.style.padding = '20px';
                    modal.style.border = '1px solid #ccc';
                    modal.style.boxShadow = '0 4px 8px rgba(0,0,0,0.1)';
                    modal.style.zIndex = '1000';
                    modal.innerHTML = `
                        <p>ต้องการลบไฟล์ "${filename}" ใช่หรือไม่?</p>
                        <button id="confirm-yes">ใช่</button>
                        <button id="confirm-no">ไม่</button>
                    `;
                    document.body.appendChild(modal);

                    document.getElementById('confirm-yes').onclick = () => {
                        document.body.removeChild(modal);
                        resolve(true);
                    };
                    document.getElementById('confirm-no').onclick = () => {
                        document.body.removeChild(modal);
                        resolve(false);
                    };
                });

                if (!userConfirmed) {
                    return;
                }

                try {
                    const response = await fetch('/delete_document', {
                        method: 'DELETE',
                        headers: {
                            'Content-Type': 'application/json',
                            'x-api-key': apiKey
                        },
                        body: JSON.stringify({ filename: filename })
                    });

                    const result = await response.json();
                    
                    if (!response.ok) {
                        throw new Error(result.detail || 'Failed to delete document.');
                    }

                    showMessage(`ลบเอกสาร: "${filename}" สำเร็จ!`, 'success');
                    fetchFiles();
                } catch (error) {
                    console.error('Deletion error:', error);
                    showMessage(error.message, 'error');
                }
            }

            function showMessage(message, type) {
                statusMessageElement.textContent = message;
                statusMessageElement.className = `status-message ${type}`;
                statusMessageElement.style.display = 'block';
                setTimeout(() => {
                    statusMessageElement.style.display = 'none';
                }, 5000);
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content, status_code=200)

@app.get("/download_document/{filename}", dependencies=[Depends(get_api_key)])
async def download_document(filename: str):
    """
    Serves a document file from the local storage.
    """
    file_path = DOC_STORAGE_PATH / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(path=file_path, filename=filename, media_type="application/octet-stream")

# This endpoint is now protected with API key from the header, which is the correct approach.
@app.get("/files_list", dependencies=[Depends(get_api_key)])
async def get_files_list():
    if collection is None:
        raise HTTPException(status_code=500, detail="ChromaDB not initialized.")
    
    try:
        results = collection.get(limit=collection.count(), include=['metadatas'])
        unique_filenames = set()
        if results['metadatas']:
            for metadata in results['metadatas']:
                if 'source_filename' in metadata:
                    unique_filenames.add(metadata['source_filename'])
        
        return list(unique_filenames)
    except Exception as e:
        print(f"Error fetching filenames from ChromaDB: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve filenames from the database.")


@app.post("/ingest", dependencies=[Depends(get_api_key)])
async def ingest_document(file: UploadFile = File(...), metadata: str = Form(None)):
    if collection is None or embeddings is None:
        raise HTTPException(status_code=500, detail="RAG system not initialized (ChromaDB or Embedding Model issue).")

    # Save the original file to the storage path
    file_path = DOC_STORAGE_PATH / file.filename
    try:
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())
        print(f"File '{file.filename}' saved to '{file_path}'")
        # Reset file cursor for text processing
        await file.seek(0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving file to disk: {e}")

    content = await file.read()
    filename = file.filename

    filename_hash = hashlib.sha256(filename.encode('utf-8')).hexdigest()
    
    try:
        collection.delete(where={"_filename_hash": {"$eq": filename_hash}})
        print(f"Successfully deleted all old chunks for filename '{filename}' before adding new ones.")
    except Exception as e:
        print(f"No old chunks found for filename '{filename}' to delete. Proceeding with new ingestion.")

    metadata_dict = {}
    if metadata:
        try:
            metadata_dict = json.loads(metadata)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Metadata JSON ไม่ถูกต้อง")

    metadata_dict["source_filename"] = filename
    metadata_dict["_filename_hash"] = filename_hash
    # New: Add the download URL to the metadata
    metadata_dict["download_url"] = f"/download_document/{filename}"

    raw_text = ""
    file_stream = io.BytesIO(content)
    if filename.endswith(".pdf"):
        try:
            raw_text = get_pdf_text(file_stream)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการอ่านไฟล์ PDF: {e}")
    elif filename.endswith(".docx"):
        try:
            raw_text = get_docx_text(file_stream)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการอ่านไฟล์ DOCX: {e}")
    elif filename.endswith(".txt"):
        try:
            raw_text = get_txt_text(file_stream)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการอ่านไฟล์ TXT: {e}")
    elif filename.endswith(".md"):
        try:
            raw_text = get_md_text(file_stream)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการอ่านไฟล์ Markdown: {e}")
    else:
        raise HTTPException(status_code=400, detail="รูปแบบไฟล์ไม่รองรับ (รองรับเฉพาะ .pdf, .docx, .txt, .md)")

    if not raw_text:
        raise HTTPException(status_code=400, detail="ไม่พบข้อความในเอกสารที่ประมวลผลได้")

    text_chunks = text_splitter.split_text(raw_text)

    documents_to_add = []
    metadatas_to_add = []
    ids_to_add = []

    for i, chunk in enumerate(text_chunks):
        documents_to_add.append(chunk)
        chunk_metadata = metadata_dict.copy()
        chunk_metadata["chunk_id"] = i
        metadatas_to_add.append(chunk_metadata)
        ids_to_add.append(f"{filename}_{i}")

    try:
        if documents_to_add:
            chunk_embeddings = embeddings.embed_documents(documents_to_add)
            collection.add(
                documents=documents_to_add,
                metadatas=metadatas_to_add,
                embeddings=chunk_embeddings,
                ids=ids_to_add
            )
            print(f"Added {len(documents_to_add)} chunks to ChromaDB from {filename}")
            print(f"Total documents in collection now: {collection.count()}")
        else:
            print(f"No chunks to add for {filename}")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการเพิ่มข้อมูลเข้า ChromaDB: {e}")

    return {
        "message": f"อัปโหลดและประมวลผล '{filename}' สำเร็จ",
        "filename": filename,
        "metadata": metadata_dict,
        "chunks_added": len(documents_to_add),
        "total_documents_in_db": collection.count() if collection else 0
    }

@app.delete("/delete_document", dependencies=[Depends(get_api_key)])
async def delete_document(payload: dict):
    if collection is None:
        raise HTTPException(status_code=500, detail="ChromaDB ไม่พร้อมใช้งานสำหรับการลบเอกสาร")

    filename = payload.get("filename")
    if not filename:
        raise HTTPException(status_code=400, detail="กรุณาใส่ชื่อไฟล์ที่ต้องการลบใน JSON payload: {'filename': 'your_file.pdf'}")

    try:
        # Also delete the original file from the file system
        file_path = DOC_STORAGE_PATH / filename
        if file_path.exists():
            os.remove(file_path)
            print(f"File '{filename}' deleted from the file system.")
        
        file_hash = hashlib.sha256(filename.encode('utf-8')).hexdigest()
        deleted_ids = collection.delete(where={"source_filename": {"$eq": filename}})

        deleted_ids_count = len(deleted_ids['ids']) if deleted_ids and deleted_ids['ids'] else 0
        
        if deleted_ids_count > 0:
            print(f"Deleted {deleted_ids_count} chunks related to '{filename}'.")
            return {"message": f"ลบข้อมูลจากไฟล์ '{filename}' สำเร็จ!", "chunks_deleted": deleted_ids_count}
        else:
            print(f"No chunks found for filename '{filename}' to delete. Check filename or metadata.")
            return {"message": f"ไม่พบข้อมูลสำหรับไฟล์ '{filename}'", "chunks_deleted": 0}

    except Exception as e:
        print(f"Error during document deletion: {e}")
        raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการลบเอกสาร: {e}")

@app.post("/query", dependencies=[Depends(get_api_key)])
async def query_rag(payload: dict, request: Request):
    if collection is None or embeddings is None or llm_qa is None or llm_memory_summarizer is None or vectorstore is None:
        raise HTTPException(status_code=500, detail="RAG system not fully initialized.")

    query = payload.get("query")
    filters = payload.get("filters", {})
    top_k = payload.get("top_k", 5)

    if not query:
        raise HTTPException(status_code=400, detail="กรุณาใส่คำถาม")
        
    try:
        retriever_kwargs = {"k": top_k}
        if filters:
            chroma_filters = {key: {"$eq": value} for key, value in filters.items()}
            retriever_kwargs["filter"] = chroma_filters

        retriever = vectorstore.as_retriever(search_kwargs=retriever_kwargs)
        
        relevant_docs = retriever.invoke(query)
        
        template = """
        คุณคือผู้ช่วย AI ที่เชี่ยวชาญในการตอบคำถามจากบริบทที่ได้รับเท่านั้น โดยละเอียดและสุภาพ
        คุณจะได้รับประวัติการสนทนาและบริบทบางส่วนจากเอกสาร ตอบลงท้ายด้วย "ครับ"
        
        ---
        ประวัติการสนทนา:
        {chat_history}
        ---
        บริบทจากเอกสาร:
        {context}
        ---
        คำถาม:
        {question}

        คำตอบ:
        """

        prompt = PromptTemplate.from_template(template)
        
        rag_chain = (
            RunnablePassthrough.assign(context=(lambda x: format_docs(relevant_docs)))
            | prompt
            | llm_qa
            | StrOutputParser()
        )
        
        chat_history = []
        
        chain_input = {"question": query, "chat_history": chat_history}
        answer = rag_chain.invoke(chain_input)
        
        # New: Extract unique filenames and create download links from the metadata
        source_files_with_links: List[Dict[str, str]] = []
        unique_filenames = set()
        for doc in relevant_docs:
            filename = doc.metadata.get('source_filename', 'Unknown Source')
            
            if filename not in unique_filenames:
                # แก้ไขตรงนี้: ใช้ filename เป็น document_id เพื่อให้สอดคล้องกับ Frontend
                source_files_with_links.append({
                    "filename": filename,
                    "document_id": filename, # <-- นี่คือการแก้ไข
                })
                unique_filenames.add(filename)
        
        response_data = {
            "answer": answer,
            "relevant_sources": list(unique_filenames), # Keep for backward compatibility
            "relevant_sources_with_links": source_files_with_links,
            "source_chunks": [{"content": c.page_content, "metadata": c.metadata} for c in relevant_docs]
        }
        
        return response_data
    
    except Exception as e:
        print(f"Error during query: {e}")
        raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาดในการสอบถาม: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
