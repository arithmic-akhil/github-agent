import logging
import os
import re
import tempfile
from datetime import datetime
from typing import List, Literal
from typing import Optional

from fastapi import FastAPI, Form, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from chat_history import MongoChatHistory
from github_agent import GithubAgent
from hybrid_retriever import HybridRetriever

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logging.getLogger("pymongo").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

mongo_url: str = os.getenv("MONGO_URL", "mongodb://localhost:27017")
db_name: str = os.getenv("DB_NAME", "github-db")
agent = GithubAgent(mongo_url=mongo_url, db_name=db_name)

app = FastAPI(
    title="GitHub Agent",
    description="AI-powered GitHub repository analysis and code understanding agent",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Configure max request size - 1GB
@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method == "POST":
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > 1073741824:  # 1GB
            return HTTPException(status_code=413, detail="Request entity too large")
    response = await call_next(request)
    return response

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4000","http://127.0.0.1:4000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatResponse(BaseModel):
    response: str
    session_id: str


@app.post("/chat", response_model=ChatResponse, tags=["Chat"], summary="Send a message to the GitHub agent", description="Send a message to the GitHub agent for repository analysis and code understanding. Supports GitHub URLs for repository ingestion and file uploads for additional context.")
async def chat(
    session_id: str = Form(..., description="Unique session identifier"),
    message: str = Form(..., description="Message or GitHub repository URL to analyze"),
    files: Optional[List[UploadFile]] = File(None, max_length=1073741824, description="Optional files to upload for additional context (PDF, TXT, DOCX, XLSX)"),
) -> ChatResponse:
    logger.info(f"Received chat request session_id={session_id}, message='{message}'")
    github_url_pattern = (
        r"https?://github\.com/([^/\s]+/[^/\s]+?)(?:\.git)?(?:[/?\s]|$)"
    )

    match = re.search(github_url_pattern, message)
    logger.debug(f"github_url_pattern match: {match}")
    if match:
        repo_name = match.group(1)
        logger.debug(f"repo_name for session_id={session_id} is '{repo_name}'")
        retriever = HybridRetriever(session_id=session_id)
        retriever.parse_github(repo_name)
    else:
        retriever = HybridRetriever(session_id=session_id)

    message = re.sub(github_url_pattern, "", message).strip()

    if files:
        for file in files:
            if not file.filename:
                logger.warning("Skipping unnamed uploaded file")
                continue

            suffix = os.path.splitext(file.filename)[1]
            allowed_extensions = {".pdf", ".txt", ".docx", ".xlsx", "xls"}
            if suffix.lower() not in allowed_extensions:
                logger.error(f"Unsupported file type: {suffix}")
                raise HTTPException(
                    status_code=400, detail=f"File type {suffix} not supported"
                )

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                content = await file.read()
                if not content:
                    logger.warning(f"Uploaded file {file.filename} is empty, skipping")
                    continue
                tmp.write(content)
                tmp_path = tmp.name
                logger.debug(f"Saved temp file {tmp_path}")

            try:
                logger.info(f"Processing uploaded file {file.filename}")
                agent.document_parser.process_document(file_path=tmp_path)
            except Exception as e:
                logger.exception(f"Error processing file {file.filename}")
                raise HTTPException(
                    status_code=500,
                    detail=f"Error processing file {file.filename}: {str(e)}",
                )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                    logger.debug(f"Removed temp file {tmp_path}")

    try:
        response = agent.get_response(
            message, session_id=session_id, retriever=retriever
        )
        logger.info(f"Generated response for session {session_id}")
        return ChatResponse(response=response, session_id=session_id)
    except Exception as e:
        logger.exception("Error generating response")
        raise HTTPException(
            status_code=500, detail=f"Error generating response: {str(e)}"
        )


class MessageData(BaseModel):
    content: str


class ChatMessage(BaseModel):
    type: Literal["human", "ai"]
    data: MessageData
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    messages: List[ChatMessage]


@app.get("/history/{session_id}", response_model=ChatHistoryResponse, tags=["History"], summary="Get chat history", description="Retrieve chat history for a specific session")
def get_messages(session_id: str):
    logger.info(f"Fetching history for session {session_id}")
    try:
        history = MongoChatHistory(
            session_id=session_id,
            mongo_url=mongo_url,
            db_name=db_name,
        )
        messages = history.messages
        logger.debug(f"Fetched {len(messages)} messages for session {session_id}")

        messages_dict = [
            ChatMessage(
                type=msg.type,
                data=MessageData(content=msg.content),
                created_at=msg.created_at if hasattr(msg, "created_at") else None,
            )
            for msg in messages
        ]
        logger.info(f"Generated response for session {session_id}")
        return ChatHistoryResponse(messages=messages_dict)
    except Exception as e:
        logger.exception("Error fetching messages")
        raise HTTPException(
            status_code=500, detail=f"Error fetching messages: {str(e)}"
        )


@app.delete("/history/{session_id}", tags=["History"], summary="Clear chat history", description="Clear chat history for a specific session. Can clear MongoDB history, SQLite history, or both.")
def clear_messages(
    session_id: str, 
    mongo_history: bool = False, 
    sql_history: bool = False
):
    logger.info(f"Clearing history for session {session_id}")
    cleared = []

    if mongo_history:
        try:
            history = MongoChatHistory(
                session_id=session_id,
                mongo_url=mongo_url,
                db_name=db_name,
            )
            history.clear()
            logger.info(f"Cleared messages from mongo for session {session_id}")
            cleared.append("mongo")
        except Exception as e:
            logger.exception("Error clearing mongo messages")
            raise HTTPException(
                status_code=500, detail=f"Error clearing MongoDB history: {str(e)}"
            )

    if sql_history:
        try:
            retriever = HybridRetriever(session_id=session_id)
            retriever.cleanup()
            logger.info(f"Cleared messages from sqlite for session {session_id}")
            cleared.append("sqlite")
        except Exception as e:
            logger.exception("Error clearing sqlite messages")
            raise HTTPException(
                status_code=500, detail=f"Error clearing SQLite history: {str(e)}"
            )

    if not cleared:
        logger.exception("Error clearing both mongo and sqlite messages")
        raise HTTPException(
            status_code=400,
            detail="No history type specified. Set mongo_history or sql_history to true.",
        )

    return {
        "message": f"Messages for session '{session_id}' cleared successfully from: {', '.join(cleared)}"
    }
