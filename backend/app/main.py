# app/main.py
import asyncio
import logging
import os
import uuid
import datetime
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
import time
from sqlalchemy import text

# Importation correcte de ta base de données
from .database import get_db, engine, Base  # Assure-toi que ce sont les bons noms

# Importation du RAG
from .rag import RAGSystem

# -------- LOGGING --------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app.main")

# Global RAG system instance
rag_system = None

# -------- Modèles Pydantic --------
class Message(BaseModel):
    role: str
    content: str
    sources: Optional[List[str]] = None

class SaveHistoryRequest(BaseModel):
    title: str
    messages: List[Message]
    timestamp: str
    user_id: Optional[str] = None

class HistoryResponse(BaseModel):
    id: str
    title: str
    messages: List[Message]
    timestamp: str

class IngestRequest(BaseModel):
    file_paths: List[str]

class QueryRequest(BaseModel):
    question: str

# -------- Modèle SQLAlchemy --------
from sqlalchemy import Column, String, JSON, DateTime

from sqlalchemy import Column, String, JSON, DateTime
from sqlalchemy.sql import func

class ChatHistory(Base):
    __tablename__ = "chat_histories"

    id = Column(String, primary_key=True)
    title = Column(String, nullable=False)
    messages = Column(JSON, nullable=False)

    timestamp = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    user_id = Column(String, nullable=True)

# -------- LIFESPAN --------
async def _wait_for_db(engine):
    """
    Wait for the database to accept connections.
    Configurable via environment variables:
      DB_WAIT_TIMEOUT  (seconds, default 180)
      DB_WAIT_INTERVAL (base interval, seconds, default 1.0)
    Uses exponential backoff capped at 10s.
    """
    timeout = int(os.getenv("DB_WAIT_TIMEOUT", "180"))
    base_interval = float(os.getenv("DB_WAIT_INTERVAL", "1.0"))
    start = time.time()
    attempt = 0
    while True:
        attempt += 1
        try:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            logger.info("✅ Database is ready (connected after %d attempts, %.1fs)", attempt, time.time() - start)
            return
        except Exception as e:
            elapsed = time.time() - start
            if elapsed >= timeout:
                logger.error("❌ Timeout waiting for DB after %.1f seconds: %s", elapsed, e)
                raise
            # exponential backoff capped
            wait = min(base_interval * (2 ** (attempt - 1)), 10.0)
            logger.warning("⚠️ DB not ready (attempt %d): %s — retrying in %.1fs", attempt, e, wait)
            await asyncio.sleep(wait)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_system
    try:
        logger.info("🚀 Backend starting...")
        
        # Wait for DB and create tables (resilient startup)
        try:
            await _wait_for_db(engine)
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            logger.info("✅ Database tables created (Postgres)")
        except Exception as e:
            # DB not reachable within timeout -> fallback to sqlite so service starts
            logger.error("❌ DB not reachable after wait: %s", e)
            logger.warning("⚠️ Falling back to local sqlite DB to allow startup")
            # import here to avoid circular import at module load
            from . import database as db_module
            db_module.switch_to_sqlite()
            try:
                await db_module.init_db()
                logger.info("✅ Fallback sqlite DB initialized")
            except Exception as ie:
                logger.error("❌ Failed to initialize fallback sqlite DB: %s", ie)
                # if even sqlite fails, abort startup
                raise

        # Initialiser le système RAG
        rag_system = RAGSystem()

        # Auto-ingest documents from ./data if exists
        data_dir = "./data"
        if os.path.exists(data_dir):
            files = [
                os.path.join(data_dir, f)
                for f in os.listdir(data_dir)
                if f.endswith(('.pdf', '.txt'))
            ]
            if files:
                logger.info(f"📥 Auto-ingesting documents from {data_dir}")
                try:
                    rag_system.ingest_documents(files)
                    logger.info("✅ RAG initialized successfully on startup")
                except Exception as ie:
                    logger.error(f"⚠️ Document ingestion failed: {ie}")
                    

        yield

    except asyncio.CancelledError:
        logger.info("⚠️ Application shutdown initiated (cancelled)")
    except Exception as e:
        logger.error(f"❌ Error during lifespan: {e}")
        raise

# -------- APP --------
app = FastAPI(lifespan=lifespan, title="RAG Chat API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # URL de ton frontend React
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- ENDPOINTS --------
@app.post("/ingest")
async def ingest(request: IngestRequest):
    """Ingeste des documents dans le système RAG"""
    try:
        rag_system.ingest_documents(request.file_paths)
        return {"message": "Ingestion completed successfully"}
    except Exception as e:
        logger.error(f"❌ Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask")
async def ask(request: QueryRequest):
    """Pose une question au système RAG"""
    try:
        if not rag_system:
            raise HTTPException(status_code=503, detail="RAG system not initialized")
        
        if not request.question or not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        result = rag_system.query(request.question)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/save_history")
async def save_history(request: SaveHistoryRequest, db: AsyncSession = Depends(get_db)):
    """Sauvegarde un historique de conversation"""
    try:
        history_id = str(uuid.uuid4())

        # Convertir timestamp en datetime
        timestamp = datetime.datetime.fromisoformat(
            request.timestamp.replace('Z', '+00:00')
        )

        new_history = ChatHistory(
            id=history_id,
            title=request.title,
            messages=[msg.dict() for msg in request.messages],
            timestamp=timestamp,
            user_id=request.user_id if request.user_id else None
        )

        db.add(new_history)
        await db.commit()
        
        return {"message": "History saved successfully", "id": history_id}
    
    except Exception as e:
        await db.rollback()
        logger.error(f"❌ Error saving history: {e}")
        raise HTTPException(status_code=500, detail="Failed to save history")

@app.get("/get_histories", response_model=List[HistoryResponse])
async def get_histories(db: AsyncSession = Depends(get_db)):
    """Récupère tous les historiques de conversation"""
    try:
        result = await db.execute(
            select(ChatHistory).order_by(ChatHistory.timestamp.desc())
        )
        histories = result.scalars().all()
        
        return [
            HistoryResponse(
                id=history.id,
                title=history.title,
                messages=history.messages,
                timestamp=history.timestamp.isoformat()
            )
            for history in histories
        ]
    except Exception as e:
        logger.error(f"❌ Error fetching histories: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete_history/{history_id}")
async def delete_history(history_id: str, db: AsyncSession = Depends(get_db)):
    """Supprime un historique de conversation"""
    try:
        result = await db.execute(
            delete(ChatHistory).where(ChatHistory.id == history_id)
        )
        await db.commit()

        if result.rowcount > 0:
            return {"message": "History deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="History not found")
    except Exception as e:
        await db.rollback()
        logger.error(f"❌ Error deleting history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    """Endpoint racine"""
    return {
        "message": "RAG Chat API is running",
        "version": "1.0.0",
        "endpoints": {
            "ingest": "POST /ingest",
            "ask": "POST /ask",
            "save_history": "POST /save_history",
            "get_histories": "GET /get_histories",
            "delete_history": "DELETE /delete_history/{id}"
        }
    }

@app.get("/health")
async def health(db: AsyncSession = Depends(get_db)):
    """Endpoint de santé"""
    try:
        # Test la connexion à la base de données
        await db.execute("SELECT 1")
        
        # Test le système RAG
        rag_status = "initialized" if rag_system else "not initialized"
        
        return {
            "status": "healthy",
            "database": "connected",
            "rag_system": rag_status,
            "timestamp": datetime.datetime.now().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e),
            "timestamp": datetime.datetime.now().isoformat()
        }