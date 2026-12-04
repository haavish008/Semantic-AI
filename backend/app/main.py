
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# API routes
from backend.app.api.routes.ai import router as ai_router
from backend.app.api.routes.documents import router as documents_router
from backend.app.api.routes.evaluation import router as evaluation_router

# Database and services
from backend.app.database.database import initialize_database
from backend.app.services.semanticai_engine import SemanticAIEngine
from backend.app.services.document_service import DocumentService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize application services during startup."""

    print("\n" + "=" * 55)
    print("Starting SemanticAI backend...")
    print("=" * 55)

    # Initialize database
    initialize_database()
    print("Document database initialized.")

    # Initialize AI engine
    print("\nInitializing SemanticAI engine...")
    app.state.engine = SemanticAIEngine()
    print("SemanticAI engine initialized.")

    # Initialize document service
    app.state.document_service = DocumentService(
        engine=app.state.engine
    )
    print("Document service initialized.")

    print("\nSemanticAI backend startup completed.")
    print("=" * 55 + "\n")

    yield

    # Application shutdown
    print("\nShutting down SemanticAI backend...")
    print("SemanticAI backend stopped.")


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="SemanticAI API",
    description=(
        "Intelligent semantic search and document "
        "intelligence platform."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# CORS Configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_origin_regex=(
        r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
    ),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Root Endpoint
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "project": "SemanticAI",
        "status": "running",
        "version": "1.0.0",
    }


# --------------------------------------------------
# Health Check Endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "project": "SemanticAI",
        "status": "healthy",
        "models": [
            "BAAI/bge-base-en-v1.5",
            "BAAI/bge-reranker-base",
            "llama3.2:3b",
        ],
    }


# --------------------------------------------------
# Register API Routers
# --------------------------------------------------

app.include_router(ai_router)
app.include_router(documents_router)
app.include_router(evaluation_router)
