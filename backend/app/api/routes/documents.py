
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from backend.app.database.database import (
    get_document,
    list_documents,
)

from backend.app.services.document_service import DocumentService


router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"],
)


@router.post("/upload")
def upload_document(
    request: Request,
    file: UploadFile = File(...),
):
    """Upload, process and index a document."""

    service: DocumentService = request.app.state.document_service

    try:

        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="A filename is required.",
            )

        content = file.file.read()

        result = service.process_upload(
            filename=file.filename,
            content=content,
        )

        return {
            "success": True,
            "message": "Document uploaded and indexed successfully.",
            "document": result,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(exc)}",
        ) from exc

    finally:
        file.file.close()


@router.get("")
def get_documents():
    """List all uploaded documents."""

    try:

        documents = list_documents()

        return {
            "success": True,
            "total_documents": len(documents),
            "documents": documents,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve documents: {str(exc)}",
        ) from exc


@router.get("/{document_id}")
def get_document_details(document_id: str):
    """Retrieve details of a particular document."""

    document = get_document(document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return {
        "success": True,
        "document": document,
    }


@router.delete("/{document_id}")
def delete_document(
    document_id: str,
    request: Request,
):
    """Delete a document and synchronize all retrieval indexes."""

    service: DocumentService = request.app.state.document_service

    try:

        result = service.delete_document(document_id)

        return {
            "success": True,
            "message": "Document deleted successfully.",
            "result": result,
        }

    except ValueError as exc:
        message = str(exc)

        status_code = (
            404 if "not found" in message.lower()
            else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document deletion failed: {str(exc)}",
        ) from exc
