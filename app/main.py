import logging
import os
import tempfile
import urllib.parse
from typing import Any

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.utils import extract_text_from_file, classify_text
from app.document_classifier_v2 import DocumentClassifierV2


# ---------------------------------------------------------------------------
# Response models (Swagger documentation)
# ---------------------------------------------------------------------------

class ClassificationResponse(BaseModel):
    """Successful classification result returned by the LLM."""

    classification: str = Field(
        ...,
        description="Document category assigned by the model. One of: `stf_contract`, `gf_contract`.",
        examples=["stf_contract"],
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Flat key-value object with metadata extracted from the document. "
            "Fields depend on the classification:\n"
            "- **stf_contract**: borrower, guarantor, financing_institution_lender, agent, "
            "total_debt_amount, tranche_amount, tranche_start, tranche_end_maturity_date, "
            "signature_date, reference_interest_rate, interest_rate_margin, etc.\n"
            "- **gf_contract**: currency, applicable_law, floor, fee_rate, exporter, importer, "
            "eca_product, cari_cirr_rate, cari_margin, cari_number, etc.\n\n"
            "Only fields explicitly present in the document are included. "
            "Missing fields are omitted rather than set to null."
        ),
        examples=[
            {
                "borrower": "Mi Compañía A S.L.",
                "guarantor": "Mi Garante A S.L.; Mi Garante B S.L.",
                "total_debt_amount": 5000000.0,
                "tranche_start": "2024-01-01",
                "tranche_end_maturity_date": "2029-12-31",
                "signature_date": "2024-03-15",
                "reference_interest_rate": "EURIBOR 3M",
                "interest_rate_margin": 2.5,
            }
        ],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "classification": "stf_contract",
                    "metadata": {
                        "borrower": "Mi Compañía A S.L.",
                        "guarantor": "Mi Garante A S.L.; Mi Garante B S.L.",
                        "total_debt_amount": 5000000.0,
                        "tranche_start": "2024-01-01",
                        "tranche_end_maturity_date": "2029-12-31",
                        "signature_date": "2024-03-15",
                        "reference_interest_rate": "EURIBOR 3M",
                        "interest_rate_margin": 2.5,
                    },
                },
                {
                    "classification": "gf_contract",
                    "metadata": {
                        "currency": "EUR",
                        "applicable_law": "Spain",
                        "floor": 1.8,
                        "fee_rate": 3.8,
                        "cari_cirr_rate": 0.7,
                        "cari_margin": 0.9,
                        "cari_number": 52999,
                    },
                },
            ]
        }
    }


class ErrorResponse(BaseModel):
    """Error body for 400 and 500 responses."""

    detail: str = Field(
        ...,
        description="Human-readable error message.",
        examples=["It was not possible to extract enough text from the document"],
    )


class ValidationErrorDetail(BaseModel):
    loc: list[str | int] = Field(..., description="Path to the invalid field in the request.")
    msg: str = Field(..., description="Validation error message.")
    type: str = Field(..., description="Pydantic error type code.")


class ValidationErrorResponse(BaseModel):
    """422 body returned when FastAPI/Pydantic request validation fails."""

    detail: list[ValidationErrorDetail]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "detail": [
                        {
                            "loc": ["body", "file"],
                            "msg": "field required",
                            "type": "value_error.missing",
                        }
                    ]
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Generic Document Classifier API",
    description=(
        "REST API that classifies financial and legal documents using a local LLM "
        "(Ollama / Qwen2.5) and extracts structured metadata from them.\n\n"
        "## Document categories\n"
        "- **`stf_contract`** — Investment Banking & Finance: syndicated loans, acquisition finance, "
        "structured finance, debt issuance, borrower/guarantor structures, covenants, hedging.\n"
        "- **`gf_contract`** — Global Transaction Banking: framework agreements for payments, "
        "collections, cash management, trade finance, export credit (ECA/CARI).\n\n"
        "## Supported file formats\n"
        "- **PDF** — direct text extraction; OCR fallback via Tesseract for scanned documents.\n"
        "- **Images** — OCR via Tesseract (PNG, JPG, TIFF, BMP).\n"
        "- **Plain text** — UTF-8 `.txt` files.\n\n"
        "## Versions\n"
        "- **v1** — single LLM call over the full extracted text. Simple, cheap, works well "
        "for short documents but can lose accuracy as the document grows (long-context dilution).\n"
        "- **v2** — for documents of 3 pages or fewer, behaves exactly like v1. For longer "
        "documents, first identifies the contract type and then extracts metadata block by "
        "block (3 pages at a time), consolidating the results — more LLM calls, but better "
        "accuracy on long documents.\n\n"
        "## How to call the API\n"
        "Send a `multipart/form-data` POST to `/generic-doc-classifier/v1/classify` or "
        "`/generic-doc-classifier/v2/classify` with a single field named **`file`**. "
        "Using `application/json` will return `422 Unprocessable Entity`."
    ),
    version="2.0.0",
    contact={"name": "Artifex"},
    license_info={"name": "Private — Internal Use Only"},
    openapi_tags=[
        {
            "name": "v1",
            "description": "Single-pass classification: one LLM call over the whole document.",
        },
        {
            "name": "v2",
            "description": (
                "Block-based classification for long documents: identical to v1 for "
                "documents of 3 pages or fewer; splits longer documents into 3-page "
                "blocks and consolidates the results."
            ),
        },
    ],
)


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """
    Log 422 validation errors to stdout so they appear in `docker logs`,
    then return the standard FastAPI error body.
    """
    logging.error(f"422 Validation error [{request.method} {request.url}]: {exc.errors()}")
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

# One instance reused across requests instead of building it per-call.
_classifier_v2 = DocumentClassifierV2()


async def _save_upload_to_tempfile(file: UploadFile) -> str:
    """Persist an UploadFile's bytes to a temp file and return its path."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{file.filename}") as tmp:
        content = await file.read()
        logging.info(
            f"Upload received — filename: {file.filename!r}, "
            f"content_type: {file.content_type}, size: {len(content)} bytes"
        )
        tmp.write(content)
        return tmp.name


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post(
    "/generic-doc-classifier/v1/classify",
    response_model=ClassificationResponse,
    tags=["v1"],
    summary="Classify a document and extract its metadata",
    description=(
        "Receives a document file, extracts its text, and sends it to the local LLM "
        "for classification and metadata extraction.\n\n"
        "**Processing pipeline:**\n"
        "1. File saved to a temporary path inside the container.\n"
        "2. Text extracted: direct PDF parsing → OCR fallback for scanned PDFs → Tesseract for images.\n"
        "3. Extracted text sent to Ollama (`qwen2.5`) with a structured prompt.\n"
        "4. LLM response validated against the `ClassificationResult` Pydantic schema and returned.\n\n"
        "**Request format:** `multipart/form-data` with a field named `file`. "
        "Sending `application/json` returns `422`."
    ),
    responses={
        200: {
            "description": "Document classified successfully.",
            "model": ClassificationResponse,
        },
        400: {
            "description": (
                "Document could not be processed:\n"
                "- File is empty or corrupt.\n"
                "- Text extraction returned fewer than 20 characters "
                "(scanned document with poor OCR quality)."
            ),
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "examples": {
                        "empty_text": {
                            "summary": "Not enough text extracted",
                            "value": {
                                "detail": "It was not possible to extract enough text from the document"
                            },
                        }
                    }
                }
            },
        },
        422: {
            "description": (
                "Request validation failed:\n"
                "- `file` field missing from the request.\n"
                "- Wrong `Content-Type` (must be `multipart/form-data`).\n"
                "- Field name does not match `file` exactly."
            ),
            "model": ValidationErrorResponse,
        },
        500: {
            "description": "Internal error during text extraction or LLM classification.",
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "examples": {
                        "llm_error": {
                            "summary": "Ollama error",
                            "value": {"detail": "Classification error with Ollama: connection refused"},
                        }
                    }
                }
            },
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": (
                                    "Document to classify. "
                                    "Accepted formats: PDF, PNG, JPG, TIFF, TXT. "
                                    "Recommended maximum size: 50 MB."
                                ),
                            }
                        },
                    }
                }
            },
        }
    },
)
async def classify_document(
    file: UploadFile = File(..., description="Document to classify (PDF, image, or plain text)."),
):
    tmp_path = None
    try:
        # Decode URL-encoded characters in the name (%C3%93 → Ó, etc.)
        safe_filename = urllib.parse.unquote(file.filename or "document")

        # Persist uploaded bytes to a temp file so extract_text_from_file can read MIME type
        tmp_path = await _save_upload_to_tempfile(file)

        # Extract text (PDF direct → OCR fallback → image OCR → plain text)
        texto = extract_text_from_file(tmp_path)
        if not texto or len(texto.strip()) < 20:
            raise HTTPException(
                status_code=400,
                detail="It was not possible to extract enough text from the document",
            )

        # Classify and extract metadata via LLM
        llm_result = classify_text(file.filename, texto)
        return llm_result

    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Unhandled classification error")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post(
    "/generic-doc-classifier/v2/classify",
    response_model=ClassificationResponse,
    tags=["v2"],
    summary="Classify a document and extract its metadata (v2, block-based for long documents)",
    description=(
        "Same request/response contract as `/v1/classify`. The difference is how the "
        "document is processed internally:\n\n"
        "1. File saved to a temporary path inside the container (same as v1).\n"
        "2. Page count determined (cheap — no OCR needed just to count pages).\n"
        "3. **3 pages or fewer:** processed exactly like `/v1/classify` — same text "
        "extraction function, same single LLM call, same output.\n"
        "4. **More than 3 pages:**\n"
        "   - A first lightweight LLM call (`prompt-classification.txt`) identifies the "
        "contract type: `stf_contract` or `gf_contract`.\n"
        "   - The document is split into consecutive blocks of 3 pages.\n"
        "   - Each block is sent to the type-specific extraction prompt "
        "(`prompt-contract-stf.txt` / `prompt-contract-gf.txt`).\n"
        "   - All partial metadata dicts are consolidated into one object: for fields "
        "reported by more than one block, the value from the **last** block (in page "
        "order) wins.\n"
        "   - A block that fails to parse is skipped (logged) rather than failing the "
        "whole request; only a failure in the initial contract-type call returns `500`.\n\n"
        "**Request format:** `multipart/form-data` with a field named `file`. "
        "Sending `application/json` returns `422`."
    ),
    responses={
        200: {
            "description": "Document classified successfully.",
            "model": ClassificationResponse,
        },
        400: {
            "description": (
                "Document could not be processed:\n"
                "- File is empty or corrupt.\n"
                "- Text extraction returned fewer than 20 characters "
                "(scanned document with poor OCR quality)."
            ),
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "examples": {
                        "empty_text": {
                            "summary": "Not enough text extracted",
                            "value": {
                                "detail": "It was not possible to extract enough text from the document"
                            },
                        }
                    }
                }
            },
        },
        422: {
            "description": (
                "Request validation failed:\n"
                "- `file` field missing from the request.\n"
                "- Wrong `Content-Type` (must be `multipart/form-data`).\n"
                "- Field name does not match `file` exactly."
            ),
            "model": ValidationErrorResponse,
        },
        500: {
            "description": (
                "Internal error during text extraction or LLM classification "
                "(includes a failure of the initial contract-type call for documents "
                "over 3 pages)."
            ),
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "examples": {
                        "llm_error": {
                            "summary": "Ollama error",
                            "value": {"detail": "Classification error with Ollama: connection refused"},
                        }
                    }
                }
            },
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": (
                                    "Document to classify. "
                                    "Accepted formats: PDF, PNG, JPG, TIFF, TXT. "
                                    "Recommended maximum size: 50 MB."
                                ),
                            }
                        },
                    }
                }
            },
        }
    },
)
async def classify_document_v2(
    file: UploadFile = File(..., description="Document to classify (PDF, image, or plain text)."),
):
    tmp_path = None
    try:
        urllib.parse.unquote(file.filename or "document")
        tmp_path = await _save_upload_to_tempfile(file)

        result = _classifier_v2.classify(file.filename, tmp_path)
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Unhandled v2 classification error")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Local dev entry point (Docker uses entrypoint.sh instead)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9292)