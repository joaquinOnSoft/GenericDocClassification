import logging
import os
import re
from typing import Any, Literal

import magic
import ollama
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
from pydantic import BaseModel, Field
from pypdf import PdfReader

logging.basicConfig(level=logging.DEBUG)


# ---------------------------------------------------------------------------
# Pydantic schema — drives Ollama structured output via format=
# ---------------------------------------------------------------------------

class ClassificationResult(BaseModel):
    """
    Schema passed to Ollama via format= to force structured JSON output.

    - classification: must be exactly "stf_contract" or "gf_contract".
    - metadata: flat dict of extracted fields; keys and presence depend on
      the classification category (see prompt.txt for the full field list).
    """
    classification: Literal["stf_contract", "gf_contract"]
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClassificationOnlyResult(BaseModel):
    """
    Schema for the lightweight, metadata-free classification call used by
    the v2 pipeline (prompt-classification.txt) to identify the contract
    type before processing it block by block.
    """
    classification: Literal["stf_contract", "gf_contract"]


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_text_from_file(file_path: str) -> str:
    """
    Extract text from a PDF, image, or plain-text file.
    For PDFs, attempts direct extraction first; falls back to OCR (Tesseract)
    if no selectable text is found (i.e. scanned document).
    """
    mime = magic.from_file(file_path, mime=True)
    text = ""

    try:
        # Fallback: If Magic doesn't recognize the file type, use the file extension
        if mime == "application/octet-stream":
            ext = os.path.splitext(file_path)[1].lower()
            mime_by_ext = {
                ".pdf": "application/pdf",
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".tiff": "image/tiff",
                ".tif": "image/tiff",
                ".txt": "text/plain",
            }
            mime = mime_by_ext.get(ext, "application/octet-stream")
            logging.info(f"MIME fallback by extension '{ext}': {mime}")
        elif mime == "application/pdf":
            # Direct text extraction
            reader = PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
            # OCR fallback for scanned PDFs
            if not text.strip():
                logging.info("PDF with no selectable text — applying OCR")
                images = convert_from_path(file_path)
                for img in images:
                    text += pytesseract.image_to_string(img, lang="spa+eng")

        elif mime.startswith("image/"):
            img = Image.open(file_path)
            text = pytesseract.image_to_string(img, lang="spa+eng")

        elif mime == "text/plain":
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

        else:
            # Generic fallback: attempt OCR
            logging.warning(f"Unsupported MIME type '{mime}' — attempting OCR fallback")
            text = pytesseract.image_to_string(Image.open(file_path), lang="spa+eng")

    except Exception as e:
        logging.error(f"Error extracting text from {file_path}: {e}")
        return ""

    return text.strip()


# ---------------------------------------------------------------------------
# Page-aware extraction (used by the v2 pipeline only)
# ---------------------------------------------------------------------------

def _resolve_mime(file_path: str) -> str:
    """Shared MIME resolution logic (magic + extension fallback)."""
    mime = magic.from_file(file_path, mime=True)
    if mime == "application/octet-stream":
        ext = os.path.splitext(file_path)[1].lower()
        mime_by_ext = {
            ".pdf": "application/pdf",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".tiff": "image/tiff",
            ".tif": "image/tiff",
            ".txt": "text/plain",
        }
        mime = mime_by_ext.get(ext, "application/octet-stream")
        logging.info(f"MIME fallback by extension '{ext}': {mime}")
    return mime


def get_page_count(file_path: str) -> int:
    """
    Return the number of pages of a document WITHOUT extracting its text
    (cheap — used to decide whether the v2 pipeline can take the v1
    shortcut). PDFs report their real page count; any other supported
    format (image, plain text) is treated as a single page.
    """
    mime = _resolve_mime(file_path)

    if mime == "application/pdf":
        try:
            return len(PdfReader(file_path).pages)
        except Exception as e:
            logging.error(f"Error counting PDF pages for {file_path}: {e}")
            return 1

    return 1


def extract_pages_from_file(file_path: str) -> list[str]:
    """
    Extract text from a document as a list of per-page strings.

    - PDF: one element per page (direct extraction; falls back to
      per-page OCR if the document has no selectable text at all, i.e. a
      scanned PDF).
    - Image / plain text: the whole document is a single "page".

    Only called for documents above the v2 block-processing threshold, to
    avoid paying the (possibly expensive, OCR-based) per-page extraction
    cost on short documents.
    """
    mime = _resolve_mime(file_path)
    pages: list[str] = []

    try:
        if mime == "application/pdf":
            reader = PdfReader(file_path)
            pages = [(page.extract_text() or "") for page in reader.pages]

            if not any(p.strip() for p in pages):
                logging.info("PDF with no selectable text — applying OCR per page")
                images = convert_from_path(file_path)
                pages = [pytesseract.image_to_string(img, lang="spa+eng") for img in images]

        elif mime.startswith("image/"):
            img = Image.open(file_path)
            pages = [pytesseract.image_to_string(img, lang="spa+eng")]

        elif mime == "text/plain":
            with open(file_path, "r", encoding="utf-8") as f:
                pages = [f.read()]

        else:
            logging.warning(f"Unsupported MIME type '{mime}' — attempting OCR fallback")
            pages = [pytesseract.image_to_string(Image.open(file_path), lang="spa+eng")]

    except Exception as e:
        logging.error(f"Error extracting pages from {file_path}: {e}")
        return []

    return [p.strip() for p in pages]


# ---------------------------------------------------------------------------
# Response cleanup (safety net — normally not needed when format= is used)
# ---------------------------------------------------------------------------

def clean_model_response(raw_response: str) -> str:
    """
    Strip Markdown code fences from a model response and return the raw JSON.
    Handles ```json ... ```, ``` ... ```, and plain JSON objects.
    This is a safety net; when Ollama's format= is active the response should
    already be clean JSON.
    """
    cleaned = raw_response.strip()

    # Match ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: extract first {...} block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        return match.group(0).strip()

    return cleaned


# ---------------------------------------------------------------------------
# Prompt loader
# ---------------------------------------------------------------------------

def load_prompt_from_file(filename: str = "prompt.txt") -> str:
    """
    Load the prompt template from a file co-located with this module.
    The template is appended with the document filename and content at
    call time inside classify_text().
    """
    root_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(root_dir, filename)

    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        logging.error(f"Prompt file not found: {prompt_path}")
        raise
    except Exception as e:
        logging.error(f"Error reading prompt file: {e}")
        raise


# ---------------------------------------------------------------------------
# Generic Ollama call wrapper (shared by classify_text and the v2 pipeline)
# ---------------------------------------------------------------------------

def call_ollama(prompt: str, format_schema: dict | str | None = None, temperature: float = 0.0) -> str:
    """
    Thin wrapper around ollama.generate() that returns the raw response text.

    format_schema can be:
        - a JSON schema dict (e.g. SomeModel.model_json_schema()) to force a
          fixed structure,
        - the literal string "json" for generic JSON-mode (structure not
          enforced, only "must be valid JSON"),
        - None for free-form text.
    """
    response = ollama.generate(
        model=os.getenv("OLLAMA_MODEL_NAME", "qwen2.5:14b"),
        prompt=prompt,
        format=format_schema,
        options={"temperature": temperature},
    )
    return response.get("response", "").strip()


# ---------------------------------------------------------------------------
# LLM classification
# ---------------------------------------------------------------------------

def classify_text(filename: str, text: str) -> dict:
    """
    Send the extracted document text to Ollama and return a dict with:
        {
            "classification": "stf_contract" | "gf_contract",
            "metadata": { <field>: <value>, ... }
        }

    Ollama is called with format=ClassificationResult.model_json_schema() to
    enforce the output structure at the model level, bypassing free-form generation.
    Temperature is set to 0 for deterministic, fact-only extraction.
    """
    # Optional: limit text length to avoid overloading the context window.
    # Uncomment and adjust MAX_TEXT_CHARS via env var if needed.
    max_chars = int(os.getenv("MAX_TEXT_CHARS", 0))
    text_limit = text[:max_chars] if max_chars > 0 else text

    prompt_template = load_prompt_from_file("prompt.txt")
    prompt = prompt_template + f"""

        **Document context:**
        - Filename: {filename}
        - Content: {text_limit}
        """

    try:
        raw = call_ollama(prompt, format_schema=ClassificationResult.model_json_schema())
        if not raw:
            logging.error("Empty response from Ollama")
            return {"classification": "error", "metadata": {}}

        cleaned_raw = clean_model_response(raw)
        logging.info(f"LLM response (first 300 chars): {cleaned_raw[:300]}")

        result = ClassificationResult.model_validate_json(json_data=cleaned_raw)
        return result.model_dump()

    except Exception as e:
        logging.error(f"Classification error: {e}")
        return {"classification": "error", "metadata": {}}