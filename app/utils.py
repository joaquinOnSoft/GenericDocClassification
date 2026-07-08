from __future__ import annotations

import logging
import os
import re
from typing import Any, Literal, Optional, Union

import magic
import ollama
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
from pydantic import BaseModel, Field
from pypdf import PdfReader

logging.basicConfig(level=logging.DEBUG)


# -------------------------------------------------------------
# New ClassificationResult definition with flexible metadata
# -------------------------------------------------------------



class StfMetadata(BaseModel):
    borrower: Optional[str] = None
    guarantor: Optional[Union[str, list[str]]] = None
    financing_institution_lender: Optional[Union[str, list[str]]] = None
    agent: Optional[str] = None
    guarantees_agent: Optional[str] = None
    parent_company: Optional[str] = None
    total_debt_amount: Optional[float] = None
    tranche_amount: Optional[float] = None
    tranche_amount_repayment: Optional[float] = None
    tranche_start: Optional[str] = None
    tranche_end_maturity_date: Optional[str] = None
    repayment_start: Optional[str] = None
    repayment_end: Optional[str] = None
    signature_date: Optional[str] = None
    effective_date: Optional[str] = None
    availability_date: Optional[str] = None
    due_date: Optional[str] = None
    hedge_provider: Optional[str] = None
    obligation_to_hedge_interest_rate: Optional[str] = None
    obligation_to_hedge_exchange_rate: Optional[str] = None
    fee_amount: Optional[float] = None
    fee_calculation_method: Optional[str] = None
    fee_frequency: Optional[str] = None
    interest_rate_payment_periodicity: Optional[str] = None
    reference_interest_rate: Optional[str] = None
    interest_rate_margin: Optional[float] = None
    default_interest_rate_condition: Optional[str] = None
    conditions_early_voluntary_repayment: Optional[str] = None
    conditions_early_mandatory_repayment: Optional[str] = None
    events_of_default: Optional[str] = None
    cashsweep_obligation: Optional[str] = None


class GfMetadata(BaseModel):
    currency: Optional[str] = None
    applicable_law: Optional[str] = None
    floor: Optional[float] = None
    fee_rate: Optional[float] = None
    interpolated: Optional[bool] = None
    business_days: Optional[int] = None
    business_days_convention: Optional[str] = None
    exporter: Optional[str] = None
    importer: Optional[str] = None
    borrower_country: Optional[str] = None
    eca_product: Optional[str] = None
    type_of_insurer: Optional[str] = None
    name_of_insurer: Optional[str] = None
    percentage_of_cover: Optional[float] = None
    policy_reference: Optional[str] = None
    guarantee_grace_period: Optional[str] = None
    premium_amount: Optional[float] = None
    cari_cirr_rate: Optional[float] = None
    cari_margin: Optional[float] = None
    cari_additional_margin: Optional[float] = None
    cari_number: Optional[int] = None


class StfResult(BaseModel):
    classification: Literal["stf_contract"]
    metadata: StfMetadata


class GfResult(BaseModel):
    classification: Literal["gf_contract"]
    metadata: GfMetadata


class ErrorResult(BaseModel):
    status: Literal["error"]
    code: Literal["CONTRACT_PARSING_FAILED"]
    message: str
    timestamp: str


class ClassificationResult(BaseModel):
    classification: Literal["stf_contract", "gf_contract"]
    metadata: dict[str, Any] = Field(default_factory=dict)

# -------------------------------------------------------------
# Extracting text from various file formats
# -------------------------------------------------------------

def extract_text_from_file(file_path: str) -> str:
    """Extract text from a PDF, image or plain text using OCR if necessary."""
    mime = magic.from_file(file_path, mime=True)
    text = ""

    try:
        if mime == "application/pdf":
            # Try direct extraction
            reader = PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
            # If there is no text, apply OCR
            if not text.strip():
                logging.info("PDF with no detectable text, using OCR")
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
            # Fallback: try as an image
            text = pytesseract.image_to_string(Image.open(file_path), lang="spa+eng")
    except Exception as e:
        logging.error(f"Error extracting text: {e}")
        return ""

    return text.strip()


# -------------------------------------------------------------
# Helper to clean Markdown code blocks from model responses
# -------------------------------------------------------------

def clean_model_response(raw_response: str) -> str:
    """
    Extract JSON from a model response that may be wrapped in markdown code blocks.
    Handles ```json, ```, and plain text with embedded JSON.
    """
    cleaned = raw_response.strip()

    # Pattern to match Markdown code blocks: ```json ... ``` or ``` ... ```
    code_block_pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
    match = re.search(code_block_pattern, cleaned, re.DOTALL)

    if match:
        # Extract the content inside the code block
        return match.group(1).strip()

    # If no code block found, try to find the first JSON object directly
    json_pattern = r"\{.*\}"
    match = re.search(json_pattern, cleaned, re.DOTALL)
    if match:
        return match.group(0).strip()

    # If all else fails, return the original response
    return cleaned


# -------------------------------------------------------------
# Load prompt template from file
# -------------------------------------------------------------

def load_prompt_from_file(filename: str = "prompt.txt") -> str:
    """
    Loads the prompt template from a text file located in the project root.
    The file should contain placeholders {filename} and {text_limit} for dynamic content.
    """
    # Get the root directory of the project (assuming this script is in the root or a subfolder)
    # If this script is in the root, __file__ works directly.
    # If it's in a subfolder (e.g., src/), you might need os.path.dirname(os.path.dirname(__file__))
    root_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(root_dir, filename)

    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        logging.error(f"Prompt file not found at: {prompt_path}")
        # Fallback to a minimal prompt if file is missing to prevent crash
        raise
    except Exception as e:
        logging.error(f"Error reading prompt file: {e}")
        raise


# -------------------------------------------------------------
# Date classification and extraction using LLM
# -------------------------------------------------------------

def classify_text(filename: str, text: str) -> dict:
    """
    Send the text to Ollama, and it returns a dictionary
    with the keys 'category' and 'doc_date'. The model extracts the date from the content.
    """
    # Limit the length to prevent the model from becoming overloaded
    #text_limit = text[:3000]
    text_limit = text

    # Load the prompt template from the external file
    prompt_template = load_prompt_from_file("prompt.txt")

    # Format the prompt with the specific filename and text content
    # Ensure your prompt.txt file contains {filename} and {text_limit} where you want these inserted.
    prompt = prompt_template + f"""
    
        ## DOCUMENT TO ANALYZE
        - Filename: {filename}
        - Content: {text_limit}
        """

    try:
        # Call Ollama with JSON format forced via Pydantic schema
        """
        response = ollama.generate(
            model= os.getenv("OLLAMA_MODEL_NAME", "qwen2.5:14b"),
            prompt=prompt,
            format=ClassificationResult.model_json_schema(),
            options={"temperature": 0.0}
        )
        """

        response = ollama.generate(
            model= os.getenv("OLLAMA_MODEL_NAME", "qwen2.5:14b"),
            prompt=prompt,
            format=ClassificationResult.model_json_schema()
        )

        raw = response.get('response', '').strip()
        if not raw:
            logging.error("The model response is empty")
            return {"category": "Error", "doc_date": None}

        # Clean the response to remove Markdown code blocks
        cleaned_raw = clean_model_response(raw)
        logging.info(f"Cleaned response: {cleaned_raw[:200]}...")

        # Validate with Pydantic using the cleaned response
        result = ClassificationResult.model_validate_json(json_data=cleaned_raw)
        return result.model_dump()

    except Exception as e:
        logging.error(f"Classification error with Ollama: {e}")
        return {"category": "Error", "doc_date": None}