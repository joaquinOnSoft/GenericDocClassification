"""
Pipeline for the /generic-doc-classifier/v2/classify endpoint.

Behaviour:
    - Documents with `page_threshold` pages or fewer reuse the exact v1
      pipeline (extract_text_from_file + classify_text), so results are
      guaranteed identical to /v1/classify.
    - Longer documents get a first lightweight call to identify the
      contract type (prompt-classification.txt), then their pages are
      split into consecutive blocks of `block_size` pages, each processed
      independently with the type-specific prompt
      (prompt-contract-stf.txt / prompt-contract-gf.txt). All partial
      metadata dicts are then consolidated into a single result.
"""

import json
import logging
from typing import Any, Literal, Optional

from app.utils import (
    ClassificationOnlyResult,
    call_ollama,
    classify_text,
    clean_model_response,
    extract_pages_from_file,
    extract_text_from_file,
    get_page_count,
    load_prompt_from_file,
)

ContractType = Literal["stf_contract", "gf_contract"]

DEFAULT_PAGE_THRESHOLD = 3
DEFAULT_BLOCK_SIZE = 3

PROMPT_FILE_BY_CONTRACT_TYPE: dict[ContractType, str] = {
    "stf_contract": "prompt-contract-stf.txt",
    "gf_contract": "prompt-contract-gf.txt",
}


class PageBlockSplitter:
    """Splits a list of per-page texts into consecutive, fixed-size blocks."""

    @staticmethod
    def split(pages: list[str], block_size: int = DEFAULT_BLOCK_SIZE) -> list[list[str]]:
        if block_size < 1:
            raise ValueError("block_size must be >= 1")
        return [pages[i:i + block_size] for i in range(0, len(pages), block_size)]


class MetadataAggregator:
    """
    Merges the metadata dicts returned by several block-level LLM calls
    into a single consolidated dict.

    Strategy: last non-empty value wins, in page order. If an earlier block
    already populated a field and a later block reports a different value,
    the conflict is logged (not raised) and the later value overwrites it —
    later blocks are assumed more likely to hold the final/updated value.
    """

    @staticmethod
    def merge(metadata_list: list[dict[str, Any]]) -> dict[str, Any]:
        consolidated: dict[str, Any] = {}
        for block_metadata in metadata_list:
            for key, value in block_metadata.items():
                if value in (None, "", [], {}):
                    continue
                if key in consolidated and consolidated[key] != value:
                    logging.warning(
                        f"Metadata conflict for field '{key}': "
                        f"overwriting '{consolidated[key]}' with '{value}'"
                    )
                consolidated[key] = value
        return consolidated


class OllamaMetadataExtractor:
    """Wraps the two kinds of LLM calls needed by the v2 pipeline."""

    @staticmethod
    def _build_prompt(prompt_filename: str, filename: str, text: str) -> str:
        template = load_prompt_from_file(prompt_filename)
        return template + f"""

        **Document context:**
        - Filename: {filename}
        - Content: {text}
        """

    def classify_contract_type(self, filename: str, text: str) -> ContractType:
        """Single call to identify the contract type of the whole document."""
        prompt = self._build_prompt("prompt-classification.txt", filename, text)
        raw = call_ollama(prompt, format_schema=ClassificationOnlyResult.model_json_schema())
        if not raw:
            raise ValueError("Empty response from Ollama during contract-type classification")

        cleaned = clean_model_response(raw)
        result = ClassificationOnlyResult.model_validate_json(cleaned)
        return result.classification

    def extract_block_metadata(self, filename: str, text: str, contract_type: ContractType) -> dict[str, Any]:
        """
        Metadata extraction for a single block of pages. Returns an empty
        dict (rather than raising) on any parsing/format problem, so a bad
        block never brings down the whole request — the caller decides
        whether that's acceptable.
        """
        prompt_file = PROMPT_FILE_BY_CONTRACT_TYPE[contract_type]
        prompt = self._build_prompt(prompt_file, filename, text)
        raw = call_ollama(prompt, format_schema="json")
        if not raw:
            logging.warning(f"Empty response from Ollama for a metadata block of '{filename}'")
            return {}

        cleaned = clean_model_response(raw)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as e:
            logging.warning(f"Could not parse metadata block for '{filename}': {e}")
            return {}

        if isinstance(parsed, dict) and parsed.get("status") == "error":
            logging.warning(f"Ollama reported extraction error for '{filename}': {parsed.get('message')}")
            return {}

        return parsed if isinstance(parsed, dict) else {}


class DocumentClassifierV2:
    """Entry point for the v2 classification pipeline."""

    def __init__(
        self,
        page_threshold: int = DEFAULT_PAGE_THRESHOLD,
        block_size: int = DEFAULT_BLOCK_SIZE,
        extractor: Optional[OllamaMetadataExtractor] = None,
    ):
        self.page_threshold = page_threshold
        self.block_size = block_size
        self.extractor = extractor or OllamaMetadataExtractor()

    def classify(self, filename: str, file_path: str) -> dict[str, Any]:
        """
        Classify a document, choosing the short (v1-identical) path or the
        block-based path depending on its page count.

        Raises ValueError on insufficient extracted text (caller maps this
        to a 400 response, as v1 does).
        """
        page_count = get_page_count(file_path)
        logging.info(f"'{filename}' has {page_count} page(s) — v2 pipeline")

        if page_count <= self.page_threshold:
            return self._classify_short_document(filename, file_path)

        return self._classify_long_document(filename, file_path)

    def _classify_short_document(self, filename: str, file_path: str) -> dict[str, Any]:
        """Identical to v1: same extraction function, same classification call."""
        text = extract_text_from_file(file_path)
        if not text or len(text.strip()) < 20:
            raise ValueError("It was not possible to extract enough text from the document")
        return classify_text(filename, text)

    def _classify_long_document(self, filename: str, file_path: str) -> dict[str, Any]:
        pages = extract_pages_from_file(file_path)
        full_text = "\n".join(pages)
        if not full_text or len(full_text.strip()) < 20:
            raise ValueError("It was not possible to extract enough text from the document")

        logging.debug("Starting document classification...")
        contract_type = self.extractor.classify_contract_type(filename, full_text)

        logging.debug(f"Contract type: {contract_type}")

        blocks = PageBlockSplitter.split(pages, self.block_size)
        metadata_per_block: list[dict[str, Any]] = []
        for i, block in enumerate(blocks, start=1):
            logging.debug("---------------------")
            logging.debug(f"Processing block: {i}")
            logging.debug("---------------------")

            block_text = "\n".join(block)
            if not block_text.strip():
                continue
            try:
                metadata_per_block.append(
                    self.extractor.extract_block_metadata(filename, block_text, contract_type)
                )
            except Exception as e:
                # A single bad block should not fail the whole document.
                logging.warning(f"Skipping block {i}/{len(blocks)} for '{filename}' due to error: {e}")

        consolidated_metadata = MetadataAggregator.merge(metadata_per_block)
        return {"classification": contract_type, "metadata": consolidated_metadata}
