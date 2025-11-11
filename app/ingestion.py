import re
from PyPDF2 import PdfReader

# OCR deps (safe import, used only if needed)
try:
    from pdf2image import convert_from_path
    import pytesseract
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

def _normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()

def extract_text_from_pdf(path: str) -> str:
    """Extract text via PyPDF2; if nothing found and OCR available, fall back to OCR."""
    # 1) Try native text
    try:
        reader = PdfReader(path)
        pieces = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                pieces.append(t)
        text = _normalize_spaces(" ".join(pieces))
        if text:
            return text
    except Exception:
        pass

    # 2) OCR fallback for scanned PDFs
    if OCR_AVAILABLE:
        try:
            images = convert_from_path(path, dpi=200)  # requires poppler
            ocr_text = []
            for img in images:
                t = pytesseract.image_to_string(img)
                if t:
                    ocr_text.append(t)
            return _normalize_spaces(" ".join(ocr_text))
        except Exception:
            return ""
    # No text found
    return ""

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150):
    text = _normalize_spaces(text)
    if not text:
        return []
    chunks, i = [], 0
    step = max(chunk_size - overlap, 1)
    while i < len(text):
        chunks.append(text[i:i+chunk_size])
        if i + chunk_size >= len(text):
            break
        i += step
    return chunks
