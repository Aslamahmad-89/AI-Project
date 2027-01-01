
from io import BytesIO
from pypdf import PdfReader

def validate_uploaded_file(uploaded_file):

    allowed_extensions = [".pdf", ".txt"]
    max_size = 10 * 1024 * 1024  # 10 MB

    filename = uploaded_file.name.lower()

    # Check extension
    if not any(filename.endswith(ext) for ext in allowed_extensions):
        raise ValueError(
            "Only PDF and TXT files are supported."
        )

    # Check file size
    file_size = uploaded_file.size

    if file_size > max_size:
        raise ValueError(
            "File size exceeds the 10 MB limit."
        )

    if file_size == 0:
        raise ValueError("Uploaded file is empty.")

    # Check actual file content
    file_bytes = uploaded_file.getvalue()

    if filename.endswith(".pdf") and not file_bytes.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file.")

    if not file_bytes.strip():
        raise ValueError("Uploaded file contains no data.")

    return True



def extract_text(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):

        pdf = PdfReader(
            BytesIO(uploaded_file.getvalue())
        )

        pages = []

        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                pages.append(
                    f"[Page {page_number}]\n{text}"
                )

        return "\n\n".join(pages)

    elif filename.endswith(".txt"):

        return uploaded_file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

    else:
        raise ValueError(
            "Only PDF and TXT files are supported."
        )


def split_into_chunks(
    text,
    chunk_size=800,
    overlap=120
):

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks
