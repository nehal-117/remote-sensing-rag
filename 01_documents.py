"""
Step 1: Documents
------------------
Extracts the raw chapter text from the source book (remote_sensing.pdf) using
the manually verified chapter/page boundaries.

Running this file directly extracts the chapters and caches them to
data/raw_documents.json so the rest of the pipeline (and the deployed
Streamlit app) does not need to re-open the PDF with PyMuPDF every time.
"""

import json
from pathlib import Path

import fitz  # PyMuPDF

BOOK_PATH = Path(__file__).parent / "remote_sensing.pdf"
DATA_DIR = Path(__file__).parent / "data"
RAW_DOCUMENTS_PATH = DATA_DIR / "raw_documents.json"

# (chapter_id, title, part_number, part_name, start_page) - verified once
# against the book's table of contents.
CHAPTER_BOUNDARIES = [
    (1, "Introduction to Challenges and Future Directions in Remote Sensing and GIScience", "I", "General Introduction", 11),
    (2, "Environmental and Livelihood Impact Assessment of the 2013 Flash Flood, Uttarakhand", "II", "Sustainable Natural Resources Management", 17),
    (3, "Assessment of Vegetation Vigor Using Integrated Synthetic Aperture Radars", "II", "Sustainable Natural Resources Management", 41),
    (4, "Landslide Susceptibility Mapping Using Bivariate Frequency Ratio Model (Assam)", "II", "Sustainable Natural Resources Management", 65),
    (5, "Retreating Glacier Dynamics in Uttarakhand Using Optical Sensor Time Series", "II", "Sustainable Natural Resources Management", 80),
    (6, "Studying the Impact of Urbanization on HYV Rice Fields Using RISAT-1 Datasets", "III", "Urban Growth Management", 100),
    (7, "Identification of Impervious Built-Up Surface Features (Novel Optical Built-Up Index)", "III", "Urban Growth Management", 116),
    (8, "Subsidence Assessment of Building Blocks in Hanoi Using TerraSAR-X and PSInSAR", "III", "Urban Growth Management", 130),
    (9, "Analysis of Land Use/Land Cover Mapping for Hisar District, Haryana", "III", "Urban Growth Management", 154),
    (10, "A Spatial Investigation of Solar Resource Energy Potential in Indian Solar Cities", "IV", "Challenges and Future Directions in GIScience", 170),
    (11, "Mapping Rice Growth Stages Employing MODIS NDVI and ALOS AVNIR-2", "IV", "Challenges and Future Directions in GIScience", 186),
    (12, "Habitat Suitability Mapping of Sloth Bear Using a GIS-Based Fuzzy AHP", "IV", "Challenges and Future Directions in GIScience", 205),
    (13, "Estimation of Air Pollution Using Regression Modelling (Mumbai Region)", "IV", "Challenges and Future Directions in GIScience", 228),
    (14, "Mapping Agriculture Productivity Variability for SAARC Nations Under Climate Change", "IV", "Challenges and Future Directions in GIScience", 247),
    (15, "Future Direction of GIScience for Revolution in Science and Society", "V", "GIScience for Revolution in Science and Society", 262),
]


def extract_raw_chapters(pdf_path=BOOK_PATH, boundaries=CHAPTER_BOUNDARIES):
    """Open the book PDF and slice it into chapters using the page boundaries."""
    pdf_document = fitz.open(pdf_path)
    page_texts = [page.get_text() for page in pdf_document]
    total_pages = len(page_texts)
    pdf_document.close()

    start_pages = [b[4] for b in boundaries] + [total_pages]

    raw_documents = []
    for i, (chapter_id, title, part, part_name, start_page) in enumerate(boundaries):
        end_page = start_pages[i + 1]
        raw_text = "\n".join(page_texts[start_page:end_page])
        raw_documents.append(
            {
                "document_id": chapter_id,
                "title": title,
                "part": part,
                "part_name": part_name,
                "domain": "remote_sensing_giscience",
                "text": raw_text,
            }
        )
    return raw_documents


def load_documents():
    """Load cached raw documents if present, otherwise extract from the PDF."""
    if RAW_DOCUMENTS_PATH.exists():
        with open(RAW_DOCUMENTS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return extract_raw_chapters()


documents = load_documents()


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    docs = extract_raw_chapters()
    with open(RAW_DOCUMENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"Extracted {len(docs)} chapters -> {RAW_DOCUMENTS_PATH}")
