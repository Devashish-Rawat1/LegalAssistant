"""
Build the searchable knowledge base: statute PDFs -> clean text -> chunks -> embeddings -> Chroma.

    python build_knowledge_base.py

Reads data/raw_pdfs/*.pdf and writes chroma_db_legal_bot_part1/. Delete that folder first for
a clean rebuild (Chroma appends otherwise). Embeddings are local; no API key is needed.
The stages live in legalassistant/ingestion/.
"""

from legalassistant.ingestion.pipeline import main
from legalassistant.logging_config import configure_logging

if __name__ == "__main__":
    configure_logging()
    main()
