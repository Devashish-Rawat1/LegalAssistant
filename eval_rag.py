"""
Evaluate the RAG pipeline (retrieval, generation, optional LLM judges).

    python eval_rag.py --retrieval-only          # free and fast, no LLM calls
    python eval_rag.py --judge --ctx-eval        # full run with LLM grading

Run `python eval_rag.py --help` for all options. Code lives in legalassistant/evaluation/.
"""

from legalassistant.evaluation.cli import main

if __name__ == "__main__":
    main()
