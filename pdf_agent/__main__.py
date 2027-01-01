"""Ask questions in the terminal: python -m pdf_agent file.pdf"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from groq import APIError
from langchain_core.messages import AIMessage, HumanMessage

from pdf_agent.chat import make_llm, standalone_question, stream_answer
from pdf_agent.document import PdfError, chunk_pages, extract_pages
from pdf_agent.index import HybridIndex, load_models


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")  # piped output on Windows is cp1252, and answers contain U+202F
    if len(sys.argv) != 2:
        sys.exit("usage: python -m pdf_agent file.pdf")
    if not (key := os.getenv("GROQ_API_KEY")):
        sys.exit("Set GROQ_API_KEY in the environment or in .env")
    try:
        chunks = chunk_pages(extract_pages(Path(sys.argv[1]).read_bytes()))
    except (OSError, PdfError) as e:
        sys.exit(str(e))

    index, llm, history = HybridIndex(chunks, *load_models()), make_llm(key), []
    print(f"Indexed {len(chunks)} chunks. Press Ctrl+C to quit.")
    while True:
        try:
            if not (question := input("\n> ").strip()):
                continue
            answer = ""
            for token in stream_answer(
                llm, question, index.select(standalone_question(llm, question, history)), history
            ):
                print(token, end="", flush=True)
                answer += token
            print()
            history += [HumanMessage(question), AIMessage(answer)]
        except APIError as e:
            print(f"\nGroq error: {e.message}")
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == "__main__":
    main()
