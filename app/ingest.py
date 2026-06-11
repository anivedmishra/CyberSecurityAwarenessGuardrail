"""
Document Ingestion Pipeline — CyberGuard RAG Agent
Loads cybersecurity awareness documents, chunks them, and stores in ChromaDB.
"""
import os
import sys
import yaml
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from tqdm import tqdm
from colorama import Fore, Style, init

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.chunking_strategies import ChunkingStrategies, compare_strategies

init(autoreset=True)
load_dotenv()


class DocumentIngestion:
    """
    Ingestion pipeline for CyberGuard.

    Loads PDFs and Markdown files from data/docs/,
    chunks them using the selected strategy, and
    persists embeddings to ChromaDB.
    """

    def __init__(self, config_path: str = "config.yaml", strategy: str = "recursive"):
        """
        Initialise the ingestion pipeline.

        Args:
            config_path: Path to config.yaml.
            strategy:    Chunking strategy — 'fixed' or 'recursive'.
        """
        print(f"{Fore.CYAN}🚀 Initialising CyberGuard Ingestion Pipeline{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}   Chunking Strategy: {strategy.upper()}{Style.RESET_ALL}\n")

        # --- Load config ---
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_file, "r") as f:
            self.config = yaml.safe_load(f)

        # --- Paths ---
        self.docs_dir = Path("data/docs")
        self.vectorstore_dir = Path(self.config["vectordb"]["persist_directory"])
        self.strategy_name = strategy

        # --- Chunking strategy ---
        self.text_splitter = self._get_chunking_strategy(strategy)

        # --- Embeddings ---
        model_name = self.config["embeddings"]["model_name"]
        print(f"{Fore.YELLOW}📥 Loading embedding model: {model_name}{Style.RESET_ALL}")
        try:
            self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
            print(f"{Fore.GREEN}✅ Embedding model loaded{Style.RESET_ALL}\n")
        except Exception as e:
            raise RuntimeError(f"Failed to load embedding model '{model_name}': {e}")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_chunking_strategy(self, strategy: str):
        """Return the correct splitter for the chosen strategy."""
        chunk_size = self.config["chunking"]["chunk_size"]
        chunk_overlap = self.config["chunking"]["chunk_overlap"]

        options = {
            "fixed": ChunkingStrategies.fixed_size(
                chunk_size=500,
                chunk_overlap=50,
            ),
            "recursive": ChunkingStrategies.recursive(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            ),
        }

        if strategy not in options:
            print(
                f"{Fore.YELLOW}⚠️  Unknown strategy '{strategy}', "
                f"defaulting to 'recursive'{Style.RESET_ALL}"
            )
            return options["recursive"]

        return options[strategy]

    def _load_pdf(self, pdf_path: Path) -> List[Document]:
        """Extract pages from a single PDF file."""
        docs = []
        try:
            reader = PdfReader(pdf_path)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": pdf_path.name,
                                "page": page_num,
                                "total_pages": len(reader.pages),
                                "file_type": "pdf",
                            },
                        )
                    )
        except Exception as e:
            print(f"{Fore.RED}❌ Error loading {pdf_path.name}: {e}{Style.RESET_ALL}")
        return docs

    def _load_markdown(self, md_path: Path) -> List[Document]:
        """Load a single Markdown file as one Document."""
        try:
            text = md_path.read_text(encoding="utf-8")
            if text.strip():
                return [
                    Document(
                        page_content=text,
                        metadata={
                            "source": md_path.name,
                            "page": 1,
                            "total_pages": 1,
                            "file_type": "markdown",
                        },
                    )
                ]
        except Exception as e:
            print(f"{Fore.RED}❌ Error loading {md_path.name}: {e}{Style.RESET_ALL}")
        return []

    # ------------------------------------------------------------------
    # Public pipeline steps
    # ------------------------------------------------------------------

    def load_documents(self) -> List[Document]:
        """
        Load all supported files (PDF, Markdown) from data/docs/.

        Returns:
            List of raw Document objects (one per page / file).

        Raises:
            FileNotFoundError: If the docs directory does not exist.
        """
        if not self.docs_dir.exists():
            raise FileNotFoundError(
                f"Documents directory not found: {self.docs_dir.absolute()}\n"
                "Create it and add your cybersecurity PDFs/Markdown files."
            )

        pdf_files = list(self.docs_dir.glob("*.pdf"))
        md_files = list(self.docs_dir.glob("*.md"))
        all_files = pdf_files + md_files

        if not all_files:
            raise ValueError(
                f"No PDF or Markdown files found in {self.docs_dir.absolute()}"
            )

        print(f"{Fore.CYAN}📚 Found {len(pdf_files)} PDF(s) and "
              f"{len(md_files)} Markdown file(s){Style.RESET_ALL}\n")

        documents: List[Document] = []

        for file_path in tqdm(all_files, desc="Loading documents", colour="green"):
            if file_path.suffix.lower() == ".pdf":
                documents.extend(self._load_pdf(file_path))
            elif file_path.suffix.lower() == ".md":
                documents.extend(self._load_markdown(file_path))

        if not documents:
            raise ValueError("All files were empty or failed to load.")

        print(
            f"\n{Fore.GREEN}✅ Loaded {len(documents)} pages/sections "
            f"from {len(all_files)} files{Style.RESET_ALL}\n"
        )
        return documents

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks using the selected strategy.

        Args:
            documents: Raw Document objects from load_documents().

        Returns:
            List of chunked Document objects.

        Raises:
            ValueError: If documents list is empty.
        """
        if not documents:
            raise ValueError("Cannot chunk an empty document list.")

        print(
            f"{Fore.CYAN}✂️  Chunking with "
            f"{self.strategy_name.upper()} strategy...{Style.RESET_ALL}"
        )

        try:
            chunks = self.text_splitter.split_documents(documents)
        except Exception as e:
            raise RuntimeError(f"Chunking failed: {e}")

        if not chunks:
            raise ValueError("Chunking produced zero chunks. Check document content.")

        sizes = [len(c.page_content) for c in chunks]
        print(f"{Fore.GREEN}✅ Created {len(chunks)} chunks{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}   Avg size : {sum(sizes) // len(sizes)} chars{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}   Min size : {min(sizes)} chars{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}   Max size : {max(sizes)} chars{Style.RESET_ALL}\n")

        return chunks

    def create_vectorstore(self, chunks: List[Document]) -> Chroma:
        """
        Embed chunks and persist to ChromaDB.

        Args:
            chunks: Chunked Document objects.

        Returns:
            Chroma vectorstore instance.

        Raises:
            ValueError: If chunks list is empty.
            RuntimeError: If ChromaDB creation fails.
        """
        if not chunks:
            raise ValueError("Cannot create vectorstore from empty chunk list.")

        print(f"{Fore.CYAN}🗄️  Creating ChromaDB vectorstore...{Style.RESET_ALL}")

        try:
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                collection_name=self.config["vectordb"]["collection_name"],
                persist_directory=str(self.vectorstore_dir),
            )
        except Exception as e:
            raise RuntimeError(f"Failed to create vectorstore: {e}")

        print(f"{Fore.GREEN}✅ Vectorstore created{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}   Location   : {self.vectorstore_dir.absolute()}{Style.RESET_ALL}")
        print(
            f"{Fore.YELLOW}   Collection : "
            f"{self.config['vectordb']['collection_name']}{Style.RESET_ALL}"
        )
        print(f"{Fore.YELLOW}   Vectors    : {len(chunks)}{Style.RESET_ALL}\n")

        return vectorstore

    def run(self, run_comparison: bool = False):
        """
        Execute the full ingestion pipeline.

        Args:
            run_comparison: If True, also print a chunking strategy comparison
                            table (useful for generating report data).
        """
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}🛡️  CYBERGUARD RAG — DOCUMENT INGESTION{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}\n")

        # Step 1: Load
        documents = self.load_documents()

        # Optional: print chunking comparison for report
        if run_comparison:
            print(f"{Fore.CYAN}📊 Chunking Strategy Comparison{Style.RESET_ALL}")
            comparison = compare_strategies(documents)
            for name, stats in comparison.items():
                print(f"\n  {Fore.YELLOW}{name}{Style.RESET_ALL}")
                for k, v in stats.items():
                    print(f"    {k}: {v}")
            print()

        # Step 2: Chunk
        chunks = self.chunk_documents(documents)

        # Step 3: Store
        self.create_vectorstore(chunks)

        print(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}🎉 INGESTION COMPLETE{Style.RESET_ALL}")
        print(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}\n")
        print(f"{Fore.CYAN}📊 Summary:{Style.RESET_ALL}")
        print(f"   • Strategy  : {self.strategy_name.upper()}")
        print(f"   • Files     : {len(set(d.metadata['source'] for d in documents))}")
        print(f"   • Pages     : {len(documents)}")
        print(f"   • Chunks    : {len(chunks)}")
        print(f"\n{Fore.YELLOW}🚀 Ready! Run: python -m app.main{Style.RESET_ALL}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CyberGuard document ingestion")
    parser.add_argument(
        "--strategy",
        choices=["fixed", "recursive"],
        default="recursive",
        help="Chunking strategy to use (default: recursive)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Print chunking strategy comparison before ingesting",
    )
    args = parser.parse_args()

    ingestion = DocumentIngestion(strategy=args.strategy)
    ingestion.run(run_comparison=args.compare)
