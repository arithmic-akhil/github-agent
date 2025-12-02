import json
import logging
import os
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any
from typing import List
from typing import Optional

import dateutil.relativedelta
import dateutil.relativedelta
from dateutil import parser as date_parser
from langchain.retrievers import EnsembleRetriever
from langchain_community.document_loaders import GithubFileLoader, GitHubIssuesLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from tree_sitter import TreeSitterRepoParser, create_code_file_filter

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(handler)


class SqliteBM25Retriever(BaseRetriever):
    """SQLite FTS5-based BM25 retriever - avoids Pydantic conflicts"""

    def __init__(self, db_path: str, doc_type: str, k: int = 10):
        super().__init__()
        self._db_path = db_path
        self._doc_type = doc_type
        self._k = k
        self._table_name = f"fts_{doc_type}"
        self._backing_table = f"documents_{doc_type}"

        logger.info(
            "Initializing SqliteBM25Retriever for doc_type=%s with db_path=%s",
            doc_type,
            db_path,
        )
        self._load_or_create_store()

    @property
    def db_path(self):
        return self._db_path

    @property
    def doc_type(self):
        return self._doc_type

    @property
    def k(self):
        return self._k

    @property
    def table_name(self):
        return self._table_name

    @property
    def backing_table(self):
        return self._backing_table

    def _load_or_create_store(self):
        """Create schema + FTS5 index if not already present"""
        logger.debug(
            "Creating/loading store for table=%s backing_table=%s",
            self._table_name,
            self._backing_table,
        )
        with sqlite3.connect(self.db_path) as conn:
            # backing table
            conn.execute(
                f"""
                       CREATE TABLE IF NOT EXISTS {self._backing_table} (
                           rowid INTEGER PRIMARY KEY,
                           doc_id TEXT UNIQUE,
                           content TEXT,
                           metadata TEXT
                       );
                       """
            )
            logger.debug("Ensured backing table %s exists", self._backing_table)
            # FTS5 table
            conn.execute(
                f"""
                       CREATE VIRTUAL TABLE IF NOT EXISTS {self._table_name} USING fts5(
                           doc_id,
                           content,
                           metadata,
                           content='{self._backing_table}',
                           content_rowid='rowid'
                       );
                       """
            )
            logger.debug("Ensured FTS5 table %s exists", self._table_name)
            # triggers
            conn.execute(
                f"""
                       CREATE TRIGGER IF NOT EXISTS {self._table_name}_ai
                       AFTER INSERT ON {self._backing_table} BEGIN
                           INSERT INTO {self._table_name}(rowid, doc_id, content, metadata) 
                           VALUES (new.rowid, new.doc_id, new.content, new.metadata);
                       END;
                       """
            )
            conn.execute(
                f"""
                       CREATE TRIGGER IF NOT EXISTS {self._table_name}_ad
                       AFTER DELETE ON {self._backing_table} BEGIN
                           INSERT INTO {self._table_name}({self._table_name}, rowid, doc_id, content, metadata) 
                           VALUES('delete', old.rowid, old.doc_id, old.content, old.metadata);
                       END;
                       """
            )
            conn.execute(
                f"""
                       CREATE TRIGGER IF NOT EXISTS {self._table_name}_au
                       AFTER UPDATE ON {self._backing_table} BEGIN
                           INSERT INTO {self._table_name}({self._table_name}, rowid, doc_id, content, metadata) 
                           VALUES('delete', old.rowid, old.doc_id, old.content, old.metadata);
                           INSERT INTO {self._table_name}(rowid, doc_id, content, metadata) 
                           VALUES (new.rowid, new.doc_id, new.content, new.metadata);
                       END;
                       """
            )
            logger.info("Database schema and triggers ensured for %s", self._doc_type)

    def add_documents(self, documents: List[Document]):
        """Insert docs into persistent store (backing table → triggers sync FTS)"""
        logger.info("Adding %d documents to %s", len(documents), self._backing_table)
        with sqlite3.connect(self.db_path) as conn:
            for i, doc in enumerate(documents):
                doc_id = f"{self._doc_type}_{i}_{hash(doc.page_content)}"
                metadata_json = json.dumps(doc.metadata)
                try:
                    conn.execute(
                        f"""
                           INSERT OR REPLACE INTO {self._backing_table} 
                           (doc_id, content, metadata) VALUES (?, ?, ?)
                           """,
                        (doc_id, doc.page_content, metadata_json),
                    )
                    logger.debug(
                        "Inserted doc_id=%s into %s", doc_id, self._backing_table
                    )
                except Exception as e:
                    logger.error("Failed to insert document %s: %s", doc_id, str(e))

    def search(self, query: str) -> List[Document]:
        """Query FTS5 with BM25 ranking"""
        logger.info("Searching for query='%s' in table=%s", query, self._table_name)
        query = self.sanitize_fts5_query(query)
        with sqlite3.connect(self.db_path) as conn:
            try:
                cursor = conn.execute(
                    f"""
                       SELECT content, metadata, bm25({self._table_name}) as score
                       FROM {self._table_name}
                       WHERE {self._table_name} MATCH ?
                       ORDER BY score
                       LIMIT ?
                       """,
                    (query, self._k),
                )
                results = []
                for content, metadata_json, score in cursor.fetchall():
                    metadata = json.loads(metadata_json)
                    metadata["bm25_score"] = score
                    results.append(Document(page_content=content, metadata=metadata))
                logger.debug(
                    "Search returned %d results for query='%s'", len(results), query
                )
                return results
            except Exception as e:
                logger.error("Search failed for query='%s': %s", query, str(e))
                return []

    # def load_documents(self) -> List[Document]:
    #     """Load all docs from persistent store"""
    #     docs = []
    #     with sqlite3.connect(self.db_path) as conn:
    #         cursor = conn.execute(
    #             f"SELECT content, metadata FROM {self._backing_table}"
    #         )
    #         for content, metadata_json in cursor.fetchall():
    #             metadata = json.loads(metadata_json)
    #             docs.append(Document(page_content=content, metadata=metadata))
    #     return docs

    def _get_relevant_documents(self, query: str) -> List[Document]:
        logger.info("Fetching relevant documents for query='%s' ", query)
        return self.search(query)

    def sanitize_fts5_query(self, query: str) -> str:
        logger.info("Sanitizing query='%s' ", query)
        if not query:
            return ""

        # Normalize commas into spaces
        query = re.sub(r"[,\n]", " ", query)

        # Remove quotes, parentheses, semicolons, colons
        query = re.sub(r"[\"'();:]", "", query)

        return query


class FaissVectorRetriever:
    """FAISS + SQLite vector retriever - avoids Pydantic conflicts"""

    def __init__(self, db_path: str, doc_type: str, embedder, session_id, k: int = 10):
        self._db_path = db_path
        self._doc_type = doc_type
        self._embedder = embedder
        self._k = k
        self._faiss_path = f"{db_path}_{session_id}_{doc_type}_faiss"
        self._vector_store = None
        self._load_or_create_store()
        self.session_id = session_id
        logger.info(
            f"Initialized FaissVectorRetriever for doc_type={doc_type}, session_id={session_id}, k={k}"
        )

    @property
    def db_path(self):
        return self._db_path

    @property
    def doc_type(self):
        return self._doc_type

    @property
    def embedder(self):
        return self._embedder

    @property
    def k(self):
        return self._k

    @property
    def faiss_path(self):
        return self._faiss_path

    @property
    def vector_store(self):
        return self._vector_store

    def _load_or_create_store(self):
        """Load existing FAISS index or create new one"""
        if os.path.exists(f"{self._faiss_path}"):
            logger.info(f"Loading existing FAISS index for {self._doc_type}...")
            try:
                self._vector_store = FAISS.load_local(
                    self._faiss_path,
                    self._embedder,
                    allow_dangerous_deserialization=True,
                )
                logger.info(f"Successfully loaded FAISS index for {self._doc_type}")
            except Exception as e:
                logger.error(f"Error loading FAISS index for {self._doc_type}: {e}")
                logger.info(f"Creating new FAISS index for {self._doc_type}...")
                self._create_empty_store()
        else:
            logger.info(f"Creating new FAISS index for {self._doc_type}...")
            self._create_empty_store()

    def _create_empty_store(self):
        """Create empty vector store"""
        logger.debug(f"Creating empty FAISS store for {self._doc_type}")
        sample_doc = Document(page_content="init", metadata={})
        self._vector_store = FAISS.from_documents([sample_doc], self._embedder)

    def add_documents(self, documents: List[Document]):
        """Add documents to FAISS index in batches"""
        if not documents:
            logger.warning("No documents provided to add to FAISS index")
            return

        logger.info(f"Adding {len(documents)} documents to FAISS index")
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            logger.debug(f"Processing batch {i // batch_size + 1}")
            if self._vector_store.index.ntotal == 0:
                self._vector_store = FAISS.from_documents(batch, self._embedder)
            else:
                self._vector_store.add_documents(batch)

        self.save()
        logger.info(f"Finished adding documents to FAISS index for {self._doc_type}")

    def save(self):
        """Save FAISS index to disk"""
        if self._vector_store:
            self._vector_store.save_local(self._faiss_path)
            logger.info(f"FAISS index saved to {self._faiss_path}")

    def as_retriever(self, **kwargs):
        """Return as LangChain retriever"""
        search_kwargs = kwargs.get("search_kwargs", {"k": self._k})
        logger.debug(
            f"Returning FAISS retriever for {self._doc_type} with search_kwargs={search_kwargs}"
        )
        return self._vector_store.as_retriever(search_kwargs=search_kwargs)


class HybridRetriever:
    """Custom hybrid retriever combining BM25 and vector similarity search with temporal and status filtering"""

    def __init__(self, session_id: str, db_dir: str = None):
        db_dir = db_dir or os.getenv("RETRIEVER_DB_PATH", "/app/data/retriever_db")
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = re.sub(r"[^\w\-]", "_", session_id)
        self.db_path = str(self.db_dir / f"hybrid_retriever_{self.session_id}.db")

        self.ensemble_retrievers = {}
        self.embedder = OpenAIEmbeddings()
        self.documents_by_type = {}

        self.vector_stores = {}
        self.bm25_retrievers = {}

        self.data_exist = False

        # Initialize metadata database
        self._init_metadata_db()

        self._load_all_if_exist()
        logger.info(f"HybridRetriever initialized for session {self.session_id}")

    def _init_metadata_db(self):
        """Initialize metadata tracking database"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                         CREATE TABLE IF NOT EXISTS doc_type_info (
                                                                      doc_type TEXT PRIMARY KEY,
                                                                      doc_count INTEGER,
                                                                      last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                                                                      weights_bm25 REAL DEFAULT 0.3,
                                                                      weights_vector REAL DEFAULT 0.7
                         );
                         """
            )
            logger.debug("Metadata DB initialized")

    def _load_all_if_exist(self):
        """Load all retrievers + documents if metadata exists in DB"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT doc_type, doc_count FROM doc_type_info")
            rows = cursor.fetchall()

        if not rows:
            logger.info("No existing retriever data found. Starting fresh.")
            return
        self.data_exist = True
        print(f"Found existing retriever data for {[r[0] for r in rows]}. Loading...")
        for doc_type, _ in rows:
            # Load BM25 retriever
            self.bm25_retrievers[doc_type] = SqliteBM25Retriever(
                self.db_path, doc_type, k=10
            )

            # Load FAISS retriever
            self.vector_stores[doc_type] = FaissVectorRetriever(
                str(self.db_dir / "vectors"),
                doc_type,
                self.embedder,
                self.session_id,
                k=10,
            )
            logger.debug(f"Loaded vector store for {doc_type}")

            self._create_ensemble_retriever(doc_type)

            self.documents_by_type[doc_type] = self._load_documents_from_db(doc_type)

        logger.info("All retrievers + documents loaded from DB")

    def _load_documents_from_db(self, doc_type: str) -> List[Document]:
        """Reconstruct documents for a given doc_type from SQLite"""
        docs = []
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(f"SELECT content, metadata FROM documents_{doc_type}")
            for content, metadata_json in cursor.fetchall():
                metadata = json.loads(metadata_json)
                docs.append(Document(page_content=content, metadata=metadata))
        logger.info(f"Loaded {len(docs)} documents for {doc_type}")
        return docs

    def build_stores(
        self, documents_by_type: Dict[str, List[Document]], force_rebuild: bool = False
    ):
        """Build both vector stores and BM25 retrievers for each document type"""

        # Store documents for temporal filtering
        self.documents_by_type = documents_by_type

        for doc_type, docs in documents_by_type.items():
            if not docs:
                continue

            logger.info(f"Building hybrid stores for {doc_type} ({len(docs)} docs)")

            # Check if we need to rebuild
            if not force_rebuild and self._is_store_current(doc_type, len(docs)):
                logger.info(f"Using existing stores for {doc_type}")
                self._load_existing_stores(doc_type)
                continue

            # Build persistent BM25 retriever with SQLite FTS5
            self.bm25_retrievers[doc_type] = SqliteBM25Retriever(
                self.db_path, doc_type, k=10
            )
            self.bm25_retrievers[doc_type].add_documents(docs)

            self.vector_stores[doc_type] = FaissVectorRetriever(
                str(self.db_dir / "vectors"),
                doc_type,
                self.embedder,
                self.session_id,
                k=10,
            )
            self.vector_stores[doc_type].add_documents(docs)

            # Create ensemble retriever
            self._create_ensemble_retriever(doc_type)

            # Update metadata
            self._update_doc_type_info(doc_type, len(docs))
            logger.info(f"Hybrid store built for {doc_type}")

    def _is_store_current(self, doc_type: str, doc_count: int) -> bool:
        """Check if existing store is current"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT doc_count FROM doc_type_info WHERE doc_type = ?", (doc_type,)
            )
            result = cursor.fetchone()
            return result and result[0] == doc_count

    def _load_existing_stores(self, doc_type: str):
        """Load existing stores from disk"""
        # Load persistent BM25 retriever
        self.bm25_retrievers[doc_type] = SqliteBM25Retriever(
            self.db_path, doc_type, k=10
        )

        # Load persistent vector retriever
        self.vector_stores[doc_type] = FaissVectorRetriever(
            str(self.db_dir / "vectors"), doc_type, self.embedder, self.session_id, k=10
        )

        # Maintain backward compatibility
        self.bm25_retrievers[doc_type] = self.bm25_retrievers[doc_type]
        self.vector_stores[doc_type] = self.vector_stores[doc_type]

        # Create ensemble retriever
        self._create_ensemble_retriever(doc_type)
        logger.debug(f"Existing stores loaded for {doc_type}")

    def _create_ensemble_retriever(self, doc_type: str):
        """Create ensemble retriever for a document type"""
        weights = self._get_weights(doc_type)

        # Create vector retriever wrapper for backward compatibility
        vector_retriever = self.vector_stores[doc_type].as_retriever(
            search_kwargs={"k": 10}
        )

        self.ensemble_retrievers[doc_type] = EnsembleRetriever(
            retrievers=[self.bm25_retrievers[doc_type], vector_retriever],
            weights=weights,
        )
        logger.debug(f"Ensemble retriever created {doc_type}")

    def _get_weights(self, doc_type: str) -> List[float]:
        """Get ensemble weights for document type"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT weights_bm25, weights_vector FROM doc_type_info WHERE doc_type = ?",
                (doc_type,),
            )
            result = cursor.fetchone()
            if result:
                return [result[0], result[1]]
            return [0.3, 0.7]

    def _update_doc_type_info(self, doc_type: str, doc_count: int):
        """Update document type information"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO doc_type_info 
                (doc_type, doc_count, last_updated) 
                VALUES (?, ?, CURRENT_TIMESTAMP)
            """,
                (doc_type, doc_count),
            )

    def parse_temporal_query(self, query: str) -> dict:
        """Parse temporal queries and extract time-based filters with status information"""

        temporal_info = {
            "is_temporal": False,
            "query_type": None,
            "start_date": None,
            "end_date": None,
            "limit": None,
            "sort_order": "desc",
            "target_doc_types": [],
            "has_status_filter": False,
            "status_filter": None,
            "status_keywords": [],
        }

        query_lower = query.lower()

        status_patterns = [
            (r"\bopen\s+(?:prs?|pull\s+requests?|issues?)\b", "open"),
            (r"\bclosed\s+(?:prs?|pull\s+requests?|issues?)\b", "closed"),
            (
                r"(?:prs?|pull\s+requests?|issues?)\s+(?:that\s+are\s+|which\s+are\s+)?open\b",
                "open",
            ),
            (
                r"(?:prs?|pull\s+requests?|issues?)\s+(?:that\s+are\s+|which\s+are\s+)?closed\b",
                "closed",
            ),
        ]

        for pattern, status in status_patterns:
            match = re.search(pattern, query_lower)
            if match:
                temporal_info["has_status_filter"] = True
                temporal_info["status_filter"] = status
                temporal_info["status_keywords"].append(match.group().strip())
                break

        # Search specific document types in a query
        if re.search(r"\bprs?\b|\bpull\s+requests?\b", query_lower):
            temporal_info["target_doc_types"].append("prs")
        elif re.search(r"\bissues?\b", query_lower):
            temporal_info["target_doc_types"].append("issues")
        else:
            temporal_info["target_doc_types"].append("code")

        # Enhanced patterns to handle status + number combinations
        # Pattern 1: "latest/recent N [status] [type]" patterns
        latest_patterns = [
            r"(?:latest|recent|newest|last|fetch|get|show|find)\s+(\d+)\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)",
            r"(\d+)\s+(?:latest|recent|newest|last)\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)",
            r"(?:top|first)\s+(\d+)\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)",
            r"^(\d+)\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)$",
        ]

        for pattern in latest_patterns:
            match = re.search(pattern, query_lower)
            if match:
                temporal_info["is_temporal"] = True
                temporal_info["query_type"] = "latest"
                temporal_info["limit"] = int(match.group(1))

                # Check if status was captured in the pattern
                if len(match.groups()) > 1 and match.group(2):
                    temporal_info["has_status_filter"] = True
                    temporal_info["status_filter"] = match.group(2)
                    temporal_info["status_keywords"].append(match.group(2))
                break

        # Pattern 2: Date range patterns with optional status
        date_range_patterns = [
            r'(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)?\s*between\s+["\']?([^"\']+?)["\']?\s+(?:and|to)\s+["\']?([^"\']+?)["\']?',
            r'(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)?\s*from\s+["\']?([^"\']+?)["\']?\s+to\s+["\']?([^"\']+?)["\']?',
            r'(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)?\s*after\s+["\']?([^"\']+?)["\']?\s+(?:and\s+)?before\s+["\']?([^"\']+?)["\']?',
            r'between\s+["\']?([^"\']+?)["\']?\s+(?:and|to)\s+["\']?([^"\']+?)["\']?\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)',
            r'from\s+["\']?([^"\']+?)["\']?\s+to\s+["\']?([^"\']+?)["\']?\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)',
        ]

        for pattern in date_range_patterns:
            match = re.search(pattern, query_lower)
            if match:
                try:
                    groups = match.groups()
                    # Handle different group arrangements based on pattern
                    if len(groups) == 3:
                        if groups[0]:
                            status, start_str, end_str = groups
                        else:
                            start_str, end_str, status = groups
                    elif (
                        len(groups) == 4
                    ):  # Pattern with both start/end status positions
                        status = groups[0] or groups[3]
                        start_str, end_str = groups[1], groups[2]
                    else:
                        start_str, end_str = groups[0], groups[1]
                        status = None

                    start_date = self.parse_flexible_date(start_str)
                    end_date = self.parse_flexible_date(end_str)

                    if start_date and end_date:
                        temporal_info["is_temporal"] = True
                        temporal_info["query_type"] = "date_range"
                        temporal_info["start_date"] = start_date
                        temporal_info["end_date"] = end_date

                        if status:
                            temporal_info["has_status_filter"] = True
                            temporal_info["status_filter"] = status
                            temporal_info["status_keywords"].append(status)
                        break
                except Exception:
                    continue

        if not temporal_info["is_temporal"]:
            # Pattern 3: Single date patterns with optional status
            single_date_patterns = [
                (
                    r'(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)?\s*after\s+["\']?([^"\']+?)["\']?',
                    "after",
                ),
                (
                    r'(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)?\s*since\s+["\']?([^"\']+?)["\']?',
                    "after",
                ),
                (
                    r'(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)?\s*before\s+["\']?([^"\']+?)["\']?',
                    "before",
                ),
                (
                    r'(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)?\s*until\s+["\']?([^"\']+?)["\']?',
                    "before",
                ),
                (
                    r'after\s+["\']?([^"\']+?)["\']?\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)',
                    "after",
                ),
                (
                    r'since\s+["\']?([^"\']+?)["\']?\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)',
                    "after",
                ),
                (
                    r'before\s+["\']?([^"\']+?)["\']?\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)',
                    "before",
                ),
                (
                    r'until\s+["\']?([^"\']+?)["\']?\s+(?:(open|closed)\s+)?(?:prs?|pull\s+requests?|issues?)',
                    "before",
                ),
            ]

            for pattern, date_type in single_date_patterns:
                match = re.search(pattern, query_lower)
                if match:
                    try:
                        groups = match.groups()
                        if len(groups) == 2:
                            if groups[0] and groups[0] in ["open", "closed"]:
                                status, date_str = groups
                            else:
                                date_str, status = groups
                        else:
                            date_str = groups[0]
                            status = None

                        parsed_date = self.parse_flexible_date(date_str)
                        if parsed_date:
                            temporal_info["is_temporal"] = True
                            temporal_info["query_type"] = date_type
                            if date_type == "after":
                                temporal_info["start_date"] = parsed_date
                            else:
                                temporal_info["end_date"] = parsed_date

                            if status:
                                temporal_info["has_status_filter"] = True
                                temporal_info["status_filter"] = status
                                temporal_info["status_keywords"].append(status)
                            break
                    except Exception:
                        continue

        # If we only have status filter without temporal info, treat as temporal query
        if temporal_info["has_status_filter"] and not temporal_info["is_temporal"]:
            temporal_info["is_temporal"] = True
            temporal_info["query_type"] = "status_only"

        return temporal_info

    def parse_flexible_date(self, date_string: str) -> Optional[datetime]:
        """Parse various date formats flexibly"""
        date_string = date_string.strip()

        try:
            return date_parser.parse(date_string)
        except Exception:
            pass

        now = datetime.now()
        date_lower = date_string.lower()

        if date_lower in ["today", "now"]:
            return now
        elif date_lower in ["yesterday"]:
            return now - timedelta(days=1)
        elif date_lower in ["last week"]:
            return now - timedelta(weeks=1)
        elif date_lower in ["last month"]:
            return now - dateutil.relativedelta.relativedelta(months=1)
        elif date_lower in ["last year"]:
            return now - dateutil.relativedelta.relativedelta(years=1)

        return None

    def retrieve_by_type(self, query, doc_type, k=10, temporal_info=None):
        """Retrieve documents of a specific type using hybrid search with temporal and status filtering"""

        if temporal_info["is_temporal"]:
            return self.handle_temporal_query(doc_type, k, temporal_info)

        # For specific PR/Issue number queries, boost BM25 weight
        if self.is_specific_number_query(query):
            if doc_type in self.ensemble_retrievers:
                # Create temporary ensemble with higher BM25 weight
                vector_retriever = self.vector_stores[doc_type].as_retriever(
                    search_kwargs={"k": k}
                )
                ensemble = EnsembleRetriever(
                    retrievers=[
                        self.bm25_retrievers[doc_type],
                        vector_retriever,
                    ],
                    weights=[0.8, 0.2],
                )
                return ensemble.get_relevant_documents(query)[:k]
            else:
                return []

        # Regular hybrid search
        if doc_type in self.ensemble_retrievers:
            return self.ensemble_retrievers[doc_type].get_relevant_documents(query)[:k]
        else:
            return []

    def handle_temporal_query(self, doc_type, k, temporal_info):
        """Handle time-based queries with filtering and sorting, including status filtering"""
        # Get all documents of this type
        all_docs = self.documents_by_type.get(doc_type, [])

        # Apply temporal and status filtering
        filtered_docs = self.filter_documents_by_time_and_status(
            all_docs, temporal_info
        )

        # For date range queries, still apply semantic search on filtered results
        if not filtered_docs:
            return []
        else:
            return filtered_docs[:k]

    def filter_documents_by_time_and_status(
        self, docs: List[Document], temporal_info: dict
    ) -> List[Document]:
        """Filter documents based on temporal criteria and status"""
        filtered_docs: List[Document] = []
        docs_with_dates = 0
        docs_without_dates = 0

        # Extract date from metadata if temporal filtering is needed
        if temporal_info["is_temporal"] and temporal_info["query_type"] in [
            "latest",
            "date_range",
        ]:
            if temporal_info["query_type"] == "latest":
                for doc in docs:
                    if temporal_info["has_status_filter"]:
                        if doc.metadata.get("state") == temporal_info["status_filter"]:
                            filtered_docs.append(doc)
                    else:
                        filtered_docs.append(doc)
            if temporal_info["query_type"] == "date_range":
                doc_date = None
                include_doc = True
                for doc in docs:
                    if "created_at" in doc.metadata:
                        try:
                            if isinstance(doc.metadata["created_at"], str):
                                doc_date = date_parser.parse(doc.metadata["created_at"])
                            elif isinstance(doc.metadata["created_at"], datetime):
                                doc_date = doc.metadata["created_at"]
                            docs_with_dates += 1
                        except Exception as e:
                            docs_without_dates += 1
                            continue
                    else:
                        docs_without_dates += 1
                        continue

                    if (
                        temporal_info["start_date"]
                        and doc_date < temporal_info["start_date"]
                    ):
                        include_doc = False
                    elif (
                        temporal_info["end_date"]
                        and doc_date > temporal_info["end_date"]
                    ):
                        include_doc = False
                    elif temporal_info["has_status_filter"]:
                        include_doc = (
                            doc.metadata.get("state") == temporal_info["status_filter"]
                        )
                    if include_doc:
                        filtered_docs.append(doc)

        if temporal_info["sort_order"] == "desc":
            filtered_docs.sort(key=lambda x: x.metadata.get("created_at"), reverse=True)
        else:
            filtered_docs.sort(key=lambda x: x.metadata.get("created_at"))

        return filtered_docs

    def retrieve_relevant_docs(self, query, k_per_type=4):
        """Enhanced retrieval with hybrid search, temporal filtering, and status filtering"""
        # Parse temporal information from query
        temporal_info = self.parse_temporal_query(query)

        results = {
            "code": [],
            "issues": [],
            "prs": [],
            "temporal_info": temporal_info,
        }

        # Adjust k_per_type for temporal queries
        if temporal_info["is_temporal"] and temporal_info["limit"]:
            effective_k = max(temporal_info["limit"], k_per_type)
        else:
            effective_k = k_per_type

        # If specific document types are requested, only retrieve those
        if temporal_info.get("target_doc_types"):
            for retriever_key in temporal_info["target_doc_types"]:
                if (
                    retriever_key in self.ensemble_retrievers
                    or retriever_key in self.documents_by_type
                ):
                    docs = self.retrieve_by_type(
                        query, retriever_key, effective_k, temporal_info
                    )
                    results[retriever_key] = docs

        return results

    def is_specific_number_query(self, query):
        """Check if query is about a specific PR or issue number"""
        patterns = [
            r"\bPR\s*#?\s*(\d+)\b",
            r"\bissue\s*#?\s*(\d+)\b",
            r"\bpull\s+request\s*#?\s*(\d+)\b",
            r"#(\d+)\b",
        ]

        for pattern in patterns:
            if re.search(pattern, query, re.IGNORECASE):
                return True
        return False

    def update_weights(self, doc_type: str, bm25_weight: float, vector_weight: float):
        """Update ensemble weights for a document type"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                         UPDATE doc_type_info
                         SET weights_bm25 = ?, weights_vector = ?
                         WHERE doc_type = ?
                         """,
                (bm25_weight, vector_weight, doc_type),
            )

        # Recreate ensemble retriever with new weights
        if doc_type in self.ensemble_retrievers:
            self._create_ensemble_retriever(doc_type)

    def search(
        self, query: str, doc_types: Optional[List[str]] = None, k: int = 10
    ) -> List[Document]:
        """Search across document types"""
        if doc_types is None:
            doc_types = list(self.ensemble_retrievers.keys())

        all_results = []
        for doc_type in doc_types:
            if doc_type in self.ensemble_retrievers:
                results = self.ensemble_retrievers[doc_type].get_relevant_documents(
                    query
                )
                # Add doc_type to metadata for identification
                for doc in results:
                    doc.metadata["doc_type"] = doc_type
                all_results.extend(results)

        # Sort by relevance score if available and return top k
        return all_results[:k]

    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics"""
        stats = {}
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT * FROM doc_type_info")
            for row in cursor.fetchall():
                doc_type = row[0]
                stats[doc_type] = {
                    "doc_count": row[1],
                    "last_updated": row[2],
                    "bm25_weight": row[3],
                    "vector_weight": row[4],
                }
        return stats

    def cleanup(self):

        # Delete SQLite DB
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            logger.warning(f"Deleted DB: {self.db_path}")

            doc_types = ["code", "issues", "prs"]
            for doc_type in doc_types:
                vectors_path = str(
                    self.db_dir / f"vectors_{self.session_id}_{doc_type}_faiss"
                )
                if os.path.exists(vectors_path):
                    import shutil

                    shutil.rmtree(vectors_path)
                    logger.warning(f"Deleted FAISS store: {vectors_path}")

                    self.ensemble_retrievers.clear()
                    self.vector_stores.clear()
                    self.bm25_retrievers.clear()
                    self.documents_by_type.clear()
                    logger.info("All retrievers cleared from memory")

        self.data_exist = False

    def parse_github(self, repo: str):
        if not self.data_exist:
            issue_loader = GitHubIssuesLoader(
                repo=repo,
                access_token=os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN"),
                state="all",
                include_prs=True,
            )

            logger.info("Loading issues and PRs from GitHub...")
            github_issues = issue_loader.load()

            logger.info(f"Loaded {len(github_issues)} issues and PRs")

            github_files = []
            branches_to_try = ["main", "master"]
            
            for branch in branches_to_try:
                try:
                    file_loader = GithubFileLoader(
                        repo=repo,
                        branch=branch,
                        access_token=os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN"),
                        github_api_url="https://api.github.com",
                        # file_filter=lambda file_path: file_path == "spec/lang/types.md",
                        file_filter=create_code_file_filter(),
                    )

                    logger.info(f"Loading source code files from GitHub using branch '{branch}'...")
                    github_files = file_loader.load()
                    logger.info(f"Successfully loaded {len(github_files)} files from branch '{branch}'")
                    break
                except Exception as e:
                    logger.warning(f"Failed to load from branch '{branch}': {str(e)}")
                    if branch == branches_to_try[-1]:  # Last branch attempt
                        logger.error(f"Failed to load from all branches: {branches_to_try}")
                        raise e
                    continue

            logger.info(f"Loaded {len(github_files)} source files")

            if not github_files:
                logger.warning(
                    "No source code files found. Check GitHub token and repo access."
                )

            # Process all documents through tree-sitter
            parser = TreeSitterRepoParser()
            all_parsed_docs = []
            failed_files = []

            logger.info(f"Parsing {len(github_files)} files with tree-sitter...")

            for i, doc in enumerate(github_files, 1):
                file_path = doc.metadata.get("source", "unknown")

                try:
                    parsed_docs = parser.parse_document(doc)
                    if parsed_docs:
                        all_parsed_docs.extend(parsed_docs)
                    else:
                        failed_files.append(file_path)

                except Exception as e:
                    logger.error(f"Error processing {file_path}: {str(e)}")
                    failed_files.append(file_path)
                    continue

            logger.info(
                f"Parsing complete: {len(all_parsed_docs)} chunks extracted, {len(failed_files)} failures"
            )

            if not all_parsed_docs:
                logger.warning("No documents were parsed successfully")

            # Apply additional chunking to very large semantic blocks
            logger.info("Applying text splitter to large chunks...")
            code_text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1500,
                chunk_overlap=200,
            )

            final_code_docs = []
            for doc in all_parsed_docs:
                if len(doc.page_content) > 1500:
                    split_docs = code_text_splitter.split_documents([doc])
                    final_code_docs.extend(split_docs)
                else:
                    final_code_docs.append(doc)

            final_issues_docs = []
            final_prs_docs = []

            logger.info("Processing issues and PRs metadata...")
            for doc in github_issues:
                enhanced_doc = create_enhanced_metadata_content(doc)

                if enhanced_doc.metadata["doc_type"] == "pull_request":
                    final_prs_docs.append(enhanced_doc)
                else:
                    final_issues_docs.append(enhanced_doc)

            # Organize documents by type for hybrid retriever
            documents_by_type = {
                "code": final_code_docs,
                "issues": final_issues_docs,
                "prs": final_prs_docs,
            }

            logger.info(
                f"Documents ready - Code: {len(final_code_docs)}, Issues: {len(final_issues_docs)}, PRs: {len(final_prs_docs)}"
            )

            # Initialize and build hybrid retriever
            logger.info("Building hybrid retriever...")
            self.build_stores(documents_by_type)
            logger.info("Hybrid retriever system ready!")


def create_enhanced_metadata_content(doc):
    """Enhanced metadata embedding for better searchability"""
    doc_type = "pull_request" if doc.metadata.get("is_pull_request", False) else "issue"
    doc.metadata["doc_type"] = doc_type
    logger.debug(f"Determined doc_type: {doc_type}")

    title = doc.metadata.get("title", "No title")
    number = doc.metadata.get("number", "N/A")
    state = doc.metadata.get("state", "unknown")
    labels = doc.metadata.get("labels", [])
    assignee = doc.metadata.get("assignee", "unassigned")
    created_at = doc.metadata.get("created_at", "")
    url = doc.metadata.get("url", "")
    creator = doc.metadata.get("creator", "unknown")

    logger.debug(
        f"Metadata extracted - Title: {title}, Number: {number}, State: {state}, "
        f"Labels: {labels}, Assignee: {assignee}, Creator: {creator}, Created_at: {created_at}, URL: {url}"
    )

    # Enhanced metadata string with more searchable terms
    metadata_str = f"""[{doc_type.upper()} #{number}] {title}
PR #{number} | Issue #{number} | Number {number}
Type: {doc_type} 
State: {state}
Labels: {', '.join(labels) if labels else 'None'}
Tags: {', '.join(labels) if labels else 'None'}
Assignee: {assignee}
Creator: {creator}
Created: {created_at}
URL: {url}
----------------------
"""
    logger.debug("Base metadata string constructed.")

    # Add searchable aliases for common query patterns
    if doc_type == "pull_request":
        metadata_str += f"Pull Request {number} | PR{number} | PR #{number}\n"
    else:
        metadata_str += f"Issue {number} | Issue#{number} | Issue #{number}\n"

    doc.page_content = metadata_str + doc.page_content
    logger.info(
        f"Enhanced metadata content created for doc #{number} of type {doc_type}"
    )
    return doc
