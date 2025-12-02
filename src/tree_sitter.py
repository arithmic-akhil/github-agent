import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders.blob_loaders import Blob
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_community.document_loaders.parsers.language.language_parser import (
    LANGUAGE_EXTENSIONS,
    LANGUAGE_SEGMENTERS,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class TreeSitterRepoParser:
    def __init__(self):
        self.supported_languages = {
            f".{ext}": lang for ext, lang in LANGUAGE_EXTENSIONS.items()
        }

        self.supported_languages.update(
            {
                ".md": "markdown",
                ".markdown": "markdown",
                ".mdown": "markdown",
                ".mkd": "markdown",
                ".rst": "rst",
                ".toml": "text",
                ".yaml": "text",
                ".yml": "text",
                ".json": "text",
                ".xml": "text",
                ".ini": "text",
                ".cfg": "text",
                ".conf": "text",
                ".txt": "text",
            }
        )

        self.special_files = {
            "dockerfile": "text",
            "makefile": "text",
            "rakefile": "ruby",
            "gemfile": "ruby",
            "podfile": "ruby",
            "requirements.txt": "text",
            "package.json": "text",
            "composer.json": "text",
            "cargo.toml": "text",
            "pyproject.toml": "text",
            "readme": "text",
            "license": "text",
            "changelog": "text",
            "contributing": "text",
        }

        self.parser_threshold = 500

    def get_language_from_path(self, file_path: str) -> str:
        path = Path(file_path)

        ext = path.suffix.lower()
        if ext in self.supported_languages:
            return self.supported_languages[ext]

        filename = path.name.lower()
        if filename in self.special_files:
            return self.special_files[filename]

        if filename.startswith("readme"):
            return "text"
        if filename.endswith(".txt") and any(
            dep in filename for dep in ["requirements", "dependencies"]
        ):
            return "text"
        if filename.endswith(".lock"):
            return "text"

        return None

    def is_documentation_file(self, file_path: str) -> bool:
        doc_extensions = {".md", ".markdown", ".txt", ".rst", ".adoc"}
        doc_names = {
            "readme",
            "license",
            "changelog",
            "contributing",
            "authors",
            "notice",
        }

        path = Path(file_path)
        return (
            path.suffix.lower() in doc_extensions
            or path.name.lower() in doc_names
            or path.name.lower().startswith("readme")
        )

    def is_config_file(self, file_path: str) -> bool:
        config_extensions = {".toml", ".yaml", ".yml", ".json", ".ini", ".cfg", ".conf"}
        config_patterns = {
            "package.json",
            "composer.json",
            "cargo.toml",
            "pyproject.toml",
            "requirements.txt",
            "pipfile",
            "poetry.lock",
            "yarn.lock",
            "dockerfile",
            ".dockerignore",
            ".gitignore",
            ".gitattributes",
            "makefile",
            "rakefile",
            "gemfile",
        }

        path = Path(file_path)
        return (
            path.suffix.lower() in config_extensions
            or path.name.lower() in config_patterns
        )

    def get_file_category(self, file_path: str) -> str:
        if self.is_documentation_file(file_path):
            return "documentation"
        elif self.is_config_file(file_path):
            return "configuration"
        elif self.get_language_from_path(file_path):
            return "source_code"
        else:
            return "unknown"

    def parse_document(self, doc) -> List:
        file_path = doc.metadata.get("source", "unknown")
        logger.debug(f"Parsing file: {file_path}")
        language = self.get_language_from_path(file_path)
        logger.debug(f"Detected language: {language}")
        file_category = self.get_file_category(file_path)
        logger.debug(f"File category: {file_category}")
        if not language:
            logger.info(f"Skipping unsupported file: {file_path}")
            return []

        try:
            blob = Blob.from_data(doc.page_content, path=file_path)

            if language == "text" or language not in LANGUAGE_SEGMENTERS:
                logger.debug(
                    f"Parsing {file_category} file as text (no segmenter available): {file_path}"
                )
                return [
                    Document(
                        page_content=doc.page_content,
                        metadata={
                            "source": file_path,
                            "language": language,
                            "file_category": file_category,
                            "content_type": "full_document",
                        },
                    )
                ]

            parsed_docs = list(
                LanguageParser(
                    language=language, parser_threshold=self.parser_threshold
                ).lazy_parse(blob)
            )

            for doc in parsed_docs:
                doc.metadata["file_category"] = file_category

            logger.info(
                f"Successfully parsed {file_category} file {file_path} with {language} segmenter into {len(parsed_docs)} documents"
            )
            return parsed_docs

        except Exception as e:
            logger.error(f"Tree-sitter parsing failed for {file_path}: {str(e)}")
            return [
                Document(
                    page_content=doc.page_content,
                    metadata={
                        "source": file_path,
                        "file_category": file_category,
                        "content_type": "fallback_text",
                        "parse_error": str(e),
                    },
                )
            ]


def create_code_file_filter():
    """Create a filter function to select parseable code files including documentation and config files."""

    supported_extensions = {f".{ext}" for ext in LANGUAGE_EXTENSIONS}

    supported_extensions.update(
        {
            ".md",
            ".markdown",
            ".mdown",
            ".mkd",
            ".rst",
            ".toml",
            ".yaml",
            ".yml",
            ".json",
            ".xml",
            ".ini",
            ".cfg",
            ".conf",
            ".txt",
        }
    )

    special_files = {
        "dockerfile",
        "makefile",
        "rakefile",
        "gemfile",
        "podfile",
        "requirements.txt",
        "package.json",
        "composer.json",
        "cargo.toml",
        "pyproject.toml",
        "readme",
        "license",
        "changelog",
        "contributing",
    }

    def file_filter(file_path: str) -> bool:
        path_parts = file_path.split("/")
        if any(part.startswith(".") for part in path_parts):
            logger.debug(f"Skipping hidden file or directory: {file_path}")
            return False

        skip_patterns = [
            "target/",
            "node_modules/",
            "__pycache__/",
            ".git/",
            "build/",
            "dist/",
            "vendor/",
            ".vscode/",
            ".idea/",
            "bin/",
            "obj/",
            "out/",
        ]
        if any(pattern in file_path for pattern in skip_patterns):
            logger.debug(f"Skipping ignored pattern match: {file_path}")
            return False

        path = Path(file_path)
        file_extension = path.suffix.lower()
        filename = path.name.lower()

        if file_extension in supported_extensions:
            logger.debug(f"Accepted file by extension: {file_path}")
            return True

        if filename in special_files:
            logger.debug(f"Accepted special file: {file_path}")
            return True

        if filename.startswith("readme"):
            logger.debug(f"Accepted readme file: {file_path}")
            return True

        if filename.endswith(".txt") and any(
            dep in filename for dep in ["requirements", "dependencies"]
        ):
            logger.debug(f"Accepted dependency text file: {file_path}")
            return True

        if filename.endswith(".lock"):
            logger.debug(f"Accepted lock file: {file_path}")
            return True

        logger.debug(f"Rejected file: {file_path}")
        return False

    return file_filter
