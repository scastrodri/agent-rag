"""
Data ingestion module for the RAG pipeline.
Handles fetching documents from a URL-based source
and building the minsearch index for retrieval.
"""

import requests
import os
import logging
from minsearch import Index
from typing import Optional
from sqlitesearch import TextSearchIndex

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def load_documents(
    base_url: str,
    courses_path: Optional[str] = None,
) -> list[dict]:
    """
    Fetch documents from a URL-based source.

    If courses_path is provided, first fetches an index of courses
    from base_url + courses_path, then fetches each course's documents
    individually. This pattern matches the DataTalks.Club FAQ API structure.

    If courses_path is omitted, fetches documents directly from base_url,
    expecting the response to be a JSON array of document dicts.

    Args:
        base_url: Base URL of the document source.
                  Example: "https://datatalks.club/faq"
        courses_path: Optional path to a courses index JSON relative to base_url.
                      Example: "/json/courses.json"

    Returns:
        A flat list of document dicts. Expected keys per document
        depend on the source schema (e.g. id, course, section, question, answer).

    Raises:
        requests.HTTPError: If any HTTP request fails.
    """
    documents = []

    if courses_path is not None:
        courses_url = f"{base_url}{courses_path}"
        response = requests.get(courses_url)
        response.raise_for_status()
        courses_raw = response.json()

        for course in courses_raw:
            course_url = f"{base_url}{course['path']}"
            course_response = requests.get(course_url)
            course_response.raise_for_status()
            documents.extend(course_response.json())
    else:
        response = requests.get(base_url)
        response.raise_for_status()
        documents = response.json()

    return documents


def build_index(
    documents: list[dict],
    text_fields: Optional[list[str]] = None,
    keyword_fields: Optional[list[str]] = None,
) -> Index:
    """
    Build and fit a minsearch Index from a list of documents.

    Args:
        documents: List of document dicts as returned by load_documents().
        text_fields: Fields to index for full-text search.
                     Defaults to ["question", "section", "answer"].
        keyword_fields: Fields to index for exact-match filtering.
                        Defaults to ["course"].

    Returns:
        A fitted minsearch Index ready for querying.
    """
    if text_fields is None:
        text_fields = ["question", "section", "answer"]
    if keyword_fields is None:
        keyword_fields = ["course"]

    index = Index(
        text_fields=text_fields,
        keyword_fields=keyword_fields,
    )
    index.fit(documents)

    return index


def build_sqlite_index(
    documents: list[dict],
    db_path: str,
    text_fields: Optional[list[str]] = None,
    keyword_fields: Optional[list[str]] = None,
    force_reindex: bool = False,
) -> "TextSearchIndex":
    """
    Build and populate a persistent sqlitesearch index from a list of documents.

    Unlike build_index(), this index survives process restarts because
    it is backed by a SQLite file on disk. If the database file already
    exists, it is loaded directly without re-ingesting, unless
    force_reindex is True.

    Args:
        documents: List of document dicts as returned by load_documents().
        db_path: Path to the SQLite database file (e.g. "faq.db").
                 Created if it does not exist.
        text_fields: Fields to index for full-text search.
                     Defaults to ["question", "section", "answer"].
        keyword_fields: Fields to index for exact-match filtering.
                        Defaults to ["course"].
        force_reindex: If True, clears the existing index and re-ingests
                       all documents even if the database file exists.
                       Defaults to False.

    Returns:
        A populated TextSearchIndex connected to db_path.
    """

    if text_fields is None:
        text_fields = ["question", "section", "answer"]
    if keyword_fields is None:
        keyword_fields = ["course"]

    index = TextSearchIndex(
        text_fields=text_fields,
        keyword_fields=keyword_fields,
        db_path=db_path,
    )

    if os.path.exists(db_path) and not force_reindex:
        logger.info("Loading existing persistent index from %s", db_path)
        return index

    if force_reindex:
        logger.info("force_reindex=True — clearing existing index at %s", db_path)
        index.clear()

    logger.info("Ingesting %d documents into %s", len(documents), db_path)
    for doc in documents:
        index.add(doc)

    return index