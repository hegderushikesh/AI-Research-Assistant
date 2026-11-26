"""Normalize raw responses from all external research APIs into ResearchSource."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import re
from typing import Any
import xml.etree.ElementTree as ET

from app.schemas.research import ResearchSource

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([^/?#]+)", re.IGNORECASE)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean_doi(raw_doi: str | None) -> str | None:
    """Normalize DOI values by stripping https://doi.org/ prefix without altering casing/path."""
    if not raw_doi or not isinstance(raw_doi, str):
        return None
    cleaned = raw_doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    return cleaned or None


def extract_year(date_str: str | None) -> int | None:
    """Extract a 4-digit publication year from ISO or RFC date strings."""
    if not date_str or not isinstance(date_str, str):
        return None
    stripped = date_str.strip()
    if len(stripped) >= 4 and stripped[:4].isdigit():
        return int(stripped[:4])
    try:
        return parsedate_to_datetime(stripped).year
    except (TypeError, ValueError):
        return None


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Rebuild plain abstract text from OpenAlex's abstract_inverted_index map."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None
    positioned: list[tuple[int, str]] = []
    for token, positions in inverted_index.items():
        if not isinstance(token, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                positioned.append((pos, token))
    if not positioned:
        return None
    positioned.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positioned).strip() or None


def normalize_tavily_result(item: dict[str, Any], *, retrieved_date: str | None = None) -> ResearchSource | None:
    """Normalize one Tavily search hit into ResearchSource."""
    if not isinstance(item, dict):
        return None
    url = item.get("url")
    title = (item.get("title") or url or "").strip()
    if not title or not url:
        return None
    published_date = item.get("published_date")
    content = item.get("content")
    return ResearchSource(
        source_type="web",
        title=title,
        url=url,
        snippet=content,
        retrieved_date=retrieved_date or _utc_now_iso(),
        published_date=published_date,
        published_year=extract_year(published_date),
        external_id=str(item.get("id")) if item.get("id") else url,
        score=item.get("score"),
        raw_metadata={k: item[k] for k in ("favicon",) if item.get(k) is not None},
    )


def normalize_arxiv_entry(entry: ET.Element, *, retrieved_date: str | None = None) -> ResearchSource | None:
    """Normalize one Atom <entry> element from arXiv into ResearchSource."""
    entry_url = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip() or None
    title = " ".join((entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split())
    if not title or not entry_url:
        return None

    abstract = " ".join(
        (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split()
    ) or None
    published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "").strip() or None
    authors = [
        name
        for author in entry.findall("atom:author", ATOM_NS)
        if (name := (author.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip())
    ]

    pdf_url = None
    for link in entry.findall("atom:link", ATOM_NS):
        if link.attrib.get("title") == "pdf":
            pdf_url = link.attrib.get("href")
            break

    arxiv_id = entry_url.rsplit("/", 1)[-1] if entry_url else None
    return ResearchSource(
        source_type="arxiv",
        title=title,
        url=entry_url,
        pdf_url=pdf_url,
        abstract=abstract,
        snippet=abstract[:300] if abstract else None,
        authors=authors,
        retrieved_date=retrieved_date or _utc_now_iso(),
        published_date=published,
        published_year=extract_year(published),
        arxiv_id=arxiv_id,
        external_id=arxiv_id,
    )


def normalize_openalex_work(item: dict[str, Any], *, retrieved_date: str | None = None) -> ResearchSource | None:
    """Normalize one OpenAlex /works item into ResearchSource."""
    if not isinstance(item, dict):
        return None
    title = (item.get("display_name") or item.get("title") or "").strip()
    openalex_id = (item.get("id") or "").strip() or None
    primary_loc = item.get("primary_location") if isinstance(item.get("primary_location"), dict) else {}
    landing_url = primary_loc.get("landing_page_url")
    pdf_url = primary_loc.get("pdf_url")
    doi = clean_doi(item.get("doi"))

    # Preserve an authentic original URL from OpenAlex/landing page/DOI.
    url = landing_url or openalex_id or (f"https://doi.org/{doi}" if doi else None)
    if not title or not url:
        return None

    authors: list[str] = []
    institutions: list[str] = []
    seen_insts: set[str] = set()
    for authorship in item.get("authorships") or []:
        if not isinstance(authorship, dict):
            continue
        author_obj = authorship.get("author")
        if isinstance(author_obj, dict) and author_obj.get("display_name"):
            authors.append(author_obj["display_name"].strip())
        for inst in authorship.get("institutions") or []:
            if isinstance(inst, dict) and inst.get("display_name"):
                inst_name = inst["display_name"].strip()
                if inst_name and inst_name not in seen_insts:
                    seen_insts.add(inst_name)
                    institutions.append(inst_name)

    source_obj = primary_loc.get("source") if isinstance(primary_loc.get("source"), dict) else {}
    journal = source_obj.get("display_name") or None
    pub_date = item.get("publication_date") or (
        str(item["publication_year"]) if item.get("publication_year") is not None else None
    )
    pub_year = item.get("publication_year") if isinstance(item.get("publication_year"), int) else extract_year(pub_date)
    abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))

    ids_obj = item.get("ids") if isinstance(item.get("ids"), dict) else {}
    pmid_raw = ids_obj.get("pmid")
    pmid = pmid_raw.rsplit("/", 1)[-1] if isinstance(pmid_raw, str) and pmid_raw else None
    short_oa_id = openalex_id.rsplit("/", 1)[-1] if openalex_id else None

    arxiv_match = _ARXIV_ID_RE.search(landing_url or "") or _ARXIV_ID_RE.search(pdf_url or "")
    arxiv_id = arxiv_match.group(1) if arxiv_match else None

    return ResearchSource(
        source_type="openalex",
        title=title,
        url=url,
        pdf_url=pdf_url,
        abstract=abstract,
        snippet=abstract[:300] if abstract else None,
        authors=authors,
        institutions=institutions,
        retrieved_date=retrieved_date or _utc_now_iso(),
        published_date=pub_date,
        published_year=pub_year,
        journal=journal,
        doi=doi,
        arxiv_id=arxiv_id,
        pmid=pmid,
        external_id=short_oa_id or openalex_id,
        citation_count=item.get("cited_by_count"),
        raw_metadata={"openalex_id": openalex_id, "type": item.get("type")} if openalex_id else {},
    )


def normalize_crossref_work(item: dict[str, Any], *, retrieved_date: str | None = None) -> ResearchSource | None:
    """Normalize one Crossref work JSON item into ResearchSource."""
    if not isinstance(item, dict):
        return None
    titles = item.get("title") or []
    doi = clean_doi(item.get("DOI"))
    title = titles[0].strip() if titles and isinstance(titles[0], str) else ""
    url = item.get("URL") or (f"https://doi.org/{doi}" if doi else None)
    if not title or not url:
        return None

    containers = item.get("container-title") or []
    journal = containers[0].strip() if containers and isinstance(containers[0], str) else None

    authors: list[str] = []
    for author in item.get("author") or []:
        if not isinstance(author, dict):
            continue
        full_name = " ".join(
            part.strip()
            for part in (author.get("given"), author.get("family"))
            if isinstance(part, str) and part.strip()
        )
        if not full_name and isinstance(author.get("name"), str):
            full_name = author["name"].strip()
        if full_name:
            authors.append(full_name)

    pub_date: str | None = None
    pub_year: int | None = None
    for field in ("published", "published-print", "published-online", "issued"):
        date_obj = item.get(field)
        if not isinstance(date_obj, dict):
            continue
        date_parts = date_obj.get("date-parts")
        if isinstance(date_parts, list) and date_parts and isinstance(date_parts[0], list):
            parts = [p for p in date_parts[0] if isinstance(p, int)]
            if parts:
                pub_year = parts[0]
                if len(parts) >= 3:
                    pub_date = f"{parts[0]:04d}-{parts[1]:02d}-{parts[2]:02d}"
                elif len(parts) == 2:
                    pub_date = f"{parts[0]:04d}-{parts[1]:02d}"
                else:
                    pub_date = f"{parts[0]:04d}"
                break

    return ResearchSource(
        source_type="crossref",
        title=title,
        url=url,
        authors=authors,
        retrieved_date=retrieved_date or _utc_now_iso(),
        published_date=pub_date,
        published_year=pub_year,
        journal=journal,
        publisher=item.get("publisher"),
        doi=doi,
        external_id=doi,
        citation_count=item.get("is-referenced-by-count"),
        raw_metadata={
            k: item[k] for k in ("type", "volume", "issue", "page") if item.get(k) is not None
        },
    )


def normalize_pubmed_article(article: ET.Element, *, retrieved_date: str | None = None) -> ResearchSource | None:
    """Normalize one <PubmedArticle> XML node from NCBI EFetch into ResearchSource."""
    pmid = (article.findtext(".//MedlineCitation/PMID", default="") or "").strip()
    title_el = article.find(".//Article/ArticleTitle")
    title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
    if not pmid or not title:
        return None

    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

    abstract_parts: list[str] = []
    for node in article.findall(".//Article/Abstract/AbstractText"):
        text = " ".join("".join(node.itertext()).split())
        if not text:
            continue
        label = (node.attrib.get("Label") or "").strip()
        abstract_parts.append(f"{label}: {text}" if label else text)
    abstract = " ".join(abstract_parts) or None

    authors: list[str] = []
    for author in article.findall(".//Article/AuthorList/Author"):
        fore = (author.findtext("ForeName", default="") or "").strip()
        last = (author.findtext("LastName", default="") or "").strip()
        collective = (author.findtext("CollectiveName", default="") or "").strip()
        full = " ".join(part for part in (fore, last) if part).strip() or collective
        if full:
            authors.append(full)

    journal = (article.findtext(".//Article/Journal/Title", default="") or "").strip() or None

    pub_date_node = article.find(".//Article/Journal/JournalIssue/PubDate")
    pub_date: str | None = None
    if pub_date_node is not None:
        yr = (pub_date_node.findtext("Year", default="") or "").strip()
        mo = (pub_date_node.findtext("Month", default="") or "").strip()
        dy = (pub_date_node.findtext("Day", default="") or "").strip()
        medline = (pub_date_node.findtext("MedlineDate", default="") or "").strip()
        if yr:
            pub_date = "-".join(part for part in (yr, mo, dy) if part)
        elif medline:
            pub_date = medline

    doi = None
    for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
        if aid.attrib.get("IdType") == "doi" and aid.text:
            doi = clean_doi(aid.text)
            break

    return ResearchSource(
        source_type="pubmed",
        title=title,
        url=url,
        abstract=abstract,
        snippet=abstract[:300] if abstract else None,
        authors=authors,
        retrieved_date=retrieved_date or _utc_now_iso(),
        published_date=pub_date,
        published_year=extract_year(pub_date),
        journal=journal,
        doi=doi,
        pmid=pmid,
        external_id=pmid,
    )
