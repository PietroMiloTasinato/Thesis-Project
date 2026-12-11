import re
import requests
from time import sleep
from itertools import chain
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# INSPIRE needs no API key (read-only, GET only).
# Rate limit: 15 requests per 5 s per IP. Blocked requests (HTTP 429) still count
# towards the quota, so after a 429 we wait at least 5 s before trying again.
BASE_URL = 'https://inspirehep.net/api'
HEADERS = {'Accept': 'application/json'}
REQUEST_DELAY = 0.4     # request wait to not overflow the API
RETRY_DELAY = 5.5       # wait after a 429
MAX_RETRIES = 3

# INSPIRE does not serve embeddings (S2 served SPECTER v2), so they are computed locally.
EMBEDDING_MODEL = 'allenai-specter'     # SPECTER v1, each embedding is made using title abstract of each paper
_model = SentenceTransformer(EMBEDDING_MODEL)

# Metadata fields requested from INSPIRE (the `fields` parameter only works in searches)
FIELDS = ['control_number', 'arxiv_eprints.value', 'titles.title', 'abstracts.value', 'earliest_date', 'citation_count', 'number_of_references']


def get_request(url, headers, params=None, timeout=60, return_type=None):
    default = {} if return_type is None else return_type
    for _ in range(MAX_RETRIES):
        sleep(REQUEST_DELAY)
        try:
            response = requests.get(url, headers=headers, params=params, timeout=timeout)
            if response.status_code == 429:     # rate limited: blocked requests still count, so wait the window out
                sleep(RETRY_DELAY)
                continue
            if response.status_code == 404:     # single-record endpoints (/arxiv/<id>, /literature/<recid>): not in INSPIRE
                return default
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            print(f'REQUEST FAILED | {error}')
            break
    return default


def batched(items: list, batch_size: int):
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def flatten_list(items: list):
    return (
        list(chain.from_iterable(items))
        if items and items[0] is not None else []
    )


_ARXIV_NEW = re.compile(r'(\d{4}\.\d{4,5})(?:v\d+)?') # handles 2101.00001, 0704.0001v2
_ARXIV_OLD = re.compile(r'([a-z]+(?:-[a-z]+)*)(?:\.[a-z]{2})?/(\d{7})(?:v\d+)?', re.I)   # handles hep-th/9711200


def normalize_arxiv_id(text):

    text = str(text).strip()
    text = re.sub(r'^(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf)/', '', text, flags=re.I)
    text = re.sub(r'\.pdf$', '', text, flags=re.I)
    text = re.sub(r'^arxiv\s*:\s*', '', text, flags=re.I)
    text = re.sub(r'\s*\[[^\]]*\]$', '', text)
    match = _ARXIV_NEW.fullmatch(text)
    if match:
        return match.group(1)
    match = _ARXIV_OLD.fullmatch(text)
    if match:
        return f'{match.group(1).lower()}/{match.group(2)}' # the '/' is for hep-th/9711200
    return None


def split_ids(ids: list):
    """-> ([('recid', '451647'), ('arxiv', 'hep-th/9711200'), ...] without duplicates, [unrecognised ids]).
    Bare digits are always INSPIRE recids; arXiv ids need a dot (2101.00001)."""
    keys, invalid, seen = [], [], set()
    for item in ids:
        text = str(item).strip()
        if text.isdigit():
            key = ('recid', text)
        else:
            arxiv_id = normalize_arxiv_id(text)
            if arxiv_id is None:
                invalid.append(item)
                continue
            key = ('arxiv', arxiv_id)
        if key not in seen:
            seen.add(key)
            keys.append(key)
    return keys, invalid


def _earliest_date(metadata: dict):
    if metadata.get('earliest_date'):
        return metadata['earliest_date']
    candidates = [metadata.get('preprint_date')]
    candidates += [str(info['year']) for info in metadata.get('publication_info', []) if info.get('year')]
    candidates = [candidate for candidate in candidates if candidate]
    return min(candidates) if candidates else None


def parse_hit(hit: dict):
    """Convert one INSPIRE record (search hit or single-record response) into the paper dict used by the pipeline."""
    metadata = hit.get('metadata', {})
    recid = hit.get('id') or metadata.get('control_number')
    titles = metadata.get('titles') or []
    abstracts = metadata.get('abstracts') or []
    arxiv_ids = [
        normalize_arxiv_id(eprint['value']) or eprint['value']
        for eprint in metadata.get('arxiv_eprints') or [] if eprint.get('value')
    ]
    date = _earliest_date(metadata)             # 'YYYY', 'YYYY-MM' or 'YYYY-MM-DD'
    return {
        'paperId': str(recid),                      # INSPIRE recid (kept under the old key names)
        'corpusId': int(recid) if recid else None,
        'arxivId': arxiv_ids[0] if arxiv_ids else None,
        'arxivIds': arxiv_ids,
        'title': titles[0].get('title') if titles else None,
        'abstract': abstracts[0].get('value') if abstracts else None,
        'year': int(date[:4]) if date else None,
        'publicationDate': date,
        'referenceCount': metadata.get('number_of_references'),     # not part of the documented schema, may be None
        'citationCount': metadata.get('citation_count'),
        'embedding': None,
    }


def parse_response(response: dict):
    """Handles both a search response ({'hits': {'hits': [...]}}) and a single-record response ({'metadata': ...})."""
    if not isinstance(response, dict):
        return []
    if 'hits' in response:
        return [parse_hit(hit) for hit in response['hits'].get('hits', [])]
    if 'metadata' in response:
        return [parse_hit(response)]
    return []


def embed_papers(papers: list, batch_size: int = 32):
    """Attach paper['embedding'] = {'vector': [...]} (same shape as S2) to every paper with a title and abstract."""
    global _model
    embeddable = [paper for paper in papers if paper.get('title') and paper.get('abstract')]
    if embeddable:
        sep = getattr(_model.tokenizer, 'sep_token', None) or ' '
        vectors = _model.encode(
            [paper['title'] + sep + paper['abstract'] for paper in embeddable],
            batch_size=batch_size, show_progress_bar=False
        )
        for paper, vector in zip(embeddable, vectors):
            paper['embedding'] = {'vector': vector.tolist()}
    return papers


def get_paper_by_arxiv_id(arxiv_id: str):
    """Single lookup through INSPIRE's documented /api/arxiv/<id> endpoint; None if INSPIRE does not have it."""
    papers = parse_response(get_request(
        f'{BASE_URL}/arxiv/{arxiv_id}', headers=HEADERS, params=None, return_type={}
    ))
    return papers[0] if papers else None


def get_papers(
    ids: list,                  # INSPIRE recids and/or arXiv ids, in any mix and any common format
    batch_size: int = 50,       # ids per request (GET only, so they all go into the URL)
    with_embeddings: bool = False,
    retry_missing: bool = True  # look up arXiv ids the batch search did not return one by one
):
    print("PAPERS | GET_PAPERS")
    keys, invalid = split_ids(ids)
    if invalid:
        print(f'PAPERS | skipped unrecognised ids: {invalid[:10]}')

    found = {}
    for keys_batched in batched(keys, batch_size):
        papers = parse_response(get_request(
            f'{BASE_URL}/literature',
            headers=HEADERS,
            params={
                'q': ' or '.join(f'{kind}:{value}' for kind, value in keys_batched),    # recid:451647 or arxiv:2101.00001
                'fields': ','.join(FIELDS),
                'size': len(keys_batched)
            },
            return_type={}
        ))
        # match every hit back to the id it was requested by (search order and fuzziness are not guaranteed)
        by_recid = {paper['paperId']: paper for paper in papers}
        by_arxiv = {arxiv_id: paper for paper in papers for arxiv_id in paper['arxivIds']}
        for kind, value in keys_batched:
            paper = (by_recid if kind == 'recid' else by_arxiv).get(value)
            if paper is not None:
                found[(kind, value)] = paper

    if retry_missing:
        for kind, value in keys:
            if kind == 'arxiv' and (kind, value) not in found:
                paper = get_paper_by_arxiv_id(value)
                if paper is not None:
                    found[(kind, value)] = paper

    not_found = [value for kind, value in keys if (kind, value) not in found]
    if not_found:
        print(f'PAPERS | {len(not_found)} id(s) not found in INSPIRE: {not_found[:10]}')

    papers, seen = [], set()        # request order; a paper requested twice (recid and arXiv id) is returned once
    for key in keys:
        paper = found.get(key)
        if paper is not None and paper['paperId'] not in seen:
            seen.add(paper['paperId'])
            papers.append(paper)
    return embed_papers(papers) if with_embeddings else papers


def filter_papers(
    papers: list,
    categories: list = ['title', 'abstract', 'embedding']
):
    return [
        paper for paper in papers
        if isinstance(paper, dict)
        and all(paper.get(category) is not None for category in categories)
    ]


def get_references(paper_id, batch_size: int = 100):
    """All references of a paper that exist as INSPIRE literature records (citedby:recid:<id>)."""
    references, page = [], 1
    while True:
        response = get_request(
            f'{BASE_URL}/literature',
            headers=HEADERS,
            params={
                'q': f'citedby:recid:{paper_id}',
                'fields': ','.join(FIELDS),
                'size': batch_size,     # max 1000
                'page': page
            },
            return_type={}
        )
        batch = parse_response(response)
        references.extend(batch)
        total = response.get('hits', {}).get('total') if isinstance(response, dict) else None
        if isinstance(total, dict):     # tolerate the raw ElasticSearch shape {'value': n}
            total = total.get('value')
        if len(batch) < batch_size or (total is not None and len(references) >= total):
            break
        page += 1
    return references


def get_relevant_references(paper: dict, batch_size: int = 500, top_k: int = 10):

    references = [
        reference for reference in get_references(paper['paperId'], batch_size)
        if reference['title'] is not None and reference['abstract'] is not None
    ]
    if len(references) == 0:
        return []

    # INSPIRE already returned title + abstract for every reference, so embed them directly
    embed_papers(references)
    paper_vector = (paper.get('embedding') or {}).get('vector')
    if paper_vector is None:
        embedded = embed_papers([dict(paper)])[0].get('embedding')
        if embedded is None:    # the paper itself has no title/abstract to use with the cosine sim
            return []
        paper_vector = embedded['vector']

    similar_reference_indices = torch.topk(
        cos_sim(paper_vector, [reference['embedding']['vector'] for reference in references]),
        k = min(top_k, len(references))
    ).indices[0].tolist()

    for reference in references:
        reference.pop('embedding')

    return [references[index] for index in similar_reference_indices]


def get_paper2embedding(ids: list):
    return {
        paper['paperId']: paper['embedding']['vector']
        for paper in get_papers(ids, with_embeddings= False)
        if (
            type(paper) == dict and
            'embedding' in paper.keys() and
            paper['embedding'] is not None
        )
    }
