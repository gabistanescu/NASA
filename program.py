# program.py
import os, re, time, json, sys
from pathlib import Path
from urllib.parse import quote
import argparse

import requests
import pandas as pd
import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError
from tqdm import tqdm

# ----------------------------- Paths & Config ---------------------------------

BASE_DIR = Path(__file__).parent.resolve()
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CSV_URL = "https://raw.githubusercontent.com/jgalazka/SB_publications/main/SB_publication_PMC.csv"

CACHE_PATH      = CACHE_DIR / "eupmc_cache.jsonl"          # cache pentru fetch Europe PMC
EMB_CACHE_PATH  = CACHE_DIR / "embeddings_cache.jsonl"     # cache pentru embeddings (id -> vector)
INDEX_PATH      = CACHE_DIR / "spacebio.faiss"
IDS_PATH        = CACHE_DIR / "spacebio_ids.json"
TEXTS_PATH      = CACHE_DIR / "spacebio_texts.json"

EMB_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-2.5-flash"
LOCAL_MODEL_NAME = "sentence-transformers/allenai-specter"  # pt articole științifice

# safety: asigură-te că toate directoarele există
for p in (CACHE_PATH, EMB_CACHE_PATH, INDEX_PATH, IDS_PATH, TEXTS_PATH):
    Path(p).parent.mkdir(parents=True, exist_ok=True)

# ----------------------------- Utils: ID parsing & fetch ----------------------

PMCID_RE = re.compile(r"/pmc/articles/PMC(\d+)", re.IGNORECASE)
PMID_RE  = re.compile(r"(?:pubmed\.ncbi\.nlm\.nih\.gov|ncbi\.nlm\.nih\.gov/pubmed)/(\d+)", re.IGNORECASE)

def extract_pmcid(url: str) -> str | None:
    m = PMCID_RE.search(str(url))
    return m.group(1) if m else None

def extract_pmid(url: str) -> str | None:
    m = PMID_RE.search(str(url))
    return m.group(1) if m else None

def fetch_eupmc_abstract_by_pmcid(pmcid: str) -> dict:
    """
    1) caută PMCID în Europe PMC (preferă SRC:MED/MEDLINE pt abstract)
    2) fallback: mapare la PMID și căutare pe MED
    3) fallback final: EFetch PubMed (XML) <AbstractText>
    """
    base = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    q = f"PMCID:PMC{pmcid}"
    url = f"{base}?query={quote(q)}&format=json&pageSize=25"
    r = requests.get(url, timeout=30)
    if not r.ok:
        return {"pmcid": pmcid, "pmid": None, "abstract": None, "source": None}

    hits = r.json().get("resultList", {}).get("result", [])
    rec_med = next((h for h in hits if h.get("source") in ("MED", "MEDLINE")), None)
    rec_any = rec_med or (hits[0] if hits else None)

    pmid = rec_any.get("pmid") if rec_any else None
    abstract = rec_any.get("abstractText") if rec_any else None

    if not abstract and pmid:
        q2 = f"EXT_ID:{pmid} AND SRC:MED"
        url2 = f"{base}?query={quote(q2)}&format=json&pageSize=1"
        r2 = requests.get(url2, timeout=30)
        if r2.ok:
            hits2 = r2.json().get("resultList", {}).get("result", [])
            if hits2:
                abstract = hits2[0].get("abstractText") or abstract

    if not abstract and pmid:
        efetch = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                  f"?db=pubmed&id={pmid}&retmode=xml")
        r3 = requests.get(efetch, timeout=30)
        if r3.ok:
            m = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", r3.text, flags=re.DOTALL)
            if m:
                abstract = re.sub(r"<[^>]+>", "", " ".join(m)).strip()

    return {
        "pmcid": pmcid,
        "pmid": pmid,
        "abstract": abstract,
        "source": rec_any.get("source") if rec_any else None
    }

def fetch_eupmc_abstract_by_pmid(pmid: str) -> dict:
    """Pentru articole doar PubMed link (fără PMC)."""
    base = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    q = f"EXT_ID:{pmid} AND SRC:MED"
    url = f"{base}?query={quote(q)}&format=json&pageSize=1"
    r = requests.get(url, timeout=30)
    abstract = None
    if r.ok:
        hits = r.json().get("resultList", {}).get("result", [])
        if hits:
            abstract = hits[0].get("abstractText")

    if not abstract:
        efetch = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                  f"?db=pubmed&id={pmid}&retmode=xml")
        r3 = requests.get(efetch, timeout=30)
        if r3.ok:
            m = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", r3.text, flags=re.DOTALL)
            if m:
                abstract = re.sub(r"<[^>]+>", "", " ".join(m)).strip()

    return {"pmcid": None, "pmid": pmid, "abstract": abstract, "source": "MED"}

# ----------------------------- Cache: fetch -----------------------------------

def load_fetch_cache() -> dict[str, dict]:
    cache = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    key = rec.get("pmcid") or rec.get("pmid")
                    if key:
                        cache[str(key)] = rec
                except:
                    pass
    return cache

def append_fetch_cache(rec: dict):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# ----------------------------- Cache: embeddings ------------------------------

def load_emb_cache() -> dict[str, list[float]]:
    cache = {}
    if EMB_CACHE_PATH.exists():
        with open(EMB_CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if rec.get("id") and rec.get("vec"):
                        cache[rec["id"]] = rec["vec"]
                except:
                    pass
    return cache

def append_emb_cache(_id: str, vec: list[float]):
    EMB_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EMB_CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": _id, "vec": vec}, ensure_ascii=False) + "\n")

# ----------------------------- Embeddings backends ----------------------------

_local_model = None  # lazy load

def embed_batch_local(texts: list[str], batch_size: int = 64) -> np.ndarray:
    global _local_model
    from sentence_transformers import SentenceTransformer
    if _local_model is None:
        _local_model = SentenceTransformer(LOCAL_MODEL_NAME)
    X = _local_model.encode(
        texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
    )
    return np.asarray(X, dtype="float32")

def embed_batch_gemini(texts: list[str], client: genai.Client,
                       model: str = EMB_MODEL, batch_size: int = 32,
                       sleep_between_batches: float = 1.0,
                       max_retries: int = 6) -> np.ndarray:
    """Embedding cu Gemini + retry/backoff pe 429; returnează L2-normalized array."""
    vecs: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        payload = [{"role": "user", "parts": [{"text": t[:8000]}]} for t in batch]

        attempt, wait = 0, 2.0
        while True:
            try:
                resp = client.models.embed_content(model=model, contents=payload)
                batch_vecs = [emb.values for emb in resp.embeddings]
                vecs.extend(batch_vecs)
                break  # succes
            except ClientError as e:
                msg = str(e)
                if ("RESOURCE_EXHAUSTED" in msg or "429" in msg) and attempt < max_retries:
                    print(f"[embed] 429/quota – retry in {wait:.1f}s (attempt {attempt+1}/{max_retries})")
                    time.sleep(wait)
                    wait = min(wait * 2, 300)  # max 5 min
                    attempt += 1
                    continue
                raise  # altă eroare: propagă

        time.sleep(sleep_between_batches)  # throttling prietenos

    X = np.asarray(vecs, dtype="float32")
    faiss.normalize_L2(X)
    return X

def embed_corpus_with_cache(texts: list[str], ids: list[str],
                            use_local: bool, client: genai.Client | None) -> np.ndarray:
    """
    - Reia din cache: folosește vectorii deja calculați
    - Calculează doar pentru ID-urile lipsă
    - Scrie incremental în cache (resume-friendly)
    """
    cache = load_emb_cache()

    missing_items = [(t, i) for t, i in zip(texts, ids) if i not in cache]
    print(f"Embeddings în cache: {len(cache)} | lipsă de calculat: {len(missing_items)}")

    # calculează pentru lipsă
    if missing_items:
        batch_texts = [t for t, _ in missing_items]
        if use_local:
            Xmiss = embed_batch_local(batch_texts)
        else:
            if client is None:
                raise RuntimeError("Client Gemini inexistent. Setează GEMINI_API_KEY sau folosește --use-local-embeddings.")
            Xmiss = embed_batch_gemini(batch_texts, client)

        # scrie incremental în cache
        for (t, _id), vec in zip(missing_items, Xmiss):
            append_emb_cache(_id, vec.tolist())
            cache[_id] = vec.tolist()

    # reasamblează X în ordinea ids
    X = np.asarray([cache[_id] for _id in ids], dtype="float32")
    faiss.normalize_L2(X)
    return X

# ----------------------------- Index build/load --------------------------------

def build_or_load_index(texts: list[str], ids: list[str], use_local: bool,
                        client: genai.Client | None, force_rebuild: bool = False):
    """
    - Dacă există index + fișiere → încarcă
    - Altfel: calculează embeddings (cu cache) + creează index + salvează
    """
    if not force_rebuild and INDEX_PATH.exists() and IDS_PATH.exists() and TEXTS_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
        with open(IDS_PATH, "r", encoding="utf-8") as f: ids_loaded = json.load(f)
        with open(TEXTS_PATH, "r", encoding="utf-8") as f: texts_loaded = json.load(f)
        print("Index încărcat:", len(ids_loaded), "documente")
        return index, ids_loaded, texts_loaded

    # asigură directoarele înainte de scriere
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    IDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEXTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    X = embed_corpus_with_cache(texts, ids, use_local, client)
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)
    faiss.write_index(index, str(INDEX_PATH))
    with open(IDS_PATH, "w", encoding="utf-8") as f: json.dump(ids, f, ensure_ascii=False)
    with open(TEXTS_PATH, "w", encoding="utf-8") as f: json.dump(texts, f, ensure_ascii=False)
    print("Index salvat:", len(ids), "documente")
    return index, ids, texts

# ----------------------------- Search (returns doc_index too) ------------------

def search_semantic(query: str, index, ids: list[str], texts: list[str],
                    use_local: bool, client: genai.Client | None, k: int = 5):
    q_texts = [query]
    if use_local:
        qv = embed_batch_local(q_texts)
    else:
        qv = embed_batch_gemini(q_texts, client, batch_size=1, sleep_between_batches=0.0)
    D, I = index.search(qv, k)
    hits = []
    for rank, j in enumerate(I[0]):
        hits.append({
            "rank": rank+1,
            "doc_index": int(j),          # pentru a extrage titlul / linkul din corp
            "id": ids[j],
            "score": float(D[0][rank]),
            "snippet": texts[j][:600]
        })
    return hits

# ----------------------------- Helpers for clean output -----------------------

def _strip_codes(text: str) -> str:
    # scoate [PMC123456], [PMID12345], etc.
    return re.sub(r"\[(?:PMC|PMID|PMCID)\d+\]", "", text)

def _title_and_link_from_doc(doc: str, doc_id: str) -> tuple[str, str]:
    # doc e "[PMCxxxx] Title\n\nAbstract" sau "[PMIDyyyy] Title\n\nAbstract"
    title = doc.split("]", 1)[-1].strip().split("\n", 1)[0].strip()
    if doc_id.startswith("PMC"):
        num = doc_id.replace("PMC", "")
        link = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{num}/"
    else:  # PMID
        num = doc_id.replace("PMID", "")
        link = f"https://pubmed.ncbi.nlm.nih.gov/{num}/"
    return title, link

def _format_history(history: list[dict[str, str]] | None, limit: int = 6) -> str:
    """Convert chat history to a concise text block for the prompt."""
    if not history:
        return ""

    cleaned: list[str] = []
    # limit the number of turns to avoid prompt bloat (most recent first)
    for turn in history[-limit:]:
        role = (turn.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        role_label = "User" if role == "user" else "Assistant"
        cleaned.append(f"{role_label}: {content}")

    if not cleaned:
        return ""

    return "Conversation so far:\n" + "\n".join(cleaned)


def answer_from_hits(query: str, hits, texts: list[str], client: genai.Client,
                     history: list[dict[str, str]] | None = None) -> str:
    # Compose context fără coduri, doar titlu + abstract
    ctx_chunks = []
    for h in hits:
        doc = texts[h["doc_index"]]
        if doc.startswith("[") and "]" in doc:
            doc = doc.split("]", 1)[1].strip()
        ctx_chunks.append(doc[:2000])
    context = "\n\n---\n\n".join(ctx_chunks)

    history_block = _format_history(history)

    prompt_parts = [
        "You are the NASA Space Biology research assistant.",
        "Answer in ENGLISH only.",
        "Provide ONE comprehensive, precise, and accurate explanation to the user's latest question.",
        "Base your answer ONLY on the provided context from the corpus.",
        "Do NOT fabricate information and do NOT include citations or any PMC/PMID codes.",
        "If evidence is mixed, reconcile it clearly.",
    ]

    if history_block:
        prompt_parts.append(history_block)

    prompt_parts.append(f"Context:\n{context}")
    prompt_parts.append(f"Latest question: {query}")
    prompt_parts.append("Answer:")

    prompt = "\n\n".join(prompt_parts)
    resp = client.models.generate_content(
        model=GEN_MODEL,
        contents=[{"role": "user", "parts": [{"text": prompt}]}]
    )
    text = (resp.text or "").strip()
    return _strip_codes(text)

# ----------------------------- Build corpus (PMC + PMID) ----------------------

def build_corpus(max_docs: int | None = None):
    df_raw = pd.read_csv(CSV_URL)
    df = df_raw.drop_duplicates().copy()

    df.loc[:, "pmcid"] = df["Link"].apply(extract_pmcid)
    df.loc[:, "pmid"]  = df["Link"].apply(extract_pmid)

    pmc_ids   = (df.dropna(subset=["pmcid"])["pmcid"].astype(str).drop_duplicates().tolist())
    pmid_only = (df[df["pmcid"].isna() & df["pmid"].notna()]["pmid"]
                   .astype(str).drop_duplicates().tolist())

    if max_docs is not None:
        half = max_docs // 2
        pmc_ids   = pmc_ids[:max(1, half)]
        pmid_only = pmid_only[:max_docs - len(pmc_ids)]

    cache = load_fetch_cache()

    rows_pmc = []
    for pmc in tqdm(pmc_ids, desc="Fetch PMC"):
        if pmc in cache and cache[pmc].get("abstract"):
            rows_pmc.append(cache[pmc])
            continue
        try:
            rec = fetch_eupmc_abstract_by_pmcid(pmc)
        except Exception as e:
            rec = {"pmcid": pmc, "pmid": None, "abstract": None, "source": None, "error": str(e)}
        rows_pmc.append(rec)
        append_fetch_cache(rec)
        time.sleep(0.2)

    rows_pmid = []
    for pmid in tqdm(pmid_only, desc="Fetch PMID-only"):
        if pmid in cache and cache[pmid].get("abstract"):
            rows_pmid.append(cache[pmid])
            continue
        try:
            rec = fetch_eupmc_abstract_by_pmid(pmid)
        except Exception as e:
            rec = {"pmcid": None, "pmid": pmid, "abstract": None, "source": None, "error": str(e)}
        rows_pmid.append(rec)
        append_fetch_cache(rec)
        time.sleep(0.2)

    out_pmc  = pd.DataFrame(rows_pmc)
    out_pmid = pd.DataFrame(rows_pmid)
    if out_pmid.empty:
        out_pmid = pd.DataFrame(columns=["pmid", "pmcid", "abstract", "source"])

    corpus_pmc = (
        df.merge(out_pmc, on="pmcid", how="inner")
          .dropna(subset=["abstract"])
          .copy()
    )
    corpus_pmc["doc"] = corpus_pmc.apply(
        lambda r: f"[PMC{r.pmcid}] {r['Title']}\n\n{r['abstract']}",
        axis=1
    )
    corpus_pmc["doc_id"] = corpus_pmc["pmcid"].apply(lambda x: f"PMC{x}")

    corpus_pmid = (
        df[df["pmcid"].isna()]
          .merge(out_pmid, on="pmid", how="inner")
          .dropna(subset=["abstract"])
          .copy()
    )
    if not corpus_pmid.empty:
        corpus_pmid["doc"] = corpus_pmid.apply(
            lambda r: f"[PMID{r.pmid}] {r['Title']}\n\n{r['abstract']}",
            axis=1
        )
        corpus_pmid["doc_id"] = corpus_pmid["pmid"].apply(lambda x: f"PMID{x}")
    else:
        corpus_pmid = pd.DataFrame(columns=["doc", "doc_id"])

    corpus_all = pd.concat([corpus_pmc, corpus_pmid], ignore_index=True)
    texts = corpus_all["doc"].tolist()
    ids   = corpus_all["doc_id"].tolist()

    n_csv = len(df_raw)
    n_dedup = len(df)
    n_pmcid = int(df["pmcid"].notna().sum())
    n_pmid_only = len(pmid_only)
    n_corpus = len(corpus_all)
    print(f"Stats: CSV rows={n_csv} | after dedup={n_dedup} | with PMCID={n_pmcid} | PMID-only candidates={n_pmid_only} | indexed={n_corpus}")

    return texts, ids, corpus_all

# ----------------------------- Setup & CLI ------------------------------------

def setup_client(use_local: bool) -> genai.Client | None:
    try:
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if use_local:
        print("Folosesc embeddings locale:", LOCAL_MODEL_NAME)
        return None

    env_path = Path(__file__).with_name(".env")
    print("Loading .env from:", env_path, "exists:", env_path.exists())
    load_dotenv(dotenv_path=env_path, override=True)

    api_key = os.getenv("GEMINI_API_KEY")
    print("GEMINI_API_KEY loaded?", "YES" if api_key else "NO")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY nu este setată. Pune-o în .env sau folosește --use-local-embeddings.")
    return genai.Client(api_key=api_key)

def main():
    parser = argparse.ArgumentParser(description="Space Biology Knowledge Engine (PMC + PubMed, Gemini/Local + FAISS)")
    parser.add_argument("--build", action="store_true", help="Refă corpusul (fetch) și reconstruiește indexul.")
    parser.add_argument("--max", type=int, default=None, help="Limitează numărul de articole (împărțire PMC/PMID-only).")
    parser.add_argument("--q", type=str, default=None, help="Întrebare de rulat pe indexul existent (sau nou creat).")
    parser.add_argument("--use-local-embeddings", action="store_true", help="Folosește embeddings locale (SPECTER) în loc de Gemini.")
    parser.add_argument("--topk", type=int, default=5, help="Câte surse afișezi în listă (default: 5).")
    args = parser.parse_args()

    use_local = args.use_local_embeddings
    client = setup_client(use_local)

    need_build = args.build or not (INDEX_PATH.exists() and IDS_PATH.exists() and TEXTS_PATH.exists())

    if need_build:
        texts, ids, _ = build_corpus(max_docs=args.max)
        index, ids, texts = build_or_load_index(texts, ids, use_local, client, force_rebuild=True)
    else:
        index = faiss.read_index(str(INDEX_PATH))
        with open(IDS_PATH, "r", encoding="utf-8") as f: ids = json.load(f)
        with open(TEXTS_PATH, "r", encoding="utf-8") as f: texts = json.load(f)
        print("Index încărcat:", len(ids), "documente")

    if args.q:
        topk = max(1, args.topk)
        hits = search_semantic(args.q, index, ids, texts, use_local, client, k=topk)

        print("\n1) Answer (English)\n")
        if client is None:
            print("(No generative model configured; showing best sources only.)")
        else:
            ans = answer_from_hits(args.q, hits, texts, client)
            print(ans)

        print("\n2) Best sources\n")
        for h in hits:
            doc = texts[h["doc_index"]]
            title, link = _title_and_link_from_doc(doc, h["id"])
            print(f"- {title}\n  {link}\n  score={h['score']:.3f}\n")
    else:
        print("\nGata. Poți întreba acum cu:\n  python program.py --q \"How does microgravity affect bone remodeling?\"")

if __name__ == "__main__":
    main()
