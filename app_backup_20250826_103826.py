from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import os, re, math
import numpy as np

import spacy
from spacy.tokens import Doc
from spacy.pipeline import EntityRuler
from collections import Counter
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from rapidfuzz import process
import yake

# ------------- Modèles -------------
nlp = spacy.load("fr_core_news_md")
ruler = nlp.add_pipe("entity_ruler", before="ner")
sbert = SentenceTransformer("all-MiniLM-L6-v2")

try:
    hf_ner = pipeline("token-classification", model="Jean-Baptiste/camembert-ner", aggregation_strategy="simple", use_fast=True)
except Exception as e:
    hf_ner = None

STOP = set("a ai ait ainsi alors apres assez au auprès auquel aussi autre autres avant avec avoir bien car ce cela ces cette comme comment d dans de des du donc dont en encore entre est et etre il ils elle elles on nous vous je tu leur leurs les la le un une au aux des mais ou où ne pas plus pour pourquoi quand que quel quelle quelles quels qui sans se ses son sa sur tres très tout tous vers vos votre vos ceci cela ça c".split())

# ------------- Schémas -------------
class DocIn(BaseModel):
    docId: str = ""
    title: str = ""
    text: str
    query: Optional[str] = None
    top_k: int = 25
    brands: Optional[List[str]] = None
    enable_camembert: bool = True
    enable_ruler: bool = False
    enable_fuzzy: bool = True

class PageData(BaseModel):
    url: str
    title: str = ""
    text: str
    position: int

class CorpusIn(BaseModel):
    query: str
    pages: List[PageData]
    top_k: int = 25

app = FastAPI()

# ------------- Fonctions -------------
def cosine(a, b):
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def normalize_text(raw: str) -> str:
    t = re.sub(r'<script[\s\S]*?</script>', ' ', raw, flags=re.I)
    t = re.sub(r'<style[\s\S]*?</style>', ' ', t, flags=re.I)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+(?:[-'']\w+)*\b", text, flags=re.UNICODE))

def first_n_words(text: str, n: int) -> str:
    words = re.findall(r"\S+", text)
    return " ".join(words[:n])

def token_ok(t):
    return t.is_alpha and not t.is_stop and t.lemma_ and len(t.lemma_)>2 and t.lemma_.lower() not in STOP

def ngrams_from_doc(doc: Doc, n: int):
    toks = [t.lemma_.lower() for t in doc if token_ok(t)]
    out = []
    for i in range(len(toks)-n+1):
        g = toks[i:i+n]
        if any(w in STOP for w in g):
            continue
        out.append(" ".join(g))
    return out

def extract_simple(doc: Doc, text: str, query: Optional[str], top_k: int):
    # Version simplifiée sans les problèmes de ruler
    entities = [{"start":e.start_char,"end":e.end_char,"text":e.text,"label":e.label_,"source":"spacy","score":1.0} for e in doc.ents]
    
    uni = Counter(ngrams_from_doc(doc, 1))
    bi = Counter(ngrams_from_doc(doc, 2))
    tri = Counter(ngrams_from_doc(doc, 3))
    
    kw_extractor = yake.KeywordExtractor(lan="fr", n=3, top=top_k)
    yake_kps = kw_extractor.extract_keywords(text)
    yake_ranked = [{"text": p, "score": float(1.0/(s+1e-9))} for p,s in yake_kps]
    
    return {
        "entities": entities,
        "ngrams": {
            "unigrams": [{"text": t, "tf": int(c)} for t,c in uni.most_common(top_k)],
            "bigrams": [{"text": t, "tf": int(c)} for t,c in bi.most_common(top_k)],
            "trigrams": [{"text": t, "tf": int(c)} for t,c in tri.most_common(top_k)]
        },
        "keyphrases": yake_ranked[:top_k]
    }

# ------------- Endpoints -------------
@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.get("/info")
def info():
    return {"spacy_model": nlp.meta.get("name"), "sbert": "all-MiniLM-L6-v2"}

@app.post("/seo")
def seo(payload: DocIn):
    try:
        full_text = normalize_text(payload.text)
        doc = nlp(full_text)
        result = extract_simple(doc, full_text, payload.query, payload.top_k)
        
        return {
            "docId": payload.docId,
            "title": payload.title,
            "length": {"words": word_count(full_text), "chars": len(full_text)},
            "full": result
        }
    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=500, content={"error": "seo_failed", "detail": str(e)})

@app.post("/seo/corpus")
def analyze_corpus(payload: CorpusIn):
    try:
        results = []
        weights = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        
        for i, page in enumerate(payload.pages[:10]):
            try:
                full_text = normalize_text(page.text)
                if not full_text.strip():
                    continue
                doc = nlp(full_text[:8000])
                result = extract_simple(doc, full_text, payload.query, payload.top_k)
                result["weight"] = weights[min(i, len(weights)-1)]
                result["position"] = page.position
                results.append(result)
            except:
                continue
        
        # Agrégation simple
        all_entities = []
        all_unigrams = Counter()
        for result in results:
            weight = result["weight"]
            for ent in result["entities"]:
                ent["corpus_weight"] = weight
                all_entities.append(ent)
            for uni in result["ngrams"]["unigrams"]:
                all_unigrams[uni["text"]] += int(uni["tf"] * weight)
        
        return {
            "corpus_summary": {
                "total_pages": len(payload.pages),
                "processed": len(results),
                "query": payload.query
            },
            "aggregated_entities": all_entities[:payload.top_k],
            "aggregated_keywords": [{"text": t, "weighted_tf": int(c)} for t, c in all_unigrams.most_common(payload.top_k)],
            "individual_results": results
        }
    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=500, content={"error": "corpus_failed", "detail": str(e)})
