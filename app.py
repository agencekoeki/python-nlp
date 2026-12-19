from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import os, re, math
import numpy as np
from collections import Counter, defaultdict
import html

import spacy
from spacy.tokens import Doc, Token
from spacy.pipeline import EntityRuler
from presque.normalizer import Normalizer

from sentence_transformers import SentenceTransformer
from transformers import pipeline
from rapidfuzz import process
import yake

from pydantic import BaseModel
from datetime import datetime

# ============================================================================
# ???? PARTIE 1 : import linguistique
# ============================================================================

from seo_linguistic_analysis import (
    analyze_sentiment_advanced,
    analyze_readability,
    analyze_first_200_words_linguistic,
    analyze_sentiment_by_sections
)

# ============================================
# IMPORT du nouveau module d'intention
# ============================================
from seo_intent_analysis import (
    classify_search_intent,
    measure_content_intent_alignment,
    compare_with_serp_competitors,
    analyze_full_intent_stack
)



# ------------- Mod??les -------------
nlp = spacy.load("fr_core_news_lg")

# Normaliseur "presque" ??? init une seule fois
_normalizer = Normalizer(nlp)
if not Token.has_extension("norm"):
    Token.set_extension("norm", default=None)

@spacy.Language.component("presque_wrapper")
def presque_wrapper(doc: Doc) -> Doc:
    doc_norm = _normalizer(doc)
    for t, n_t in zip(doc, doc_norm):
        t._.norm = getattr(n_t._, "norm", None)
    return doc

# Ruler avant le NER pour mapper l'argot (Paname -> Paris)
ruler = nlp.add_pipe("entity_ruler", before="ner")
ruler.add_patterns([
    {"label": "GPE", "pattern": "Paname", "id": "Paris"},
    {"label": "GPE", "pattern": "Panam",  "id": "Paris"},
])

# Wrapper presque ?? la fin
nlp.add_pipe("presque_wrapper", last=True)
print("??? Presque actif : normalisation automatique int??gr??e dans le pipeline spaCy")

sbert = SentenceTransformer("all-MiniLM-L6-v2")

try:
    hf_ner = pipeline(
        "token-classification",
        model="Jean-Baptiste/camembert-ner",
        aggregation_strategy="simple",
        use_fast=True
    )
except Exception:
    hf_ner = None

STOP = set("a ai ait ainsi alors apres assez au aupr??s auquel aussi autre autres avant avec avoir bien car ce cela ces cette comme comment d dans de des du donc dont en encore entre est et etre il ils elle elles on nous vous je tu leur leurs les la le un une au aux des mais ou o?? ne pas plus pour pourquoi quand que quel quelle quelles quels qui sans se ses son sa sur tres tr??s tout tous vers vos votre vos ceci cela ??a c".split())

# Entit??s SEO pertinentes ??? on inclut PERSON (utile dans les textes courts)
SEO_ENTITY_TYPES = {
    'PERSON','ORG','GPE','PRODUCT','EVENT','WORK_OF_ART','LAW',
    'LANGUAGE','DATE','TIME','PERCENT','MONEY','QUANTITY','ORDINAL','CARDINAL'
}

# ------------- Sch??mas -------------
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

# ------------- Fonctions utilitaires -------------
def cosine(a, b):
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))



def normalize_text(raw: str) -> str:
    """
    Nettoie et normalise le texte

    ??? GARDE : Suppression scripts/styles + phrases navigation
    ???? AJOUTE : Unicode invalides + s??paration mots coll??s
    """
    # ??? GARDE : Suppression scripts et styles
    t = re.sub(r'<script[\s\S]*?</script>', ' ', raw, flags=re.I)
    t = re.sub(r'<style[\s\S]*?</style>', ' ', t, flags=re.I)
    t = re.sub(r'<[^>]+>', ' ', t)

    # ??? GARDE : Suppression phrases navigation/UI
    navigation_phrases = [
        r"S'applique ??[^\n]+",
        r"Besoin d'aide\s*\?",
        r"Vous voulez plus d'options\s*\?",
        r"Explorez les avantages[^\n]+",
        r"En savoir plus sur[^\n]+",
        r"Cliquez ici pour[^\n]+",
        r"Retour ??[^\n]+"
    ]
    for pattern in navigation_phrases:
        t = re.sub(pattern, '', t, flags=re.I)

    # ???? AJOUTE : D??coder HTML entities
    t = html.unescape(t)

    # ???? AJOUTE : Supprimer caract??res Unicode de contr??le et invalides
    # Garde : lettres, chiffres, ponctuation, espaces, accents
    t = re.sub(r'[\u0000-\u001F\u007F-\u009F\uE000-\uF8FF]', '', t)

    # ???? AJOUTE : S??parer mots coll??s (ex: "LeadershipSc??narios" ??? "Leadership Sc??narios")
    # Ajouter espace avant majuscule si pr??c??d??e de minuscule
    t = re.sub(r'([a-z])([A-Z])', r'\1 \2', t)

    # ??? GARDE : Normalisation espaces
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

def calculate_serp_position_weight(position: int) -> float:
    """Calcule un poids bas?? sur la position SERP"""
    if position <= 3:
        return 1.0
    elif position <= 5:
        return 0.8
    elif position <= 7:
        return 0.6
    elif position <= 10:
        return 0.4
    else:
        return 0.2

# ------------- D??tection automatique du domaine -------------
def detect_domain_from_corpus(results: List[Dict], query: str) -> Dict:
    all_keywords = []
    all_entities = []

    for result in results:
        weight = result.get('weight', 1.0)
        for kw in result.get('keyphrases', []):
            for _ in range(int(kw.get('combined_score', 1.0) * weight)):
                all_keywords.extend(kw['text'].lower().split())
        for ent in result.get('entities', []):
            if ent.get('seo_relevance', 0) > 0.5:
                all_entities.append(ent['text'].lower())

    keyword_freq = Counter(all_keywords)
    domain_keywords = [word for word, freq in keyword_freq.most_common(20)
                       if len(word) > 3 and word not in STOP]

    domain_indicators = {
        'juridique': ['droit', 'loi', 'juridique', 'legal', 'tribunal', 'avocat', 'notaire', 'fiscal', 'succession', 'donation', 'testament'],
        'cuisine': ['recette', 'cuisiner', 'cuisson', 'ingredients', 'plat', 'cuisine', 'gastronomie', 'chef', 'restaurant', 'saveur'],
        'tech': ['technologie', 'digital', 'software', 'application', 'syst??me', 'ordinateur', 'internet', 'donn??es', 'algorithme', 'programmation'],
        'sante': ['sant??', 'm??dical', 'traitement', 'maladie', 'symptome', 'docteur', 'patient', 'th??rapie', 'm??decin', 'clinique'],
        'finance': ['finance', 'argent', 'investissement', 'banque', 'cr??dit', 'pr??t', '??conomie', 'bourse', '??pargne', 'assurance'],
        'sport': ['sport', 'entrainement', 'exercice', 'fitness', 'muscle', 'performance', 'competition', 'athlete', 'coach', '??quipe'],
        'immobilier': ['immobilier', 'maison', 'appartement', 'achat', 'vente', 'location', 'propri??t??', 'logement', 'terrain', 'construction'],
        'automobile': ['voiture', 'automobile', 'v??hicule', 'conduite', 'permis', 'moteur', 'carburant', 'assurance', 'garage', 'r??paration'],
        'jardinage': ['jardin', 'plante', 'fleur', 'potager', 'arbre', 'culture', 'semis', 'arrosage', 'terreau', 'jardinage'],
        'beaute': ['beaut??', 'cosm??tique', 'soin', 'peau', 'maquillage', 'parfum', 'coiffure', 'esth??tique', 'produit', 'visage']
    }

    domain_scores = {}
    for domain, indicators in domain_indicators.items():
        score = sum(keyword_freq.get(ind, 0) for ind in indicators)
        if score > 0:
            domain_scores[domain] = score

    detected_domain = max(domain_scores, key=domain_scores.get) if domain_scores else 'general'
    domain_confidence = domain_scores.get(detected_domain, 0) / max(sum(keyword_freq.values()), 1)

    technical_terms = extract_technical_terms_from_corpus(domain_keywords, detected_domain)

    return {
        'detected_domain': detected_domain,
        'confidence': round(domain_confidence * 100, 2),
        'domain_scores': domain_scores,
        'top_domain_keywords': domain_keywords[:15],
        'technical_terms': technical_terms,
        'corpus_vocabulary_size': len(keyword_freq)
    }

def extract_technical_terms_from_corpus(keywords: List[str], domain: str) -> List[str]:
    technical_criteria = {
        'length': lambda w: 4 <= len(w) <= 15,
        'specificity': lambda w: w not in ['faire', 'avoir', '??tre', 'aller', 'voir', 'savoir', 'pouvoir', 'vouloir'],
        'complexity': lambda w: len(w.split()) <= 1,
    }
    technical_terms = []
    for keyword in keywords:
        if all(criteria(keyword) for criteria in technical_criteria.values()):
            technical_terms.append(keyword)
    return technical_terms[:10]

# ------------- Calculs SEO -------------
def calculate_seo_relevance(entity_text: str, entity_label: str) -> float:
    base_score = 0.5
    if entity_label == 'ORG': base_score += 0.3
    elif entity_label == 'PRODUCT': base_score += 0.4
    elif entity_label == 'GPE': base_score += 0.2
    elif entity_label in ['MONEY', 'PERCENT']: base_score += 0.3
    elif entity_label == 'LAW': base_score += 0.2

    wc = len(entity_text.split())
    if 2 <= wc <= 4: base_score += 0.1
    elif wc == 1 and len(entity_text) > 4: base_score += 0.05

    if len(entity_text) < 3: base_score -= 0.4
    navigation_terms = ['cliquer','acc??der','partager','imprimer','fermer','format','copier','envoyer',
                        'hashtag','facebook','twitter','linkedin','menu','bouton','lien','retour','suivant','pr??c??dent']
    if any(nav in entity_text.lower() for nav in navigation_terms):
        base_score -= 0.6
    if re.match(r'^[A-Z0-9]{3,8}$', entity_text):
        base_score -= 0.3

    return max(0.0, min(1.0, base_score))

def extract_seo_entities(doc: Doc, text: str) -> List[Dict]:
    """Version tol??rante pour textes courts : seuil abaiss??."""
    entities = []
    short = len(text) < 220  # ~40-50 mots
    min_rel = 0.15 if short else 0.3

    for ent in doc.ents:
        if (ent.label_ in SEO_ENTITY_TYPES
            and len(ent.text.strip()) > 2
            and not re.match(r'^\W+$', ent.text)
            and ent.text.lower() not in STOP):
            seo_relevance = calculate_seo_relevance(ent.text, ent.label_)
            if seo_relevance >= min_rel:
                entities.append({
                    "start": ent.start_char, "end": ent.end_char,
                    "text": ent.text, "label": ent.label_,
                    "source": "spacy_filtered", "score": 1.0,
                    "seo_relevance": seo_relevance
                })
    entities.sort(key=lambda x: x['seo_relevance'], reverse=True)
    return entities

def merge_hf_ents(spacy_ents: List[Dict], text: str) -> List[Dict]:
    """Fusionne les entit??s CamemBERT-NER (si dispos) avec celles de spaCy, puis d??doublonne."""
    if not hf_ner:
        return spacy_ents

    out = list(spacy_ents)
    try:
        hf = hf_ner(text)
        for e in hf:
            label = e.get('entity_group') or e.get('entity') or ''
            label = {'PER':'PERSON','ORG':'ORG','LOC':'GPE','MISC':'WORK_OF_ART'}.get(label, label)
            start, end = int(e['start']), int(e['end'])
            span_text = text[start:end]
            ent = {
                "start": start, "end": end, "text": span_text,
                "label": label, "source": "camembert-ner",
                "score": float(e.get('score', 0.85)),
                "seo_relevance": calculate_seo_relevance(span_text, label)
            }
            # Filtre basique (m??mes crit??res que spaCy)
            if (label in SEO_ENTITY_TYPES
                and len(span_text.strip()) > 2
                and not re.match(r'^\W+$', span_text)
                and span_text.lower() not in STOP):
                out.append(ent)

        # d??doublonnage par (start, end, label)
        seen = set(); dedup = []
        for ent in sorted(out, key=lambda x: (x['start'], -x['seo_relevance'])):
            key = (ent['start'], ent['end'], ent['label'])
            if key not in seen:
                seen.add(key); dedup.append(ent)
        return sorted(dedup, key=lambda x: x['seo_relevance'], reverse=True)
    except Exception:
        return spacy_ents

def calculate_keyword_density(text: str, keyword: str) -> float:
    if not keyword:
        return 0.0
    words = re.findall(r'\b\w+\b', text.lower())
    keyword_lower = keyword.lower()
    keyword_count = sum(1 for word in words if keyword_lower in word)
    total_words = len(words)
    return (keyword_count / total_words * 100) if total_words > 0 else 0.0

def analyze_first_200_words_corpus(text: str, query: str, technical_terms: List[str] = []) -> Dict:
    first_200 = first_n_words(text, 200)
    try:
        doc_200 = nlp(first_200)
        entities_200 = extract_seo_entities(doc_200, first_200)
    except Exception:
        entities_200 = []

    query_in_first_200 = query.lower() in first_200.lower() if query else False

    try:
        kw_extractor = yake.KeywordExtractor(lan="fr", n=3, top=15)
        yake_kps_200 = kw_extractor.extract_keywords(first_200)
    except Exception:
        yake_kps_200 = []

    return {
        "word_count": word_count(first_200),
        "char_count": len(first_200),
        "query_present": query_in_first_200,
        "query_density": calculate_keyword_density(first_200, query) if query else 0.0,
        "entities": entities_200[:10],
        "top_keywords": [{"text": p, "score": float(1.0/(s+1e-9)),
                          "seo_potential": calculate_keyword_seo_potential(p, query, technical_terms)}
                         for p, s in yake_kps_200],
        "structure_score": calculate_structure_score(first_200),
        "technical_terms_present": len([term for term in technical_terms if term in first_200.lower()])
    }

def calculate_keyword_seo_potential(keyword: str, query: str, technical_terms: List[str] = []) -> float:
    base_score = 0.5
    if query:
        query_words = set(query.lower().split())
        keyword_words = set(keyword.lower().split())
        overlap = len(query_words.intersection(keyword_words))
        if overlap > 0:
            base_score += 0.3 * (overlap / len(query_words))
    wc = len(keyword.split())
    if wc == 2: base_score += 0.2
    elif wc == 3: base_score += 0.3
    elif wc == 1 and len(keyword) > 4: base_score += 0.1
    if any(stop in keyword.lower() for stop in STOP):
        base_score -= 0.2
    technical_suffixes = ['tion', 'ment', 'age', 'ique', 'able', 'eur', 'ance', 'ence']
    if any(keyword.lower().endswith(suffix) for suffix in technical_suffixes):
        base_score += 0.1
    if technical_terms and any(term in keyword.lower() for term in technical_terms):
        base_score += 0.2
    return max(0.0, min(1.0, base_score))

def calculate_structure_score(text: str) -> float:
    score = 0.0
    wc = word_count(text)
    if 150 <= wc <= 200:
        score += 25.0
    elif 100 <= wc < 150:
        score += 15.0
    sentences = [s.strip() for s in text.split('.') if s.strip()]
    if len(sentences) >= 3:
        score += 25.0
    lens = [len(s.split()) for s in sentences]
    if lens and max(lens) - min(lens) > 5:
        score += 25.0
    if any(marker in text for marker in [':', ';', '???', '-']):
        score += 25.0
    return score

def extract_enhanced_seo(doc: Doc, text: str, query: Optional[str], top_k: int, technical_terms: List[str] = []) -> Dict:
    """Extraction SEO avec entit??s spaCy + fusion CamemBERT + d??doublage"""
    try:
        # Entit??s SEO pertinentes (avec seuil court si besoin)
        entities = extract_seo_entities(doc, text)

        # Fusion des entit??s CamemBERT-NER si dispo
        entities = merge_hf_ents(entities, text)

        # N-grammes
        uni = Counter(ngrams_from_doc(doc, 1))
        bi = Counter(ngrams_from_doc(doc, 2))
        tri = Counter(ngrams_from_doc(doc, 3))

        # Mots-cl??s YAKE + potentiel SEO
        kw_extractor = yake.KeywordExtractor(lan="fr", n=3, top=top_k*2)
        yake_kps = kw_extractor.extract_keywords(text)
        yake_ranked = []
        for phrase, score in yake_kps:
            seo_potential = calculate_keyword_seo_potential(phrase, query, technical_terms)
            yake_ranked.append({
                "text": phrase,
                "yake_score": float(1.0/(score+1e-9)),
                "seo_potential": seo_potential,
                "combined_score": float(1.0/(score+1e-9)) * seo_potential
            })
        yake_ranked.sort(key=lambda x: x['combined_score'], reverse=True)

        # Analyse 200 premiers mots
        first_200_analysis = analyze_first_200_words_corpus(text, query, technical_terms)

        return {
            "entities": entities[:top_k],
            "ngrams": {
                "unigrams": [{"text": t, "tf": int(c), "density": round(c/sum(uni.values())*100, 2) if uni else 0} for t,c in uni.most_common(top_k)],
                "bigrams":  [{"text": t, "tf": int(c)} for t,c in bi.most_common(top_k)],
                "trigrams": [{"text": t, "tf": int(c)} for t,c in tri.most_common(top_k)],
            },
            "keyphrases": yake_ranked[:top_k],
            "first_200_words": first_200_analysis
        }
    except Exception as e:
        print(f"Erreur dans extract_enhanced_seo: {str(e)}")
        return {
            "entities": [],
            "ngrams": {"unigrams": [], "bigrams": [], "trigrams": []},
            "keyphrases": [],
            "first_200_words": {"word_count": 0, "entities": [], "top_keywords": []}
        }

# ------------- Analyse SERP -------------
def identify_rare_keywords(all_results: List[Dict], query: str) -> List[Dict]:
    """Identifie les mots-cl??s rares (opportunit??s SEO ?? la YourTextGuru)"""
    keyword_pages = defaultdict(list)
    keyword_scores = defaultdict(float)

    # Collecter tous les mots-cl??s et leur provenance
    for i, result in enumerate(all_results):
        weight = result.get('weight', 1.0)
        position = result.get('position', i + 1)

        for kw in result.get('keyphrases', []):
            keyword_text = kw['text']
            keyword_pages[keyword_text].append({
                'position': position,
                'weight': weight,
                'seo_potential': kw.get('seo_potential', 0.5),
                'combined_score': kw.get('combined_score', 1.0)
            })
            keyword_scores[keyword_text] += kw.get('combined_score', 1.0) * weight

    rare_keywords = []

    for keyword, appearances in keyword_pages.items():
        frequency = len(appearances)

        # Crit??res pour mots-cl??s "rares" (opportunit??s)
        if 1 <= frequency <= 2 and len(appearances) > 0:
            # Calculer le potentiel de raret??
            avg_position = sum(app['position'] for app in appearances) / frequency
            avg_seo_potential = sum(app['seo_potential'] for app in appearances) / frequency
            total_weight = sum(app['weight'] for app in appearances)

            # Score de raret?? : plus c'est rare et bien positionn??, plus c'est pr??cieux
            rarity_score = (3.0 / frequency) * avg_seo_potential * total_weight

            # Bonus si pr??sent dans le top 3
            if any(app['position'] <= 3 for app in appearances):
                rarity_score *= 1.5

            # Bonus si li?? ?? la requ??te principale
            if query and any(word in keyword.lower() for word in query.lower().split()):
                rarity_score *= 1.3

            rare_keywords.append({
                'text': keyword,
                'frequency': frequency,
                'rarity_score': round(rarity_score, 3),
                'avg_position': round(avg_position, 1),
                'avg_seo_potential': round(avg_seo_potential, 3),
                'opportunity_type': classify_rare_keyword_opportunity(keyword, frequency, avg_position),
                'pages_found': [app['position'] for app in appearances]
            })

    # Trier par score de raret?? d??croissant
    rare_keywords.sort(key=lambda x: x['rarity_score'], reverse=True)

    return rare_keywords[:15]  # Top 15 opportunit??s

def classify_rare_keyword_opportunity(keyword: str, frequency: int, avg_position: float) -> str:
    """Classifie le type d'opportunit?? pour un mot-cl?? rare"""
    if frequency == 1:
        if avg_position <= 3:
            return "exclusive_top3"  # Exclusif et bien positionn?? = p??pite
        elif avg_position <= 7:
            return "exclusive_mid"   # Exclusif position moyenne = opportunit??
        else:
            return "exclusive_low"   # Exclusif mal positionn?? = ?? tester
    elif frequency == 2:
        if avg_position <= 5:
            return "semi_rare_good"  # Peu fr??quent bien positionn?? = int??ressant
        else:
            return "semi_rare_avg"   # Peu fr??quent position moyenne = potentiel
    else:
        return "common"

def calculate_keyword_diversity_score(results: List[Dict]) -> Dict:
    """Calcule la diversit?? s??mantique du corpus (richesse lexicale)"""
    all_keywords = set()
    position_keywords = defaultdict(set)

    for result in results:
        position = result.get('position', 0)
        for kw in result.get('keyphrases', []):
            all_keywords.add(kw['text'])
            position_keywords[position].add(kw['text'])

    # Diversit?? par tranches de positions
    top3_diversity = len(position_keywords[1] | position_keywords[2] | position_keywords[3])
    mid_diversity = len(position_keywords[4] | position_keywords[5] | position_keywords[6] | position_keywords[7])
    low_diversity = len(position_keywords[8] | position_keywords[9] | position_keywords[10])

    return {
        "total_unique_keywords": len(all_keywords),
        "top3_diversity": top3_diversity,
        "mid_positions_diversity": mid_diversity,
        "low_positions_diversity": low_diversity,
        "semantic_richness_score": len(all_keywords) / max(len(results), 1)
    }

def analyze_serp_semantic_patterns(results: List[Dict], query: str, domain_info: Dict) -> Dict:
    """Analyse les patterns s??mantiques du corpus SERP avec info domaine"""
    if not results:
        return {"error": "No results for SERP pattern analysis"}

    # Agr??gation des entit??s par pertinence
    serp_entities = defaultdict(list)
    serp_keywords = Counter()
    serp_first_200_patterns = []

    total_weight = 0

    for result in results:
        weight = result.get('weight', 1.0)
        total_weight += weight

        # Collecte des entit??s avec leurs scores
        for entity in result.get('entities', []):
            if entity.get('seo_relevance', 0) > 0.4:
                serp_entities[entity['text']].append({
                    'weight': weight,
                    'relevance': entity['seo_relevance'],
                    'label': entity['label']
                })

        # Collecte des mots-cl??s pond??r??s
        for kw in result.get('keyphrases', []):
            if kw.get('seo_potential', 0) > 0.3:
                serp_keywords[kw['text']] += kw['combined_score'] * weight

        # Patterns des 200 premiers mots
        first_200 = result.get('first_200_words', {})
        if first_200:
            serp_first_200_patterns.append({
                'weight': weight,
                'word_count': first_200.get('word_count', 0),
                'query_density': first_200.get('query_density', 0),
                'structure_score': first_200.get('structure_score', 0),
                'entities_count': len(first_200.get('entities', [])),
                'technical_terms_count': first_200.get('technical_terms_present', 0)
            })

    # Calcul des entit??s dominantes SERP
    dominant_entities = []
    for entity_text, occurrences in serp_entities.items():
        total_score = sum(occ['weight'] * occ['relevance'] for occ in occurrences)
        frequency = len(occurrences)
        dominant_entities.append({
            'text': entity_text,
            'frequency': frequency,
            'total_score': total_score,
            'avg_relevance': sum(occ['relevance'] for occ in occurrences) / frequency,
            'serp_importance': total_score / total_weight,  # Importance relative dans la SERP
            'label': occurrences[0]['label']  # Label le plus fr??quent
        })

    dominant_entities.sort(key=lambda x: x['serp_importance'], reverse=True)

    # Patterns des 200 premiers mots SERP
    if serp_first_200_patterns:
        avg_first_200 = {
            'avg_word_count': sum(p['word_count'] * p['weight'] for p in serp_first_200_patterns) / total_weight,
            'avg_query_density': sum(p['query_density'] * p['weight'] for p in serp_first_200_patterns) / total_weight,
            'avg_structure_score': sum(p['structure_score'] * p['weight'] for p in serp_first_200_patterns) / total_weight,
            'avg_entities_count': sum(p['entities_count'] * p['weight'] for p in serp_first_200_patterns) / total_weight,
            'avg_technical_terms': sum(p['technical_terms_count'] * p['weight'] for p in serp_first_200_patterns) / total_weight
        }
    else:
        avg_first_200 = {}

    return {
        "dominant_serp_entities": dominant_entities[:15],
        "top_serp_keywords": [{"text": k, "serp_score": v} for k, v in serp_keywords.most_common(20)],
        "first_200_words_patterns": avg_first_200,
        "serp_semantic_density": len(serp_entities) / total_weight if total_weight > 0 else 0,
        "domain_adaptation": {
            'detected_domain': domain_info.get('detected_domain', 'general'),
            'domain_confidence': domain_info.get('confidence', 0),
            'technical_terms_used': domain_info.get('technical_terms', [])
        },
        "content_strategy_insights": generate_content_strategy(dominant_entities, serp_keywords, query, domain_info)
    }

def generate_position_insights(results: List[Dict]) -> List[str]:
    """G??n??re des insights bas??s sur l'analyse des positions SERP"""
    insights = []

    if not results:
        return insights

    # Analyser la distribution des poids
    weights = [r.get('weight', 0) for r in results]
    positions = [r.get('position', 0) for r in results]

    # Insights sur les positions premium
    top3_results = [r for r in results if r.get('position', 0) <= 3]
    if top3_results:
        top3_avg_entities = sum(len(r.get('entities', [])) for r in top3_results) / len(top3_results)
        insights.append(f"Top 3 SERP : moyenne {top3_avg_entities:.1f} entit??s par page (r??f??rence qualit??)")

    # Insights sur les diff??rences positionnelles
    if len(results) >= 5:
        top5_keywords = set()
        bottom5_keywords = set()

        for r in results[:5]:
            for kw in r.get('keyphrases', []):
                top5_keywords.add(kw['text'])

        for r in results[-5:]:
            for kw in r.get('keyphrases', []):
                bottom5_keywords.add(kw['text'])

        exclusive_top = top5_keywords - bottom5_keywords
        if exclusive_top:
            insights.append(f"Mots-cl??s exclusifs top 5 : {len(exclusive_top)} termes discriminants")

    return insights

def generate_content_strategy(entities: List[Dict], keywords: Counter, query: str, domain_info: Dict) -> List[str]:
    """G??n??re des insights strat??giques adapt??s au domaine d??tect??"""
    insights = []

    domain = domain_info.get('detected_domain', 'general')
    technical_terms = domain_info.get('technical_terms', [])

    # Analyse des entit??s dominantes
    if entities:
        top_entities = [e['text'] for e in entities[:5] if e['serp_importance'] > 0.1]
        if top_entities:
            insights.append(f"Entit??s cl??s {domain} ?? int??grer : {', '.join(top_entities[:3])}")

    # Analyse des mots-cl??s s??mantiques dominants
    semantic_keywords = [k for k, score in keywords.most_common(10) if score > 5]
    if semantic_keywords:
        insights.append(f"Champ lexical {domain} dominant : {', '.join(semantic_keywords[:5])}")

    # Termes techniques d??tect??s
    if technical_terms:
        insights.append(f"Termes techniques {domain} d??tect??s : {', '.join(technical_terms[:5])}")

    # Strat??gie de densit?? adapt??e au domaine
    if query:
        insights.append(f"Densit?? cible '{query}' pour secteur {domain} : 1.5-2.5%")

    # Structure recommand??e adapt??e
    insights.append(f"Structure 200 premiers mots secteur {domain} : 160-190 mots, 2-3 entit??s sp??cialis??es")

    return insights

def generate_comprehensive_page_guide(result: Dict, domain_info: Dict, query: str) -> Dict:
    """G??n??re un guide complet par page pour le client"""

    page_guide = {
        "page_info": {
            "url": result.get('url', ''),
            "title": result.get('title', ''),
            "position": result.get('position', 0),
            "serp_weight": result.get('weight', 0),
            "domain": domain_info.get('detected_domain', 'general')
        },
        "content_analysis": {
            "word_count": len(result.get('text', '').split()) if result.get('text') else 0,
            "entities_found": len(result.get('entities', [])),
            "top_entities": [e['text'] for e in result.get('entities', [])[:5]],
            "keywords_count": len(result.get('keyphrases', [])),
            "top_keywords": [kw['text'] for kw in result.get('keyphrases', [])[:10]]
        },
        "first_200_analysis": result.get('first_200_words', {}),
        "seo_opportunities": {
            "missing_query_in_200": not result.get('first_200_words', {}).get('query_present', False),
            "low_entity_count": len(result.get('entities', [])) < 3,
            "structure_issues": result.get('first_200_words', {}).get('structure_score', 0) < 50
        },
        "recommendations": generate_page_recommendations(result, domain_info, query)
    }

    return page_guide

def generate_page_recommendations(result: Dict, domain_info: Dict, query: str) -> List[str]:
    """G??n??re des recommandations sp??cifiques par page"""
    recommendations = []

    domain = domain_info.get('detected_domain', 'general')
    first_200 = result.get('first_200_words', {})

    # Recommandations sur la requ??te principale
    if not first_200.get('query_present', False) and query:
        recommendations.append(f"?????? CRITIQUE: Int??grer '{query}' dans les 200 premiers mots")

    # Recommandations sur les entit??s
    entity_count = len(result.get('entities', []))
    if entity_count < 3:
        recommendations.append(f"???? Enrichir avec plus d'entit??s {domain} (actuellement {entity_count}, cible: 3-5)")

    # Recommandations sur la structure
    structure_score = first_200.get('structure_score', 0)
    if structure_score < 50:
        recommendations.append(f"???? Am??liorer la structure des 200 premiers mots (score: {structure_score}/100)")

    # Recommandations sur la densit??
    query_density = first_200.get('query_density', 0)
    if query and query_density < 1.0:
        recommendations.append(f"???? Augmenter la densit?? de '{query}' (actuellement {query_density:.1f}%, cible: 1.5-2.5%)")
    elif query_density > 3.0:
        recommendations.append(f"?????? R??duire la densit?? de '{query}' (actuellement {query_density:.1f}%, risque sur-optimisation)")

    # Recommandations sur les mots-cl??s techniques
    technical_terms_present = first_200.get('technical_terms_present', 0)
    technical_terms = domain_info.get('technical_terms', [])
    if technical_terms and technical_terms_present < 2:
        recommendations.append(f"???? Int??grer plus de termes {domain}: {', '.join(technical_terms[:3])}")

    return recommendations

# ------------- Guide de r??daction -------------
class GuideIn(BaseModel):
    url: str
    page_title: str = ""
    page_text: str
    target_query: str
    corpus: Dict[str, Any]
    brand_name: Optional[str] = None
    tone: Optional[str] = "professionnel, clair, concret"
    target_audience: Optional[str] = "dirigeants de TPE/PME"
    max_h2: int = 6
    lang: str = "fr"

def _pick_page_result_for_url(corpus: Dict, url: str) -> Dict:
    guides = corpus.get("page_guides", [])
    for g in guides:
        if g.get("page_info", {}).get("url") == url:
            return g
    cand = sorted(corpus.get("individual_results", []), key=lambda r: r.get("position", 999))[:1]
    if cand:
        return generate_comprehensive_page_guide(cand[0], corpus.get("domain_detection", {}), corpus.get("content_brief",{}).get("target_query"))
    return {}

def _mk_meta_title(h1: str, brand: Optional[str], limit=60) -> str:
    base = h1 if len(h1) <= limit else (h1[:limit-1].rstrip() + "???")
    return f"{base} | {brand}" if brand and len(f"{base} | {brand}") <= limit else base[:limit]

def _mk_meta_desc(query: str, value_prop: str, limit=155) -> str:
    raw = f"{query.capitalize()} : {value_prop}. Conseils concrets, exemples, checklist. Demandez votre audit gratuit."
    return raw if len(raw) <= limit else raw[:limit-1].rstrip() + "???"

def _slugify(s: str) -> str:
    s = re.sub(r"[^a-z0-9\- ]", "", s.lower())
    s = re.sub(r"\s+", "-", s).strip("-")
    return re.sub(r"-{2,}", "-", s)

def _choose_outline(kw: list, entities: list, max_h2: int) -> list:
    base = [k for k,_ in kw[:12]] if isinstance(kw[0], tuple) else kw[:12]
    ents = [e for e in entities[:8]]
    seeds = []
    buckets = [
      "D??finition & enjeux",
      "B??n??fices & cas d'usage",
      "M??thodologie pas-??-pas",
      "Points de vigilance & erreurs",
      "Exemples chiffr??s / cas r??els",
      "FAQ"
    ]
    for b in buckets:
        if b not in seeds: seeds.append(b)
    for e in ents[:3]:
        lbl = e if isinstance(e, str) else e.get("text","")
        if lbl and lbl not in seeds:
            seeds.append(f"{lbl} : que faut-il couvrir ?")
    return seeds[:max_h2]

def _build_internal_links(semantic_field: list, count=5) -> list:
    out = []
    for i, term in enumerate(semantic_field[:count]):
        out.append({
          "anchor": term[:45],
          "sentence_before": "Approfondissez ce point.",
          "sentence_link": f"Voir notre guide sur {term}",
          "sentence_after": "Vous pourrez l'appliquer imm??diatement.",
        })
    return out




#####################################################################
#                    6W EXTRACTOR - VERSION PHASE 1 + 2             #
#         Production-ready pour IA, Cyber, M??dical, Formation      #
#         ???? MAINTENANT AVEC EXTRACTION HOW (Comment/M??thode)       #
#         ???? FIX P0 : WHAT + WHERE corrig??s pour textes longs      #
#         ???? FIX P1 : WHO filtr?? par fr??quence                     #
#         ??? PHASE 1 : Embeddings similarity + Chunking s??mantique #
#         ??? PHASE 2 : D??duplication + R??les enrichis + Coref      #
#####################################################################

class SixWOut(BaseModel):
    """Mod??le de sortie pour l'extracteur 6W (Who, What, Where, When, Why, How)"""
    who: List[str]
    who_roles: List[str]
    what: List[str]
    where: List[str]
    when: List[str]
    why: List[str]
    how: List[str]
    confidence: float
    who_main: List[str] = []
    what_main: List[str] = []
    where_main: List[str] = []
    when_main: List[str] = []

# ============= BASE DE DONN??ES MASSIVE - 2000+ ENTIT??S =============

# ========== IA & MACHINE LEARNING (150+) ==========
AI_ENTITIES = {
    # Entreprises IA majeures
    "OpenAI", "Anthropic", "DeepMind", "Google AI", "Microsoft AI", "Meta AI",
    "Hugging Face", "Cohere", "AI21 Labs", "Inflection AI", "Adept AI",
    "Character.AI", "Midjourney", "Stability AI", "Runway", "Replicate",
    "Reka AI", "Mistral AI", "Aleph Alpha", "Together AI", "Anyscale",
    "Modal Labs", "Weights & Biases", "Scale AI", "Labelbox", "Snorkel AI",

    # Mod??les de langage
    "ChatGPT", "GPT-4", "GPT-4o", "GPT-4 Turbo", "GPT-3.5", "GPT-3", "o1", "o1-preview", "o1-mini", "o3",
    "Claude", "Claude 3", "Claude 3.5", "Claude Opus", "Claude Sonnet", "Claude Haiku",
    "Gemini", "Gemini 2.0", "Gemini Pro", "Gemini Ultra", "Gemini Flash", "Gemini Nano",
    "Bard", "PaLM", "PaLM 2", "LaMDA", "Chinchilla",
    "LLaMA", "LLaMA 2", "LLaMA 3", "Llama", "Llama 3.1", "Llama 3.2",
    "Mistral", "Mixtral", "Mixtral 8x7B", "Mixtral 8x22B", "Mistral Large",
    "Grok", "Grok 2", "Grok 3", "xAI",
    "Command R", "Command R+", "Aya",
    "Falcon", "MPT", "Bloom", "Pythia", "GPT-J", "GPT-NeoX",
    "Vicuna", "Alpaca", "Dolly", "StableLM", "RedPajama",
    "Qwen", "Yi", "DeepSeek", "Baichuan", "ChatGLM",

    # Mod??les image/vid??o/audio
    "DALL-E", "DALL-E 2", "DALL-E 3", "Stable Diffusion", "Stable Diffusion XL", "SDXL",
    "Midjourney", "Midjourney V6", "Imagen", "Imagen 2", "Imagen 3",
    "Firefly", "Adobe Firefly", "Sora", "Gen-2", "Gen-3", "Pika", "Pika 1.0",
    "Emu", "DreamStudio", "Leonardo.ai", "Playground AI",
    "Whisper", "ElevenLabs", "Murf AI", "Descript", "Resemble AI",

    # Frameworks & Biblioth??ques
    "TensorFlow", "PyTorch", "JAX", "Flax", "Keras", "Scikit-learn",
    "Transformers", "Hugging Face Transformers", "Diffusers",
    "LangChain", "LlamaIndex", "Haystack", "Semantic Kernel",
    "AutoGPT", "BabyAGI", "AgentGPT", "MetaGPT",
    "vLLM", "TGI", "Text Generation Inference", "Ollama", "LocalAI",
    "GGML", "llama.cpp", "Exllamav2",

    # ML/DL Tools
    "Weights & Biases", "W&B", "MLflow", "Ray", "Kubeflow",
    "DVC", "ClearML", "Neptune.ai", "Comet ML",
    "TensorBoard", "Optuna", "Hyperopt", "Ray Tune",

    # Cloud AI Services
    "Azure AI", "Azure OpenAI", "Azure Cognitive Services",
    "AWS AI", "AWS Bedrock", "SageMaker", "AWS Rekognition",
    "Google Cloud AI", "Vertex AI", "AutoML", "Vision API",
    "Anthropic Claude API", "OpenAI API", "Replicate API",

    # Produits IA end-user
    "GitHub Copilot", "Copilot", "Copilot+", "Copilot Chat",
    "NotebookLM", "Perplexity", "Perplexity Pro",
    "You.com", "Phind", "Cursor", "Replit AI", "Ghostwriter",
    "Tabnine", "Codeium", "Amazon CodeWhisperer",
    "Jasper", "Copy.ai", "Writesonic", "Rytr", "Wordtune",
    "Grammarly", "QuillBot", "Hemingway", "ProWritingAid",
    "Lumen5", "Pictory", "Synthesia", "HeyGen",
    "Otter.ai", "Fireflies.ai", "Fathom", "tldv",

    # Research Labs
    "OpenAI Research", "Google Research", "Microsoft Research",
    "FAIR", "Meta AI Research", "DeepMind Research",
    "Allen Institute for AI", "AI2", "EleutherAI"
}

# ========== CYBERS??CURIT?? (200+) ==========
CYBER_ENTITIES = {
    # Organismes gouvernementaux & CERT
    "ANSSI", "CNIL", "CERT", "CERT-FR", "CERT-EU", "US-CERT",
    "CISA", "NSA", "FBI Cyber", "CIA", "DHS",
    "ENISA", "NCSC", "NCSC-UK", "NCSC-NL",
    "BSI", "CCN-CERT", "CERT-BUND",
    "Europol EC3", "Interpol", "Five Eyes",

    # ??diteurs EDR/XDR
    "CrowdStrike", "Falcon", "SentinelOne", "Singularity",
    "Carbon Black", "VMware Carbon Black", "Cylance",
    "Cybereason", "Cortex XDR", "Palo Alto Cortex",
    "Microsoft Defender", "Defender for Endpoint", "Windows Defender",
    "Symantec", "Norton", "Broadcom Symantec",
    "Trend Micro", "Apex One", "Deep Security",
    "ESET", "ESET Protect", "Kaspersky", "Kaspersky EDR",
    "Bitdefender", "GravityZone", "McAfee", "Trellix",
    "Sophos", "Intercept X", "Avast", "AVG", "Avira",
    "F-Secure", "WithSecure", "Malwarebytes",

    # Firewall & Network Security
    "Palo Alto Networks", "Fortinet", "FortiGate", "Check Point",
    "Cisco", "Cisco Firepower", "Cisco ASA", "Cisco Umbrella",
    "Juniper", "SRX", "pfSense", "OPNsense",
    "WatchGuard", "SonicWall", "Barracuda",
    "Zscaler", "Netskope", "Cloudflare", "Cloudflare Zero Trust",

    # SIEM & Log Management
    "Splunk", "Splunk Enterprise Security", "Elastic", "Elastic Security",
    "IBM QRadar", "QRadar", "ArcSight", "Micro Focus ArcSight",
    "LogRhythm", "Sumo Logic", "Datadog Security",
    "Wazuh", "AlienVault", "OSSIM", "USM",
    "Graylog", "SolarWinds", "ManageEngine EventLog",

    # SOAR & Automation
    "Palo Alto XSOAR", "Cortex XSOAR", "Splunk SOAR", "Phantom",
    "IBM Resilient", "Swimlane", "Demisto", "TheHive",
    "Shuffle", "Tines", "Torq", "Ayehu",

    # Threat Intelligence
    "Mandiant", "Google Threat Intelligence", "FireEye",
    "Recorded Future", "ThreatConnect", "Anomali",
    "ThreatQuotient", "Secureworks", "Talos Intelligence",
    "VirusTotal", "Hybrid Analysis", "Any.Run",
    "MISP", "OpenCTI", "AlienVault OTX",

    # Pentest & Red Team
    "Metasploit", "Metasploit Framework", "Burp Suite", "Burp Suite Pro",
    "Nmap", "Nessus", "Tenable Nessus", "Qualys",
    "Acunetix", "Nikto", "OWASP ZAP", "ZAP",
    "Wireshark", "Tcpdump", "Aircrack-ng",
    "Cobalt Strike", "Havoc", "Sliver", "Brute Ratel",
    "BloodHound", "SharpHound", "Empire", "PowerShell Empire",
    "Mimikatz", "Rubeus", "Kerberoasting",
    "Impacket", "CrackMapExec", "Responder",
    "Hydra", "John the Ripper", "Hashcat",
    "Nuclei", "SQLmap", "ffuf", "Gobuster",

    # IDS/IPS
    "Snort", "Suricata", "Zeek", "Bro IDS",
    "Security Onion", "OSSEC", "Samhain",

    # Vulnerability Management
    "Tenable", "Tenable.io", "Qualys VMDR",
    "Rapid7", "InsightVM", "Nexpose",
    "Greenbone", "OpenVAS", "Lynis",

    # Email Security
    "Proofpoint", "Mimecast", "Barracuda Email Security",
    "Trend Micro Email Security", "Cisco Email Security",
    "Microsoft Defender for Office 365",

    # Identity & Access
    "Okta", "Auth0", "Ping Identity", "ForgeRock",
    "CyberArk", "BeyondTrust", "Thycotic", "Delinea",
    "HashiCorp Vault", "Azure AD", "Microsoft Entra",
    "Duo Security", "RSA SecurID", "YubiKey",

    # Bug Bounty Platforms
    "HackerOne", "Bugcrowd", "YesWeHack", "Intigriti",
    "Synack", "Cobalt.io",

    # Standards & Frameworks
    "MITRE ATT&CK", "ATT&CK", "D3FEND", "CAPEC",
    "OWASP", "OWASP Top 10", "ASVS", "MASVS",
    "NIST", "NIST CSF", "NIST 800-53", "CIS Controls",
    "ISO 27001", "ISO 27002", "SOC 2", "PCI DSS",
    "HIPAA", "GDPR", "RGPD", "NIS2",
    "Zero Trust", "ZTNA", "SASE", "SSE",

    # CVE & Vulnerabilities
    "CVE", "CVSS", "NVD", "CWE", "CPE", "CAPEC",
    "Exploit-DB", "Packet Storm", "SecurityFocus",
    "Log4Shell", "Log4j", "Heartbleed", "Shellshock",
    "BlueKeep", "EternalBlue", "WannaCry", "NotPetya",
    "Spectre", "Meltdown", "Rowhammer",

    # Crawlers/Bots
    "Googlebot", "Bingbot", "Slurp", "Yahoo Slurp",
    "DuckDuckBot", "Yandex Bot", "Baiduspider",
    "Applebot", "AhrefsBot", "SEMrushBot", "MJ12bot",
    "Screaming Frog", "DeepCrawl", "Botify",

    # Malware Families
    "Emotet", "Trickbot", "Qakbot", "IcedID",
    "Cobalt Strike Beacon", "Ryuk", "Conti", "LockBit",
    "BlackCat", "ALPHV", "Hive", "REvil",
    "Dridex", "Zeus", "SpyEye", "Gozi"
}

# ========== M??DICAL & SANT?? (250+) ==========
MEDICAL_ENTITIES = {
    # Organisations internationales
    "OMS", "WHO", "World Health Organization",
    "FDA", "Food and Drug Administration",
    "EMA", "European Medicines Agency",
    "ANSM", "Agence Nationale de S??curit?? du M??dicament",
    "HAS", "Haute Autorit?? de Sant??",
    "CDC", "Centers for Disease Control",
    "NIH", "National Institutes of Health",
    "ECDC", "EFSA", "AIFA", "MHRA", "Swissmedic",

    # Institutions fran??aises
    "Institut Pasteur", "INSERM", "CNRS", "INRAE",
    "Sant?? Publique France", "ANRS", "INCa",
    "AP-HP", "Assistance Publique H??pitaux de Paris",
    "CHU", "CHRU", "CHR", "CH",
    "CHU de Lille", "CHU de Lyon", "CHU de Toulouse",
    "CHU de Bordeaux", "CHU de Nantes", "CHU de Strasbourg",
    "Hospices Civils de Lyon", "HCL", "APHM", "GHU Paris",

    # Big Pharma
    "Pfizer", "Moderna", "AstraZeneca", "Johnson & Johnson", "J&J",
    "Sanofi", "Sanofi-Aventis", "Roche", "Novartis", "GSK",
    "GlaxoSmithKline", "Merck", "MSD", "Merck Sharp & Dohme",
    "BioNTech", "Bayer", "AbbVie", "Bristol Myers Squibb", "BMS",
    "Eli Lilly", "Lilly", "Novo Nordisk", "Gilead", "Gilead Sciences",
    "Amgen", "Regeneron", "Biogen", "Boehringer Ingelheim",
    "Takeda", "Astellas", "Daiichi Sankyo", "Otsuka",
    "Teva", "Mylan", "Viatris", "Sandoz",
    "Servier", "Pierre Fabre", "Ipsen", "Guerbet",

    # Biotech
    "Genentech", "Vertex", "Vertex Pharmaceuticals",
    "Illumina", "10x Genomics", "Pacific Biosciences", "PacBio",
    "Exact Sciences", "Guardant Health", "Foundation Medicine",
    "Moderna Therapeutics", "BioNTech SE",
    "Alnylam", "Ionis", "Sarepta", "Ultragenyx",

    # MedTech
    "Medtronic", "Abbott", "Abbott Laboratories",
    "Boston Scientific", "Stryker", "Zimmer Biomet",
    "Philips Healthcare", "Siemens Healthineers",
    "GE Healthcare", "GE HealthCare", "Canon Medical",
    "Intuitive Surgical", "da Vinci", "Becton Dickinson", "BD",
    "Edwards Lifesciences", "Baxter", "Fresenius",

    # Diagnostics
    "Roche Diagnostics", "Abbott Diagnostics",
    "Siemens Diagnostics", "Danaher", "Beckman Coulter",
    "Bio-Rad", "Qiagen", "Thermo Fisher", "PerkinElmer",

    # e-Sant?? & T??l??m??decine
    "Doctolib", "Qare", "Maiia", "Livi", "MesDocteurs",
    "M??doucine", "Consultations en ligne", "Teladoc",
    "Hellocare", "Medi", "MonDocteur",
    "Alan", "Alan Sant??", "Lydia Sant??",
    "Withings", "Withings Health",

    # Apps Sant??
    "Apple Health", "HealthKit", "Google Fit", "Fitbit",
    "Samsung Health", "Garmin Connect", "Strava",
    "MyFitnessPal", "Lose It", "Noom", "WW", "Weight Watchers",
    "Headspace", "Calm", "Petit Bambou",

    # Dispositifs m??dicaux
    "Freestyle Libre", "Dexcom", "Medtronic Guardian",
    "Omnipod", "Tandem", "Insulet",
    "Philips Respironics", "ResMed", "CPAP",
    "Cochlear", "Med-El", "Oticon",

    # Vaccins
    "Comirnaty", "Spikevax", "Vaxzevria", "Jcovden",
    "Gardasil", "Prevenar", "Rotarix", "MMR",
    "Infanrix", "Pentavac", "Hexyon",

    # M??dicaments courants
    "Doliprane", "Parac??tamol", "Dafalgan", "Efferalgan",
    "Ibuprof??ne", "Advil", "Nurofen", "Aspirine",
    "Amoxicilline", "Augmentin", "Clamoxyl",
    "Levothyrox", "L-Thyroxine", "L??vothyroxine",
    "Metformine", "Glucophage", "Stagid",
    "Lisinopril", "Ramipril", "Perindopril",
    "Atorvastatine", "Lipitor", "Tahor", "Crestor",
    "Omeprazole", "Mopral", "Inexium",
    "Ventolin", "Seretide", "Symbicort",
    "Humira", "Enbrel", "Remicade",
    "Ozempic", "Wegovy", "Trulicity", "Mounjaro",

    # Maladies & Conditions
    "COVID-19", "SARS-CoV-2", "Coronavirus",
    "Omicron", "Delta", "Alpha", "Beta", "Gamma",
    "H1N1", "Grippe A", "Influenza",
    "VIH", "SIDA", "HIV", "AIDS",
    "H??patite A", "H??patite B", "H??patite C",
    "Tuberculose", "Paludisme", "Malaria", "Dengue",
    "Alzheimer", "Parkinson", "Scl??rose en plaques", "SEP",
    "Diab??te", "Diab??te de type 1", "Diab??te de type 2",
    "Hypertension", "HTA", "Tension art??rielle",
    "AVC", "Infarctus", "Insuffisance cardiaque",
    "Cancer", "Leuc??mie", "Lymphome", "M??lanome",
    "Asthme", "BPCO", "Bronchite chronique",
    "Arthrite", "Polyarthrite rhumato??de", "Arthrose",
    "D??pression", "Trouble bipolaire", "Schizophr??nie",
    "Autisme", "TSA", "TDAH", "TDA/H",

    # Sp??cialit??s m??dicales
    "Cardiologie", "Neurologie", "Oncologie", "Pneumologie",
    "Gastro-ent??rologie", "N??phrologie", "Endocrinologie",
    "Rhumatologie", "Dermatologie", "Ophtalmologie",
    "ORL", "Psychiatrie", "P??diatrie", "G??riatrie"
}

# ========== FORMATION & ??DUCATION (300+) ==========
EDUCATION_ENTITIES = {
    # Minist??res & Institutions FR
    "Minist??re de l'??ducation Nationale", "??ducation Nationale", "MENJ",
    "Minist??re de l'Enseignement Sup??rieur", "MESRI",
    "Rectorat", "Acad??mie", "DSDEN", "Inspection Acad??mique",
    "CNED", "Centre National d'Enseignement ?? Distance",
    "CNAM", "Conservatoire National des Arts et M??tiers",
    "CROUS", "CNOUS", "Caisse des D??p??ts",
    "Campus France", "France ??ducation International",
    "P??le Emploi", "France Travail", "France Comp??tences",
    "Caisse des D??p??ts et Consignations",

    # MOOC & Plateformes d'apprentissage
    "Coursera", "Udemy", "edX", "Khan Academy",
    "OpenClassrooms", "Udacity", "Pluralsight",
    "LinkedIn Learning", "Lynda", "Skillshare",
    "DataCamp", "Codecademy", "FreeCodeCamp",
    "Treehouse", "Codewars", "LeetCode", "HackerRank",
    "France Universit?? Num??rique", "FUN MOOC", "FUN",
    "My Mooc", "MOOC Francophone",
    "Alison", "FutureLearn", "Udemy Business",

    # EdTech
    "Duolingo", "Babbel", "Rosetta Stone", "Busuu",
    "Quizlet", "Kahoot", "Anki", "Memrise",
    "Moodle", "Blackboard", "Canvas", "Schoology",
    "Google Classroom", "Microsoft Teams Education",
    "Zoom Education", "ClassDojo", "Edmodo",
    "Padlet", "Nearpod", "Seesaw", "Flipgrid",

    # Certifications IT & Cloud
    "Microsoft Certified", "Azure Certified", "Microsoft Learn",
    "AWS Certified", "AWS Training", "AWS Skill Builder",
    "Google Cloud Certified", "Google Cloud Training",
    "CompTIA", "CompTIA A+", "CompTIA Network+", "CompTIA Security+",
    "Cisco", "CCNA", "CCNP", "CCIE", "Cisco Networking Academy",
    "Red Hat", "RHCSA", "RHCE", "Red Hat Certified",
    "Linux Foundation", "LFCS", "LFCE", "CKA", "CKAD",
    "VMware", "VCP", "VCAP", "VMware Certified",
    "Oracle", "OCA", "OCP", "Oracle Certified",

    # Certifications S??curit??
    "CISSP", "Certified Information Systems Security Professional",
    "CEH", "Certified Ethical Hacker", "EC-Council",
    "OSCP", "Offensive Security Certified Professional",
    "OSWE", "OSEP", "OSED", "OSWP",
    "GIAC", "GSEC", "GCIH", "GPEN", "GWAPT",
    "Security+", "CySA+", "CASP+",

    # Business Schools France
    "HEC Paris", "HEC", "ESSEC", "ESCP Europe", "ESCP",
    "EMLYON", "EM Lyon", "EDHEC", "Audencia", "Grenoble EM",
    "TBS", "Toulouse Business School", "SKEMA",
    "Kedge", "Kedge Business School", "Neoma",
    "Rennes School of Business", "Montpellier Business School",

    # Business Schools International
    "Harvard Business School", "HBS", "Stanford GSB",
    "Wharton", "Wharton School", "MIT Sloan", "Columbia Business School",
    "INSEAD", "London Business School", "LBS",
    "IMD", "IE Business School", "IESE",

    # Grandes ??coles d'Ing??nieurs FR
    "Polytechnique", "??cole Polytechnique", "X",
    "Centrale", "CentraleSup??lec", "Centrale Paris",
    "Mines", "Mines ParisTech", "??cole des Mines",
    "Ponts", "??cole des Ponts", "ENPC",
    "T??l??com Paris", "ENSTA", "Sup??lec",
    "Arts et M??tiers", "ENSAM", "Gadz'Arts",
    "INSA", "INSA Lyon", "UTC", "UTBM", "UTT",
    "ENSEEIHT", "Sup??lec", "ENSAE", "ENSAI",

    # ENS & Universit??s prestigieuses
    "ENS", "??cole Normale Sup??rieure", "ENS Ulm",
    "ENS Lyon", "ENS Cachan", "ENS Rennes",
    "Sorbonne", "Sorbonne Universit??", "Paris 1 Panth??on-Sorbonne",
    "Paris-Saclay", "Universit?? Paris-Saclay",
    "PSL", "Paris Sciences et Lettres",
    "Sciences Po", "Sciences Po Paris", "IEP Paris",
    "Dauphine", "Paris Dauphine", "PSL Dauphine",
    "Pierre et Marie Curie", "Paris 6", "Jussieu",
    "Paris Diderot", "Paris 7",

    # Universit??s internationales
    "MIT", "Massachusetts Institute of Technology",
    "Stanford", "Stanford University", "Harvard", "Harvard University",
    "Cambridge", "University of Cambridge", "Oxford", "University of Oxford",
    "Berkeley", "UC Berkeley", "Caltech", "Princeton",
    "Yale", "Columbia", "University of Chicago", "ETH Zurich",

    # Certifications professionnelles FR
    "CPF", "Compte Personnel de Formation",
    "Qualiopi", "RNCP", "R??pertoire National des Certifications Professionnelles",
    "RS", "R??pertoire Sp??cifique", "Formacode",
    "OPCO", "OPCA", "CPF de transition", "VAE",
    "Validation des Acquis de l'Exp??rience",
    "Bilan de comp??tences", "CEP", "Conseil en ??volution Professionnelle",

    # Coding Bootcamps
    "Le Wagon", "Ironhack", "Wild Code School", "Simplon",
    "O'clock", "La Capsule", "Coding Dojo", "Flatiron School",
    "42", "??cole 42", "Holberton", "Holberton School",
    "Lambda School", "General Assembly", "Hack Reactor",
    "Ada Tech School", "Epitech", "WebForce3",

    # Plateformes e-learning sp??cialis??es
    "Brilliant", "Coursera for Business", "Udacity Nanodegree",
    "Pluralsight Skills", "A Cloud Guru", "Linux Academy",
    "CBT Nuggets", "INE", "ITPro.TV",
    "Cybrary", "TryHackMe", "HackTheBox", "PentesterLab",
    "OverTheWire", "VulnHub", "Root Me",

    # Formations langues
    "Alliance Fran??aise", "British Council", "Goethe-Institut",
    "Instituto Cervantes", "Confucius Institute",

    # Certifications projet & m??thodes
    "PMP", "Project Management Professional", "PMI",
    "PRINCE2", "Agile", "Scrum Master", "CSM",
    "Product Owner", "CSPO", "SAFe", "Scaled Agile",
    "ITIL", "ITIL Foundation", "COBIT",
    "Six Sigma", "Lean Six Sigma", "Black Belt", "Green Belt"
}

# ========== SEO & MARKETING DIGITAL (200+) ==========
SEO_MARKETING = {
    # Publications & Blogs SEO
    "Search Engine Land", "Search Engine Journal", "SEJ",
    "Search Engine Roundtable", "Search Engine Watch",
    "Moz", "Moz Blog", "Whiteboard Friday",
    "Ahrefs", "Ahrefs Blog", "SEMrush", "SEMrush Blog",
    "Backlinko", "Brian Dean Blog",
    "The SEM Post", "Marketing Land",
    "Search Engine Guide", "SEO by the Sea",
    "State of Digital", "Digital Marketing Institute",

    # Outils SEO
    "Ahrefs", "SEMrush", "Moz Pro", "Screaming Frog",
    "Screaming Frog SEO Spider", "Sitebulb", "DeepCrawl", "Lumar",
    "Google Search Console", "GSC", "Bing Webmaster Tools",
    "Yoast SEO", "Rank Math", "All in One SEO", "AIOSEO",
    "Majestic", "Majestic SEO", "SE Ranking", "Serpstat",
    "SpyFu", "BrightEdge", "Conductor", "seoClarity",
    "BuzzSumo", "Surfer SEO", "Clearscope", "MarketMuse",
    "Frase", "Page Optimizer Pro", "POP",

    # Outils techniques SEO
    "OnCrawl", "Botify", "ContentKing", "Oncrawl",
    "WebPageTest", "GTmetrix", "Pingdom", "PageSpeed Insights",
    "Lighthouse", "Core Web Vitals", "CrUX",

    # Analytics & Tag Management
    "Google Analytics", "GA4", "Google Analytics 4",
    "Universal Analytics", "Adobe Analytics", "Matomo",
    "Piwik", "Piwik PRO", "Hotjar", "Crazy Egg",
    "Mixpanel", "Amplitude", "Heap", "Segment",
    "Google Tag Manager", "GTM", "Tealium", "Adobe Launch",
    "Cookiebot", "OneTrust", "Didomi", "Axeptio",

    # Keyword Research
    "Google Keyword Planner", "Keywords Everywhere",
    "Ubersuggest", "AnswerThePublic", "AlsoAsked",
    "KeywordTool.io", "Soovle", "KWFinder",

    # Rank Tracking
    "AccuRanker", "Nightwatch", "SERanking", "Wincher",
    "Advanced Web Ranking", "AWR", "Nozzle",

    # Backlink Analysis
    "Monitor Backlinks", "LinkMiner", "Link Explorer",
    "OpenLinkProfiler", "CognitiveSEO", "LinkResearchTools",

    # Local SEO
    "Moz Local", "BrightLocal", "Whitespark", "Yext",
    "Google Business Profile", "GBP", "Google My Business", "GMB",

    # Agences SEO Francophones
    "Eskimoz", "Ranking Metrics", "NP6", "Synodiance",
    "LaGrandeOurs", "OnCrawl", "YourTextGuru", "Babbar",
    "Secrets2Moteurs", "SEO Camp", "Reacteur",
    "WeBoo", "Alphalyr", "Intuiti", "Peak Ace",

    # Experts SEO reconnus
    "Olivier Andrieu", "Abondance", "Laurent Bourrelly",
    "Isabelle Canivet", "Daniel Roch", "SeoMix",
    "R??mi Mondina", "Sylvain Richard", "Alexandra Martin",
    "Neil Patel", "Brian Dean", "Rand Fishkin", "SparkToro",
    "Barry Schwartz", "Danny Sullivan", "Gary Illyes",
    "John Mueller", "Martin Splitt", "Matt Cutts",
    "Lily Ray", "Marie Haynes", "Glenn Gabe",
    "Cyrus Shepard", "Ross Simmonds",

    # Plateformes publicitaires
    "Google Ads", "Google AdWords", "Display & Video 360", "DV360",
    "Meta Ads", "Facebook Ads", "Instagram Ads",
    "LinkedIn Ads", "LinkedIn Campaign Manager",
    "Twitter Ads", "X Ads", "TikTok Ads", "TikTok for Business",
    "Pinterest Ads", "Snapchat Ads", "Reddit Ads",
    "Microsoft Advertising", "Bing Ads", "Amazon Advertising",
    "Amazon DSP", "Criteo", "Taboola", "Outbrain",

    # Email Marketing
    "Mailchimp", "SendinBlue", "Sendinblue", "Brevo",
    "HubSpot", "ActiveCampaign", "GetResponse",
    "ConvertKit", "AWeber", "Constant Contact",
    "Campaign Monitor", "MailerLite", "Moosend",

    # CRM & Marketing Automation
    "Salesforce", "HubSpot CRM", "Zoho CRM", "Pipedrive",
    "ActiveCampaign", "Marketo", "Adobe Marketo Engage",
    "Pardot", "Eloqua", "Oracle Eloqua",
    "Customer.io", "Klaviyo", "Drip",

    # A/B Testing & CRO
    "Optimizely", "VWO", "Visual Website Optimizer",
    "Google Optimize", "AB Tasty", "Kameleoon",
    "Convert", "Unbounce", "Instapage", "Leadpages",

    # Social Media Management
    "Hootsuite", "Buffer", "Sprout Social", "Later",
    "CoSchedule", "Agorapulse", "SocialBee",
    "Planoly", "Tailwind", "Loomly",

    # Affiliate Marketing
    "Impact", "ShareASale", "CJ Affiliate", "Commission Junction",
    "Rakuten Advertising", "Awin", "TradeDoubler",
    "PartnerStack", "Refersion", "Post Affiliate Pro",

    # Conf??rences SEO
    "BrightonSEO", "SMX", "Pubcon", "MozCon",
    "SEO Camp", "Search Y", "SearchLove"
}

# ========== TECH & CLOUD (250+) ==========
TECH_CLOUD = {
    # GAFAM & Big Tech
    "Google", "Alphabet", "Apple", "Meta", "Facebook",
    "Amazon", "Microsoft", "Netflix", "Tesla",
    "Instagram", "WhatsApp", "Messenger",
    "YouTube", "Gmail", "Google Maps",

    # Cloud Providers
    "AWS", "Amazon Web Services", "EC2", "S3", "Lambda",
    "Azure", "Microsoft Azure", "Azure DevOps",
    "Google Cloud", "GCP", "Google Cloud Platform",
    "Compute Engine", "Cloud Run", "App Engine",
    "IBM Cloud", "Oracle Cloud", "OCI", "Alibaba Cloud", "Aliyun",
    "DigitalOcean", "Linode", "Akamai", "Vultr",
    "OVH", "OVHcloud", "Scaleway", "Clever Cloud",
    "Hetzner", "Contabo", "1&1 IONOS",

    # PaaS & Hosting
    "Heroku", "Vercel", "Netlify", "Railway", "Render",
    "Fly.io", "Deno Deploy", "Cloudflare Pages", "Cloudflare Workers",
    "AWS Amplify", "Azure Static Web Apps", "Firebase Hosting",
    "GitHub Pages", "GitLab Pages",

    # CDN
    "Cloudflare", "Fastly", "Akamai", "Amazon CloudFront",
    "Azure CDN", "KeyCDN", "BunnyCDN", "StackPath",

    # SaaS Business
    "Salesforce", "SAP", "Oracle", "Workday", "ServiceNow",
    "HubSpot", "Zendesk", "Freshworks", "Freshdesk", "Freshservice",
    "Intercom", "Drift", "LiveChat", "Crisp",
    "Monday.com", "Asana", "Trello", "Jira", "Confluence",
    "ClickUp", "Notion", "Coda", "Airtable", "Smartsheet",
    "Linear", "Height", "Shortcut", "Clubhouse",

    # Communication & Collaboration
    "Slack", "Microsoft Teams", "Discord", "Zoom",
    "Google Meet", "Webex", "Cisco Webex", "GoToMeeting",
    "Skype", "Telegram", "Signal", "Element", "Matrix",
    "Mattermost", "Rocket.Chat", "Zulip",

    # Dev Tools & VCS
    "GitHub", "GitLab", "Bitbucket", "Gitea", "Gogs",
    "Azure DevOps", "Azure Repos",
    "Stack Overflow", "Stack Exchange",

    # Package Managers
    "npm", "Node Package Manager", "yarn", "pnpm",
    "PyPI", "Python Package Index", "pip",
    "RubyGems", "Cargo", "Composer", "NuGet",
    "Maven", "Gradle", "Homebrew", "Chocolatey",
    "apt", "yum", "dnf", "pacman",

    # CI/CD
    "Jenkins", "GitLab CI", "GitHub Actions", "CircleCI",
    "Travis CI", "TeamCity", "Bamboo", "Azure Pipelines",
    "AWS CodePipeline", "Google Cloud Build",
    "Drone", "Buildkite", "Semaphore", "Codefresh",

    # Containers & Orchestration
    "Docker", "Podman", "containerd", "LXC", "LXD",
    "Kubernetes", "K8s", "OpenShift", "Red Hat OpenShift",
    "Rancher", "Nomad", "Docker Swarm", "ECS", "EKS", "AKS", "GKE",
    "Helm", "Kustomize", "ArgoCD", "Flux",

    # Infrastructure as Code
    "Terraform", "Pulumi", "CloudFormation", "ARM Templates",
    "Ansible", "Chef", "Puppet", "SaltStack",

    # Monitoring & Observability
    "Datadog", "New Relic", "Dynatrace", "AppDynamics",
    "Splunk", "Grafana", "Prometheus", "Loki", "Tempo",
    "Elastic", "Elasticsearch", "Logstash", "Kibana", "ELK",
    "Sentry", "Rollbar", "Bugsnag", "Honeycomb",
    "Lightstep", "Jaeger", "Zipkin", "OpenTelemetry",

    # Bases de donn??es
    "PostgreSQL", "MySQL", "MariaDB", "Microsoft SQL Server",
    "Oracle Database", "MongoDB", "Cassandra", "CouchDB",
    "Redis", "Memcached", "DynamoDB", "CosmosDB",
    "Elasticsearch", "Solr", "Algolia", "Meilisearch",
    "Neo4j", "ArangoDB", "OrientDB",
    "Firebase", "Firestore", "Realtime Database",
    "Supabase", "PlanetScale", "Neon", "CockroachDB",
    "TimescaleDB", "InfluxDB", "Prometheus", "VictoriaMetrics",

    # Message Queues
    "RabbitMQ", "Apache Kafka", "AWS SQS", "AWS SNS",
    "Google Pub/Sub", "Azure Service Bus", "Azure Event Hubs",
    "Redis Streams", "NATS", "Pulsar",

    # API Tools
    "Postman", "Insomnia", "Swagger", "OpenAPI",
    "Stoplight", "Apigee", "Kong", "Tyk", "AWS API Gateway",

    # Low-Code/No-Code
    "Zapier", "Make", "Integromat", "n8n", "Node-RED",
    "Bubble", "Webflow", "Wix", "Squarespace", "WordPress",
    "Shopify", "WooCommerce", "PrestaShop", "Magento",

    # Langages de programmation
    "Python", "JavaScript", "TypeScript", "Java", "C#",
    "C++", "C", "Go", "Golang", "Rust", "Ruby", "PHP",
    "Swift", "Kotlin", "Dart", "Scala", "Elixir",
    "Haskell", "Clojure", "R", "MATLAB", "Julia",

    # Frameworks Web
    "React", "React.js", "Vue", "Vue.js", "Angular",
    "Svelte", "SvelteKit", "Next.js", "Nuxt", "Nuxt.js",
    "Remix", "Astro", "Gatsby", "Eleventy", "11ty",
    "Django", "Flask", "FastAPI", "Express", "Express.js",
    "Nest.js", "Koa", "Hapi", "Rails", "Ruby on Rails",
    "Laravel", "Symfony", "Spring", "Spring Boot",
    "ASP.NET", "ASP.NET Core", ".NET", "Blazor",

    # Mobile
    "React Native", "Flutter", "Ionic", "Capacitor",
    "Xamarin", "SwiftUI", "Jetpack Compose",
    "Expo", "Cordova", "PhoneGap",

    # Testing
    "Selenium", "Cypress", "Playwright", "Puppeteer",
    "Jest", "Mocha", "Chai", "Jasmine", "Karma",
    "PyTest", "JUnit", "TestNG", "RSpec", "PHPUnit",

    # Microsoft Products
    "Word", "Excel", "PowerPoint", "Outlook", "OneNote",
    "OneDrive", "SharePoint", "Microsoft 365", "Office 365"
}

# ========== M??DIAS & PRESSE (150+) ==========
NEWS_MEDIA = {
    # Presse Tech internationale
    "TechCrunch", "The Verge", "Wired", "Ars Technica",
    "ZDNet", "CNET", "Engadget", "The Next Web", "TNW",
    "VentureBeat", "TechRadar", "Gizmodo", "Mashable",
    "ReadWrite", "Silicon Angle", "The Register",
    "Hacker News", "Product Hunt", "Slashdot",
    "AnandTech", "Tom's Hardware", "PCWorld", "PCMag",

    # Presse business tech
    "Bloomberg", "Bloomberg Technology", "Reuters",
    "Financial Times", "Wall Street Journal", "WSJ",
    "The Information", "Protocol", "Axios",
    "Business Insider", "Forbes", "Fortune",
    "Fast Company", "Inc.", "Entrepreneur",

    # Presse g??n??raliste FR
    "Le Monde", "Le Figaro", "Les Echos", "La Tribune",
    "L'Express", "Le Point", "L'Obs", "Le Nouvel Observateur",
    "Lib??ration", "Mediapart", "Challenges", "Capital",
    "L'Usine Nouvelle", "L'Usine Digitale",
    "La Croix", "Le Parisien", "20 Minutes", "Ouest-France",

    # Presse Tech FR
    "01net", "Numerama", "Frandroid", "Phonandroid",
    "Clubic", "Journal du Net", "JDN",
    "BDM", "Blog du Mod??rateur", "Si??cle Digital",
    "Presse-citron", "FrAndroid", "G??n??ration NT",
    "Tom's Guide", "Tom's Hardware FR",

    # Presse sp??cialis??e
    "MIT Technology Review", "IEEE Spectrum",
    "Nature", "Science", "PNAS", "Cell",
    "The Lancet", "NEJM", "JAMA", "BMJ",

    # Agences de presse
    "AFP", "Agence France-Presse", "Reuters",
    "Associated Press", "AP", "Xinhua", "TASS",
    "DPA", "EFE", "ANSA",

    # Cha??nes TV/Radio
    "CNN", "BBC", "BBC News", "Al Jazeera",
    "France 24", "Euronews", "BFM TV", "BFMTV",
    "CNews", "LCI", "France Info", "RTL", "Europe 1",
    "RMC", "France Inter", "France Culture",

    # Podcasts Tech
    "Accidental Tech Podcast", "ATP", "The Vergecast",
    "Syntax", "JS Party", "The Changelog",
    "Software Engineering Daily", "Talk Python To Me",

    # YouTube Tech
    "Linus Tech Tips", "MKBHD", "Marques Brownlee",
    "Unbox Therapy", "Dave2D", "JerryRigEverything",
    "The WAN Show", "GamersNexus",
    "Underscore_", "Micode", "Trash", "Monsieur Bidouille",

    # R??seaux sociaux
    "Twitter", "X", "LinkedIn", "Reddit", "Hacker News",
    "Product Hunt", "YouTube", "Twitch", "TikTok",
    "Instagram", "Facebook", "Threads", "Mastodon",
    "Bluesky", "Discord", "Telegram"
}

# ========== FINANCE & CRYPTO (100+) ==========
FINANCE_CRYPTO = {
    # Banques fran??aises
    "BNP Paribas", "Cr??dit Agricole", "Soci??t?? G??n??rale",
    "BPCE", "Banque Populaire", "Caisse d'??pargne",
    "Banque Postale", "La Banque Postale", "Cr??dit Mutuel",
    "CIC", "LCL", "Le Cr??dit Lyonnais",
    "Banque de France", "Banque Centrale Europ??enne", "BCE", "ECB",

    # Banques internationales
    "JPMorgan", "Goldman Sachs", "Morgan Stanley",
    "Bank of America", "Citigroup", "Wells Fargo",
    "HSBC", "Barclays", "Deutsche Bank", "UBS", "Credit Suisse",

    # FinTech
    "Revolut", "N26", "Boursorama", "Fortuneo", "Hello Bank",
    "PayPal", "Stripe", "Square", "Block", "Adyen",
    "Klarna", "Affirm", "Afterpay", "Lydia", "Qonto",
    "Shine", "Pennylane", "Agicap", "Spendesk",
    "Wise", "TransferWise", "Payoneer", "Skrill", "Neteller",

    # N??obanques
    "Monzo", "Starling Bank", "Chime", "Varo", "Current",
    "Aspiration", "SoFi", "Marcus", "Ally Bank",

    # Trading & Investissement
    "Interactive Brokers", "IBKR", "Trading 212", "eToro",
    "Degiro", "Saxo Bank", "TD Ameritrade", "Charles Schwab",
    "Fidelity", "Vanguard", "BlackRock", "Robinhood",
    "Webull", "Trade Republic", "Bux", "Lightyear",

    # Crypto Exchanges
    "Binance", "Coinbase", "Coinbase Pro", "Kraken",
    "FTX", "Crypto.com", "KuCoin", "Bitfinex", "Bitstamp",
    "Gemini", "OKX", "Bybit", "Gate.io", "Huobi",

    # Crypto & Blockchain
    "Bitcoin", "BTC", "Ethereum", "ETH", "Binance Coin", "BNB",
    "Ripple", "XRP", "Cardano", "ADA", "Solana", "SOL",
    "Polkadot", "DOT", "Dogecoin", "DOGE", "Shiba Inu", "SHIB",
    "Polygon", "MATIC", "Avalanche", "AVAX", "Chainlink", "LINK",
    "Litecoin", "LTC", "Bitcoin Cash", "BCH",
    "Uniswap", "UNI", "Aave", "AAVE", "Maker", "MKR",
    "Tether", "USDT", "USD Coin", "USDC", "Dai", "DAI",

    # NFT & Web3
    "OpenSea", "Rarible", "Magic Eden", "Blur",
    "MetaMask", "Ledger", "Trezor", "Trust Wallet",
    "Phantom", "Coinbase Wallet"
}

# ========== R??GULATEURS & GOUVERNANCE (50+) ==========
REGULATORS = {
    # Union Europ??enne
    "Commission Europ??enne", "Parlement Europ??en", "Conseil de l'UE",
    "Cour de Justice de l'UE", "CJUE", "BCE", "Banque Centrale Europ??enne",

    # France
    "CNIL", "ANSSI", "ARCEP", "Arcom", "CSA",
    "AMF", "Autorit?? des March??s Financiers",
    "ACPR", "Autorit?? de Contr??le Prudentiel",
    "D??fenseur des Droits", "CADA",

    # USA
    "FTC", "Federal Trade Commission", "SEC",
    "FCC", "CFTC", "FINRA", "FinCEN",

    # UK
    "ICO", "Information Commissioner's Office",
    "FCA", "Financial Conduct Authority",
    "Ofcom", "CMA", "Competition and Markets Authority",

    # International
    "IOSCO", "FATF", "BRI", "Banque des R??glements Internationaux",
    "FMI", "Fonds Mon??taire International", "IMF",
    "Banque Mondiale", "World Bank", "OCDE", "OECD"
}

# ========== LIEUX VIRTUELS & PLATEFORMES (100+) ==========
VIRTUAL_PLACES = {
    # App Stores
    "Chrome Web Store", "Google Play Store", "Google Play",
    "App Store", "Apple App Store", "Mac App Store",
    "Microsoft Store", "Windows Store",
    "Samsung Galaxy Store", "Huawei AppGallery",
    "Amazon Appstore", "F-Droid", "APKMirror",

    # URLs Microsoft ajout??es
    "office.com", "microsoft365.com", "m365.cloud.microsoft",
    "onedrive.com", "sharepoint.com", "teams.microsoft.com",

    # Cloud Platforms
    "Google Cloud Platform", "GCP", "AWS", "Amazon Web Services",
    "Azure", "Microsoft Azure", "Heroku", "Railway",
    "Vercel", "Netlify", "Render", "Fly.io",
    "DigitalOcean", "Linode", "Vultr",

    # Dev Platforms
    "GitHub", "GitLab", "Bitbucket", "Stack Overflow",
    "CodePen", "JSFiddle", "Replit", "Glitch",
    "Observable", "Kaggle", "Google Colab",

    # Communication
    "Slack", "Discord", "Zoom", "Microsoft Teams",
    "Teams", "Google Meet", "Skype", "WebEx",
    "Jitsi", "BigBlueButton", "Whereby",

    # Social Media
    "YouTube", "Twitch", "Reddit", "Hacker News",
    "Product Hunt", "Dev.to", "Medium", "Substack",
    "Ghost", "Mastodon", "Bluesky", "Threads",

    # Forums & Communities
    "Stack Exchange", "Quora", "4chan", "8chan",
    "Lemmy", "Lobsters", "Tildes",

    # Gaming
    "Steam", "Epic Games Store", "GOG", "Origin",
    "Uplay", "Battle.net", "Xbox Live", "PlayStation Network",
    "Nintendo eShop", "Itch.io",

    # Design & Creative
    "Figma", "Canva", "Adobe Creative Cloud",
    "Behance", "Dribbble", "Awwwards"
}

# ???? WHITELIST PRODUITS (??viter confusion produits/lieux)
PRODUCTS_NOT_PLACES = {
    # Communication products
    "Microsoft Teams", "Teams", "Skype", "Skype Entreprise", "Skype for Business",

    # Office products
    "Word", "Excel", "PowerPoint", "Outlook", "OneNote",
    "Publisher", "Access", "Visio", "Project",

    # Services Microsoft
    "Office", "Office 365", "Microsoft 365", "Microsoft 365 Entreprise", "Microsoft 365 Entreprises",
    "Office 2021", "Office 2019", "Office LTSC",

    # Cloud services
    "Azure AD", "Azure Active Directory", "Microsoft Entra",
    "SharePoint", "OneDrive", "Office Mobile",
    "Exchange", "Exchange Online", "Yammer",

    # Autres produits
    "Power BI", "Power Apps", "Power Automate",
    "Dynamics 365", "Windows", "Windows 10", "Windows 11",
    "macOS", "Mac", "PC",

    # Navigateurs
    "Chrome", "Firefox", "Safari", "Edge", "Internet Explorer",
    "Googlebot", "Bingbot"
}

# ========== FUSIONNER TOUT ==========
ALL_KNOWN_ENTITIES = (
    AI_ENTITIES | CYBER_ENTITIES | MEDICAL_ENTITIES | EDUCATION_ENTITIES |
    SEO_MARKETING | TECH_CLOUD | NEWS_MEDIA | FINANCE_CRYPTO |
    REGULATORS | VIRTUAL_PLACES
)

print(f"??? Extracteur 6W PHASE 1+2 : {len(ALL_KNOWN_ENTITIES)} entit??s charg??es")
print(f"??? Whitelist PRODUCTS_NOT_PLACES : {len(PRODUCTS_NOT_PLACES)} produits prot??g??s")

# ============= ??? PHASE 1 : EMBEDDINGS SIMILARITY SEEDS ============= 

SIMILARITY_SEEDS = {
    "ai_product": ["GPT-4", "Claude", "Gemini", "LLaMA", "Mistral", "Bard", "PaLM", "Qwen"],
    "ai_company": ["OpenAI", "Anthropic", "DeepMind", "Hugging Face", "Cohere"],
    "cyber_tool": ["CrowdStrike", "Palo Alto", "Metasploit", "Nmap", "Burp Suite"],
    "cyber_org": ["ANSSI", "CNIL", "CERT", "CISA", "NSA"],
    "pharma": ["Pfizer", "Moderna", "Sanofi", "Roche", "Novartis"],
    "health_org": ["OMS", "WHO", "FDA", "EMA", "HAS"],
    "edu_platform": ["Coursera", "Udemy", "OpenClassrooms", "edX", "Khan Academy"],
    "edu_institution": ["Harvard", "MIT", "Stanford", "Polytechnique", "Sorbonne"],
    "seo_tool": ["Ahrefs", "SEMrush", "Screaming Frog", "Moz", "Yoast"],
    "seo_expert": ["Neil Patel", "Brian Dean", "Rand Fishkin", "Olivier Andrieu"],
    "tech_product": ["Teams", "Slack", "Zoom", "Docker", "Kubernetes"],
    "big_tech": ["Google", "Microsoft", "Apple", "Meta", "Amazon"]
}

_SEED_EMBEDDINGS_CACHE = None

def _get_seed_embeddings():
    """Cache des embeddings de seeds (calcul 1 fois au d??marrage)"""
    global _SEED_EMBEDDINGS_CACHE
    
    if _SEED_EMBEDDINGS_CACHE is None:
        print("[6W PHASE1] Calcul embeddings seeds (fait 1 fois)...")
        _SEED_EMBEDDINGS_CACHE = {}
        for category, seeds in SIMILARITY_SEEDS.items():
            _SEED_EMBEDDINGS_CACHE[category] = sbert.encode(seeds)
        print(f"[6W PHASE1] ??? {len(_SEED_EMBEDDINGS_CACHE)} cat??gories pr??tes")
    
    return _SEED_EMBEDDINGS_CACHE


# ============= FONCTIONS UTILITAIRES =============

def _fw_topk(seq, k, min_k=None):
    """Retourne top k, mais avec minimum adaptif pour textes longs"""
    result = list(seq)[:k] if seq else []
    if min_k and len(result) < min_k:
        return list(seq) if seq else []
    return result

def _fw_detect_known_entities(text: str) -> List[Dict]:
    """D??tecte les entit??s connues par matching exact (case-insensitive)"""
    detected = []
    text_lower = text.lower()

    for entity in ALL_KNOWN_ENTITIES:
        pattern = r'\b' + re.escape(entity.lower()) + r'\b'
        if re.search(pattern, text_lower):
            is_org = entity in (AI_ENTITIES | CYBER_ENTITIES | MEDICAL_ENTITIES |
                               EDUCATION_ENTITIES | NEWS_MEDIA | SEO_MARKETING | REGULATORS)

            detected.append({
                "text": entity,
                "label": "ORG" if is_org else "PRODUCT",
                "source": "whitelist"
            })

    return detected

def _fw_filter_by_frequency(entities: List[str], text: str, min_count: int = 3) -> List[str]:
    """Filtre les entit??s par fr??quence d'apparition"""
    filtered = []
    for entity in entities:
        count = text.lower().count(entity.lower())
        if count >= min_count:
            filtered.append(entity)

    if len(filtered) < 3 and min_count > 2:
        return _fw_filter_by_frequency(entities, text, min_count=2)

    return filtered


# ============= ??? PHASE 2a : COREFERENCE RESOLUTION LIGHT ============= 

def resolve_simple_coreferences(text: str) -> str:
    """
    ??? PHASE 2a - R??solution basique des cor??f??rences sans d??pendance externe
    
    Remplace les pronoms courants par l'entit?? la plus r??cente dans le contexte.
    Pas de mod??le ML, juste des heuristiques robustes.
    
    Exemple :
    "Microsoft lance Copilot. L'entreprise investit 10M$. Elle vise les PME."
    ??? "Microsoft lance Copilot. Microsoft investit 10M$. Microsoft vise les PME."
    """
    try:
        doc = nlp(text[:2000])  # Limiter pour performance
        
        # D??tecter entit??s principales (ORG/PERSON)
        main_entities = []
        for ent in doc.ents:
            if ent.label_ in ("ORG", "PERSON") and len(ent.text) > 3:
                main_entities.append({
                    "text": ent.text,
                    "start": ent.start_char,
                    "end": ent.end_char,
                    "label": ent.label_
                })
        
        if not main_entities:
            return text  # Pas d'entit??s ?? r??f??rencer
        
        # Patterns de cor??f??rence ?? remplacer
        coref_patterns = [
            (r'\bL\'entreprise\b', "ORG"),
            (r'\bLa soci??t??\b', "ORG"),
            (r'\bLa compagnie\b', "ORG"),
            (r'\bL\'organisation\b', "ORG"),
            (r'\bLe groupe\b', "ORG"),
            (r'\bCette entreprise\b', "ORG"),
            (r'\bCette soci??t??\b', "ORG"),
            (r'\bElle\b', "ORG"),  # Ambig?? mais souvent = entreprise
            (r'\bIl\b', "PERSON"),
        ]
        
        result = text
        last_org = None
        last_person = None
        
        # Garder trace de la derni??re entit?? de chaque type
        for ent in sorted(main_entities, key=lambda x: x["start"]):
            if ent["label"] == "ORG":
                last_org = ent["text"]
            elif ent["label"] == "PERSON":
                last_person = ent["text"]
        
        # Remplacer les cor??f??rences
        for pattern, entity_type in coref_patterns:
            replacement = None
            if entity_type == "ORG" and last_org:
                replacement = last_org
            elif entity_type == "PERSON" and last_person:
                replacement = last_person
            
            if replacement:
                # ??viter de remplacer ?? l'int??rieur de mots
                result = re.sub(pattern, replacement, result)
                print(f"[COREF] {pattern} ??? {replacement}")
        
        return result
    
    except Exception as e:
        print(f"[COREF] Error: {e}")
        return text


# ============= ??? PHASE 1+2 : ENRICHISSEMENT EMBEDDINGS + PROTECTION VERSIONS ============= 

def protect_product_versions(text: str) -> tuple:
    """
    ???? FIX P1 : Prot??ge les noms de produits avec versions avant tokenisation spaCy
    
    Transformations :
    - "Qwen 2.5 Pro" ??? "Qwen_2.5_Pro"
    - "GPT-4 Turbo" ??? "GPT-4_Turbo"
    - "Claude 3.5 Sonnet" ??? "Claude_3.5_Sonnet"
    
    Retourne : (texte prot??g??, mapping pour restauration)
    """
    protected = text
    mappings = {}
    
    # Patterns pour mod??les IA avec versions
    version_patterns = [
        (r'\b(Qwen|GPT|Claude|Llama|LLaMA|Mistral|Mixtral|Gemini|Grok|Yi|DeepSeek)\s+([\d\.]+)\s*(Pro|Turbo|Ultra|Plus|Max|Mini)?', 
         r'\1_\2_\3'),
        (r'\b(Office|Windows|macOS)\s+([\d]+)', r'\1_\2'),
    ]
    
    for pattern, replacement in version_patterns:
        matches = re.finditer(pattern, protected, re.IGNORECASE)
        for match in matches:
            original = match.group()
            protected_version = re.sub(pattern, replacement, original)
            protected_version = protected_version.rstrip('_')  # Enlever underscore final si pas de suffixe
            
            protected = protected.replace(original, protected_version)
            mappings[protected_version] = original
            print(f"[VERSION PROTECT] {original} ??? {protected_version}")
    
    return protected, mappings

def restore_product_versions(entities: List[Dict], mappings: dict) -> List[Dict]:
    """Restaure les noms originaux apr??s extraction"""
    restored = []
    for ent in entities:
        text = ent["text"]
        # Chercher si c'est une version prot??g??e
        if text in mappings:
            ent["text"] = mappings[text]
            print(f"[VERSION RESTORE] {text} ??? {mappings[text]}")
        restored.append(ent)
    return restored


def enrich_who_with_embeddings(who_ents: List[Dict], text: str) -> List[Dict]:
    """
    ??? PHASE 1 - Enrichissement WHO par similarit?? s??mantique
    
    D??couvre automatiquement de nouvelles entit??s proches des seeds
    """
    try:
        doc = nlp(text[:2000])
        candidates = []
        
        for ent in doc.ents:
            if (ent.label_ in ("ORG", "PERSON", "PRODUCT") 
                and ent.text not in ALL_KNOWN_ENTITIES
                and len(ent.text) > 3
                and not ent.text in PRODUCTS_NOT_PLACES):
                candidates.append(ent.text)
        
        if not candidates:
            return who_ents
        
        seed_embeddings = _get_seed_embeddings()
        cand_embs = sbert.encode(candidates)
        enriched = []
        
        for i, entity in enumerate(candidates):
            best_cat = None
            best_score = 0.0
            
            for category, seed_embs in seed_embeddings.items():
                scores = np.dot([cand_embs[i]], seed_embs.T)[0]
                max_score = scores.max()
                
                if max_score > best_score and max_score > 0.70:
                    best_score = max_score
                    best_cat = category
            
            if best_cat:
                enriched.append({
                    "text": entity,
                    "label": "ORG" if "company" in best_cat or "org" in best_cat else "PRODUCT",
                    "source": "similarity",
                    "category": best_cat,
                    "confidence": float(best_score)
                })
                print(f"[6W SIMILARITY] ??? {entity} ??? {best_cat} (score: {best_score:.2f})")
        
        return who_ents + enriched
    
    except Exception as e:
        print(f"[6W SIMILARITY] Error: {e}")
        return who_ents


# ============= ??? PHASE 2b : D??DUPLICATION WHO INTELLIGENTE ============= 

def deduplicate_who(who_ents: List[Dict]) -> List[Dict]:
    """
    ???? FIX R??GRESSION : D??duplication CONSERVATRICE
    
    R??gles strictes :
    - Ne supprime QUE si substring EXACTE et m??me source
    - Garde TOUJOURS les sources prioritaires (whitelist, similarity)
    - En cas de doute, GARDE les deux
    
    Exemples :
    ??? "Copilot" + "Microsoft Copilot" ??? garde "Microsoft Copilot"
    ??? "Qwen" + "Microsoft 365" ??? garde les DEUX (pas de relation)
    ??? "Qwen" d??couvert par similarity ??? TOUJOURS gard??
    """
    try:
        if not who_ents:
            return []
        
        # Tri par priorit?? source + longueur
        priority = {
            "whitelist": 5,
            "pattern_explicit": 4,
            "similarity": 4,        # ???? M??me priorit?? que pattern_explicit
            "version_pattern": 3,
            "spacy": 2,
            "camembert": 1
        }
        
        sorted_ents = sorted(
            who_ents,
            key=lambda x: (priority.get(x.get("source", ""), 0), len(x["text"])),
            reverse=True
        )
        
        kept = []
        kept_map = {}  # text_lower ??? entity
        
        for ent in sorted_ents:
            text = ent["text"]
            text_lower = text.lower()
            source = ent.get("source", "")
            
            # ???? R??GLE 1 : Sources prioritaires TOUJOURS gard??es
            if source in ("whitelist", "pattern_explicit", "similarity", "version_pattern"):
                # V??rifier uniquement substring EXACTE
                is_exact_substring = False
                to_remove = []
                
                for kept_text_lower, kept_ent in kept_map.items():
                    # Cas 1 : nouveau est plus long et contient l'ancien
                    if kept_text_lower in text_lower and kept_text_lower != text_lower:
                        # "copilot" in "microsoft copilot" ??? remplacer
                        to_remove.append(kept_text_lower)
                        is_exact_substring = True
                    # Cas 2 : nouveau est plus court et dans l'ancien
                    elif text_lower in kept_text_lower and text_lower != kept_text_lower:
                        # "copilot" d??j?? dans "microsoft copilot" ??? skip
                        is_exact_substring = True
                        break
                
                # Supprimer les anciens plus courts
                for old_text in to_remove:
                    kept = [e for e in kept if e["text"].lower() != old_text]
                    del kept_map[old_text]
                    print(f"[DEDUP] {old_text} remplac?? par {text_lower}")
                
                if not is_exact_substring:
                    kept.append(ent)
                    kept_map[text_lower] = ent
                    
            else:
                # ???? R??GLE 2 : Sources secondaires - d??duplication classique
                is_substring = False
                
                for kept_text_lower in kept_map.keys():
                    # Seulement si substring ET m??me type d'entit??
                    if (text_lower in kept_text_lower or kept_text_lower in text_lower) and text_lower != kept_text_lower:
                        kept_label = kept_map[kept_text_lower].get("label", "")
                        curr_label = ent.get("label", "")
                        
                        # Ne d??dupliquer que si m??me type
                        if kept_label == curr_label:
                            is_substring = True
                            break
                
                if not is_substring:
                    kept.append(ent)
                    kept_map[text_lower] = ent
        
        print(f"[DEDUP] {len(who_ents)} ??? {len(kept)} entit??s (conservateur)")
        return kept
    
    except Exception as e:
        print(f"[DEDUP] Error: {e}")
        return who_ents


def _fw_pick_ents(doc: Doc, text: str, use_camembert: bool = True, query: Optional[str] = None):
    """
    Extrait WHO, WHERE, WHEN
    
    ??? GARDE : Toute la logique existante Phase 1+2
    ??? PHASE 3 : Scoring + Relevance + Smart Merge + Quality Filters
    """
    who = []
    where = []
    when = []

    try:
        BLACKLIST_WHO = {
            "Premium", "Personnel", "Famille", "Universitaires",
            "SMB", "Entreprise", "Basique", "Standard", "Business",
            "Pro", "Plus", "Essentiel", "Complet",
            "Rattrapez", "Promouvez", "D??couvrez", "T??l??chargez",
            "Joignez", "Explorez", "Apprendre", "Regarder",
            "Trouvez", "Assurez", "Participez", "Construire",
            "Flux", "Pour", "Avec", "Dans", "Sur"
        }

        BLACKLIST_WHERE = {
            "Copilot", "Microsoft 365", "Teams", "communaut?? Copilot",
            "Kit de r??ussite", "Guide", "Blog", "Communaut??"
        } | PRODUCTS_NOT_PLACES

        # 1. Whitelist
        whitelist_entities = _fw_detect_known_entities(text)
        for ent in whitelist_entities:
            if ent["text"] in PRODUCTS_NOT_PLACES:
                who.append(ent)
            elif ent["label"] in ("ORG", "PERSON"):
                who.append(ent)
            elif ent["label"] in ("PRODUCT", "PLACE"):
                if ent["text"] in VIRTUAL_PLACES and ent["text"] not in BLACKLIST_WHERE:
                    where.append({"text": ent["text"], "label": "PLACE", "source": "whitelist"})
                else:
                    who.append(ent)

        # 2. Produits explicites
        common_products = [
            "Word", "Excel", "PowerPoint", "Outlook", "OneNote",
            "Access", "Publisher", "Visio", "Project",
            "Microsoft Teams", "Teams", "OneDrive", "SharePoint",
            "Exchange", "Exchange Online", "Skype", "Skype Entreprise",
            "Office", "Office 365", "Microsoft 365",
            "Office 2021", "Office 2019", "Office LTSC",
            "Copilot", "Microsoft Copilot", "Copilot pour Microsoft 365",
            "Windows", "Windows 10", "Windows 11", "macOS"
        ]

        text_lower = text.lower()
        for product in common_products:
            pattern = r'\b' + re.escape(product.lower()) + r'\b'
            if re.search(pattern, text_lower):
                already_present = any(w["text"].lower() == product.lower() for w in who)
                if not already_present and product not in BLACKLIST_WHO:
                    who.append({"text": product, "label": "PRODUCT", "source": "pattern_explicit"})

        # 3. spaCy NER
        for e in doc.ents:
            entity_text = e.text.strip()
            if re.search(r'[^\w\s\-\'??????????????????????????????????]', entity_text):
                continue
            if entity_text and entity_text[0].islower():
                continue
            if len(entity_text) > 10 and sum(1 for c in entity_text if c.isupper()) > len(entity_text) * 0.6:
                continue

            if e.label_ in ("PERSON", "ORG"):
                if entity_text in BLACKLIST_WHO:
                    continue
                if entity_text.upper() != entity_text or len(entity_text) > 4:
                    who.append({"text": entity_text, "label": e.label_, "source": "spacy"})
            elif e.label_ in ("GPE", "LOC"):
                if (entity_text not in PRODUCTS_NOT_PLACES and entity_text not in BLACKLIST_WHERE
                    and entity_text not in ["Eskimoz", "Experience", "Expertise", "Authoritativeness", "Trustworthiness"]
                    and "mozilla" not in entity_text.lower() and "/" not in entity_text
                    and not (entity_text.isupper() and len(entity_text) <= 5)):
                    where.append({"text": entity_text, "label": e.label_, "source": "spacy"})
            elif e.label_ in ("DATE", "TIME"):
                when.append({"text": entity_text, "label": e.label_, "source": "spacy"})

        # 4. CamemBERT
        if use_camembert and hf_ner:
            try:
                hf = hf_ner(text)
                for e in hf:
                    label = e.get('entity_group') or e.get('entity')
                    if label in ('PER', 'ORG', 'LOC'):
                        entity_text = text[e['start']:e['end']].strip()
                        if len(entity_text) > 3 and entity_text not in BLACKLIST_WHO:
                            if label in ('PER', 'ORG'):
                                who.append({
                                    "text": entity_text,
                                    "label": "PERSON" if label == "PER" else "ORG",
                                    "source": "camembert"
                                })
            except Exception:
                pass

        # ??? PHASE 1 : Embeddings
        print(f"[6W DEBUG] WHO avant embeddings : {len(who)}")
        who = enrich_who_with_embeddings(who, text)
        print(f"[6W DEBUG] WHO apr??s embeddings : {len(who)}")

        # ??? PHASE 2 : D??tection versions
        version_entities = detect_product_versions_post_extraction(text, who)
        who.extend(version_entities)
        print(f"[6W DEBUG] WHO apr??s versions : {len(who)}")

        # ??? PHASE 3a : Calcul scores
        print("[6W PHASE3] Calcul scores de confiance...")
        for ent in who:
            ent["confidence_score"] = calculate_entity_confidence_score(ent, text, doc)
            ent["relevance_score"] = calculate_contextual_relevance(ent, text, query)
            ent["metadata"] = calculate_entity_metadata(ent, text, doc)
        
        # Trier par score combin??
        for ent in who:
            ent["combined_score"] = round(
                (ent["confidence_score"] * 0.6) + (ent["relevance_score"] * 0.4),
                3
            )
        who.sort(key=lambda x: x["combined_score"], reverse=True)

        # ??? PHASE 3b : Smart Merging
        who = smart_merge_related_entities(who, text)

        # ??? PHASE 3c : Quality Filters
        who = apply_quality_filters(who, text, min_confidence=0.3)

        # ??? PHASE 2 : D??duplication (apr??s filtres)
        who = deduplicate_who(who)

        # 5. Patterns temporels
        temporal_patterns = [
            r'\b\d{1,2}\s+(?:Jan(?:vier)?|F??v(?:rier)?|Mar(?:s)?|Avr(?:il)?|Mai|Juin|Juil(?:let)?|Ao[??u]t|Sep(?:tembre)?|Oct(?:obre)?|Nov(?:embre)?|D[??e]c(?:embre)?)\s+\d{4}\b',
            r'\ble\s+\d{1,2}\s+\w+\s+\d{4}\b',
            r'\b\d{4}-\d{2}-\d{2}\b',
            r'\b\d{1,2}[h:]\d{2}\b',
            r'\bhier\b', r"\baujourd'hui\b", r'\bdemain\b', r'\bmaintenant\b',
            r'\br??cemment\b', r'\bbient??t\b', r'\bhier soir\b', r'\bce matin\b',
            r'\bla semaine (?:derni??re|prochaine|pass??e)\b',
            r'\ble mois (?:dernier|prochain|pass??)\b',
            r"\bl'an (?:dernier|prochain|pass??)\b",
            r'\bce mois-ci\b', r'\bcette ann??e\b', r"\bl'ann??e derni??re\b",
            r"\bd'ici (?:la fin de l'ann??e|fin \d{4}|le \d+)\b",
            r'\bau (?:dernier|prochain|premier|second|troisi??me|quatri??me) trimestre\b',
            r'\bil y a (?:quelques|plusieurs) (?:jours|semaines|mois|ann??es)\b',
            r'\bdepuis (?:quelques|plusieurs) (?:jours|semaines|mois|ann??es)\b',
            r'\ben (?:janvier|f??vrier|mars|avril|mai|juin|juillet|ao??t|septembre|octobre|novembre|d??cembre)\b',
            r'\bdepuis \d{4}\b', r'\ben \d{4}\b',
            r'\bde \d{4} ?? \d{4}\b', r'\bentre \d{4} et \d{4}\b',
            r'\b\d+\s+(?:ans|ann??es|mois|semaines|jours)\b',
        ]

        for pattern in temporal_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                temporal_text = match.group().strip()
                normalized = re.sub(r'^(?:le|la|l\')\s+', '', temporal_text, flags=re.I)
                already_exists = any(
                    normalized.lower() == re.sub(r'^(?:le|la|l\')\s+', '', w["text"], flags=re.I).lower()
                    for w in when
                )
                if not already_exists:
                    when.append({"text": temporal_text, "label": "TIME", "source": "pattern"})

        # 6. Nettoyage final
        def _uniq_clean(L):
            seen = {}
            for d in L:
                clean_text = d["text"].strip()
                if any(blocked in clean_text.lower() for blocked in ["mozilla", "compatible", "chrome/", "safari/"]):
                    continue
                if clean_text and len(clean_text) > 2 and clean_text not in seen:
                    if d.get("source") in ("whitelist", "pattern_explicit", "similarity", "version_pattern"):
                        seen[clean_text] = {**d, "text": clean_text}
                    elif len(clean_text) == 3 and clean_text.isupper():
                        if clean_text in {"GCP", "AWS", "FDA", "OMS", "WHO", "NSA", "FBI", "CVE", "CPF"}:
                            seen[clean_text] = {**d, "text": clean_text}
                    else:
                        seen[clean_text] = {**d, "text": clean_text}
            return list(seen.values())

        who_cleaned = _uniq_clean(who)
        print(f"[6W DEBUG] WHO final : {len(who_cleaned)} entit??s")

        return who_cleaned, _uniq_clean(where), _uniq_clean(when)

    except Exception as e:
        print(f"[6W] Error: {e}")
        import traceback
        traceback.print_exc()
        return [], [], []



def _fw_clean_text(text: str) -> str:
    """Nettoie la ponctuation finale et les espaces."""
    return re.sub(r'\s*[,;:.!?]+\s*$', '', text.strip())


# ============= ??? PHASE 1+2 : WHAT AM??LIOR?? ============= 

def _fw_head_verb_and_object(doc: Doc, text: str):
    """
    ??? PHASE 1+2 + FIX P3 : WHAT avec chunking s??mantique + coupe intelligente
    
    ???? FIX P3 : Coupe au "pour" / "grace" / "gr??ce" / "via" / "avec" / "par"
    """
    try:
        root = None
        for token in doc:
            if token.dep_ == "ROOT":
                root = token
                break

        if not root or root.pos_ not in ("VERB", "AUX"):
            for token in doc:
                if token.pos_ == "VERB":
                    root = token
                    break

        if not root:
            words = text.split()[:10]
            return [" ".join(words)] if words else []

        verb = root.lemma_ if root.pos_ == "VERB" else root.text
        
        # ??? STRAT??GIE 1 : Noun chunks (plus concis)
        what_candidates = []
        
        for chunk in doc.noun_chunks:
            if chunk.start > root.i and (chunk.start - root.i) <= 5:
                candidate = f"{verb} {chunk.text}"
                
                # ???? FIX P3 : Couper aux stop words
                stop_words = [" pour ", " grace ", " gr??ce ", " via ", " avec ", " par "]
                for stop in stop_words:
                    if stop in candidate.lower():
                        candidate = candidate.split(stop)[0]
                        break
                
                # Limiter longueur
                if len(candidate) <= 80:
                    what_candidates.append(candidate.strip())
        
        # STRAT??GIE 2 : Dependency parsing (fallback)
        if not what_candidates:
            candidates = []
            for child in root.children:
                if child.dep_ in ("obj", "dobj", "obl", "xcomp", "ccomp", "oprd", "attr"):
                    span_start = child.left_edge.i
                    span_end = child.right_edge.i + 1

                    if span_end < len(doc):
                        next_token = doc[span_end]
                        if next_token.pos_ == "ADP":
                            for i in range(span_end + 1, min(span_end + 6, len(doc))):
                                if doc[i].pos_ in ("PUNCT", "VERB"):
                                    span_end = i
                                    break
                            else:
                                span_end = min(span_end + 5, len(doc))

                    span = doc[span_start:span_end]
                    candidate = re.sub(r'\s+', ' ', span.text).strip()

                    if 2 <= len(candidate) <= 200:
                        candidates.append(candidate)

            if candidates:
                complements = " ".join(candidates)
                what = f"{verb} {complements}"
            else:
                verb_position = root.i
                remaining_words = [t.text for t in doc[verb_position+1:min(verb_position+9, len(doc))]]
                what = f"{verb} {' '.join(remaining_words)}" if remaining_words else verb

            # ???? FIX P3 : Couper aux stop words
            stop_words = [" pour ", " grace ", " gr??ce ", " via ", " avec ", " par "]
            for stop in stop_words:
                if stop in what.lower():
                    what = what.split(stop)[0]
                    break
            
            what = re.sub(r'\s+', ' ', what).strip()
            what = re.sub(r'\s*[,;:.!?]+\s*$', '', what)

            if len(what) > 200:
                what = what[:200].rsplit(' ', 1)[0]
            
            what_candidates = [what] if what and len(what) > 3 else []
        
        # Top 2 actions
        return what_candidates[:2] if what_candidates else []

    except Exception as e:
        print(f"[6W] Error in _fw_head_verb_and_object: {e}")
        import traceback
        traceback.print_exc()
        return []


# ============= ??? PHASE 2c : R??LES CONTEXTUELS ENRICHIS ============= 

def _fw_roles_from_dep(doc: Doc, who_list: List[str], who_ents: List[Dict] = None):
    """
    ??? PHASE 2c + PHASE 3 : R??les contextuels enrichis
    
    ???? FIX P1 : Propagation des cat??gories similarity
    
    VERSION HYBRIDE AM??LIOR??E :
    - Whitelist (priorit?? 1)
    - Cat??gories similarity (priorit?? 1.5) ??? NOUVEAU
    - Patterns contextuels (priorit?? 2)
    """
    try:
        if who_ents is None:
            who_ents = []
        
        roles = {}
        text_lower = doc.text.lower()

        for who_name in who_list:
            role = None
            who_lower = who_name.lower()
            
            # Chercher metadata dans who_ents
            matching_ent = next((e for e in who_ents if e["text"] == who_name), None)

            # ========== PRIORIT?? 1 : WHITELIST ==========

            # --- M??DIAS & PRESSE ---
            if who_name in NEWS_MEDIA:
                role = "source m??dia"
            
            # --- SEO & MARKETING ---
            elif who_name in SEO_MARKETING:
                if any(x in who_name for x in ["Ahrefs", "SEMrush", "Moz", "Screaming Frog", "Yoast", "Rank Math", "Sitebulb", "OnCrawl", "Botify"]):
                    role = "outil SEO"
                elif any(x in who_name for x in ["Search Engine", "Backlinko", "Abondance", "Neil Patel", "Brian Dean", "Rand Fishkin", "Olivier Andrieu"]):
                    role = "expert SEO"
                elif any(x in who_name for x in ["Google Ads", "Meta Ads", "Facebook Ads", "LinkedIn Ads", "TikTok Ads"]):
                    role = "plateforme publicitaire"
                else:
                    role = "acteur SEO"
            
            # --- IA & MACHINE LEARNING ---
            elif who_name in AI_ENTITIES:
                if any(x in who_name for x in ["GPT", "Claude", "Gemini", "LLaMA", "Llama", "Mistral", "Mixtral", "Grok", "Qwen", "Yi", "DeepSeek", "Bard", "PaLM", "LaMDA", "Chinchilla"]):
                    role = "mod??le IA"
                elif any(x in who_name for x in ["OpenAI", "Anthropic", "DeepMind", "Hugging Face", "Cohere", "AI21 Labs", "Inflection AI", "Mistral AI", "Aleph Alpha"]):
                    role = "entreprise IA"
                elif any(x in who_name for x in ["DALL-E", "Stable Diffusion", "Midjourney", "Imagen", "Firefly", "Sora", "Gen-2", "Gen-3", "Pika"]):
                    role = "g??n??rateur image/vid??o"
                elif any(x in who_name for x in ["Whisper", "ElevenLabs", "Murf AI", "Descript"]):
                    role = "g??n??rateur audio"
                elif any(x in who_name for x in ["GitHub Copilot", "Copilot", "Cursor", "Replit AI", "Tabnine", "Codeium", "CodeWhisperer"]):
                    role = "assistant code IA"
                elif any(x in who_name for x in ["ChatGPT", "NotebookLM", "Perplexity", "You.com", "Phind"]):
                    role = "assistant IA"
                else:
                    role = "produit IA"
            
            # --- CYBERS??CURIT?? ---
            elif who_name in CYBER_ENTITIES:
                if "bot" in who_lower or "crawler" in who_lower or "spider" in who_lower:
                    role = "crawler"
                elif any(x in who_name for x in ["ANSSI", "CNIL", "CERT", "CERT-FR", "CISA", "NSA", "FBI Cyber", "ENISA", "NCSC"]):
                    role = "organisme cyber"
                elif any(x in who_name for x in ["CrowdStrike", "SentinelOne", "Palo Alto", "Fortinet", "Check Point", "Cisco", "Juniper"]):
                    role = "??diteur s??curit??"
                elif any(x in who_name for x in ["Falcon", "Singularity", "Cortex XDR", "Defender", "Carbon Black"]):
                    role = "solution EDR/XDR"
                elif any(x in who_name for x in ["Splunk", "Elastic Security", "QRadar", "ArcSight", "LogRhythm"]):
                    role = "solution SIEM"
                elif any(x in who_name for x in ["Metasploit", "Burp Suite", "Nmap", "Nessus", "Acunetix", "OWASP ZAP"]):
                    role = "outil pentest"
                elif any(x in who_name for x in ["Mandiant", "Recorded Future", "ThreatConnect", "Anomali", "VirusTotal"]):
                    role = "threat intelligence"
                elif any(x in who_name for x in ["MITRE ATT&CK", "ATT&CK", "OWASP", "NIST", "ISO 27001", "Zero Trust"]):
                    role = "framework/standard"
                elif any(x in who_name for x in ["CVE", "Log4Shell", "Heartbleed", "EternalBlue", "Spectre", "Meltdown"]):
                    role = "vuln??rabilit??"
                else:
                    role = "acteur cybers??curit??"
            
            # --- TECH & CLOUD ---
            elif who_name in TECH_CLOUD:
                if any(x in who_name for x in ["AWS", "Amazon Web Services", "Azure", "Microsoft Azure", "GCP", "Google Cloud"]):
                    role = "plateforme cloud"
                elif any(x in who_name for x in ["Heroku", "Vercel", "Netlify", "Railway", "Render", "Fly.io"]):
                    role = "plateforme PaaS"
                elif any(x in who_name for x in ["Cloudflare", "Fastly", "Akamai", "CloudFront"]):
                    role = "service CDN"
                elif any(x in who_name for x in ["Google", "Microsoft", "Apple", "Meta", "Amazon", "Alphabet"]):
                    role = "big tech"
                elif any(x in who_name for x in ["Word", "Excel", "PowerPoint", "Outlook", "OneNote", "Teams", "OneDrive", "SharePoint"]):
                    role = "produit"
                elif any(x in who_name for x in ["Salesforce", "HubSpot", "Zendesk", "ServiceNow", "Workday"]):
                    role = "solution SaaS"
                elif any(x in who_name for x in ["Slack", "Discord", "Zoom", "Webex"]):
                    role = "outil communication"
                elif any(x in who_name for x in ["GitHub", "GitLab", "Bitbucket"]):
                    role = "plateforme dev"
                elif any(x in who_name for x in ["Docker", "Kubernetes", "K8s", "Terraform", "Ansible"]):
                    role = "outil DevOps"
                elif any(x in who_name for x in ["PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch"]):
                    role = "base de donn??es"
                elif any(x in who_name for x in ["React", "Vue", "Angular", "Next.js", "Django", "Flask", "Express"]):
                    role = "framework"
                else:
                    role = "entreprise tech"
            
            # --- M??DICAL & SANT?? ---
            elif who_name in MEDICAL_ENTITIES:
                if any(x in who_name for x in ["OMS", "WHO", "World Health Organization", "FDA", "EMA", "ANSM", "HAS", "CDC", "NIH"]):
                    role = "organisme sant??"
                elif any(x in who_name for x in ["Pfizer", "Moderna", "Sanofi", "Roche", "Novartis", "GSK", "Merck", "AstraZeneca", "Johnson & Johnson"]):
                    role = "laboratoire pharma"
                elif any(x in who_name for x in ["BioNTech", "Genentech", "Vertex", "Illumina", "Biogen", "Regeneron"]):
                    role = "biotech"
                elif any(x in who_name for x in ["CHU", "AP-HP", "Institut Pasteur", "INSERM", "Hospices Civils"]):
                    role = "??tablissement sant??"
                elif any(x in who_name for x in ["Doctolib", "Qare", "Maiia", "Livi", "Teladoc"]):
                    role = "plateforme e-sant??"
                elif any(x in who_name for x in ["Medtronic", "Abbott", "Boston Scientific", "Philips Healthcare", "Siemens Healthineers"]):
                    role = "medtech"
                elif any(x in who_name for x in ["Comirnaty", "Spikevax", "Vaxzevria", "Gardasil", "Prevenar"]):
                    role = "vaccin"
                elif any(x in who_name for x in ["Doliprane", "Ibuprof??ne", "Amoxicilline", "Levothyrox", "Ozempic"]):
                    role = "m??dicament"
                elif any(x in who_name for x in ["COVID-19", "SARS-CoV-2", "VIH", "Alzheimer", "Parkinson", "Diab??te"]):
                    role = "maladie/condition"
                else:
                    role = "acteur sant??"
            
            # --- FORMATION & ??DUCATION ---
            elif who_name in EDUCATION_ENTITIES:
                if any(x in who_name for x in ["Coursera", "Udemy", "edX", "OpenClassrooms", "Udacity", "Pluralsight", "DataCamp"]):
                    role = "plateforme formation"
                elif any(x in who_name for x in ["CNED", "FUN MOOC", "Khan Academy", "France Universit?? Num??rique"]):
                    role = "MOOC"
                elif any(x in who_name for x in ["Duolingo", "Babbel", "Rosetta Stone"]):
                    role = "apprentissage langues"
                elif any(x in who_name for x in ["HEC", "ESSEC", "ESCP", "EMLYON", "Harvard", "MIT", "Stanford", "Wharton"]):
                    role = "??cole/universit??"
                elif any(x in who_name for x in ["Polytechnique", "Centrale", "Mines", "Ponts", "INSA", "ENS"]):
                    role = "grande ??cole"
                elif any(x in who_name for x in ["Le Wagon", "Ironhack", "Wild Code School", "Simplon", "42", "Holberton"]):
                    role = "bootcamp"
                elif any(x in who_name for x in ["CISSP", "CEH", "OSCP", "CompTIA", "CCNA", "AWS Certified", "Azure Certified"]):
                    role = "certification"
                elif any(x in who_name for x in ["CPF", "Compte Personnel de Formation", "Qualiopi", "RNCP", "OPCO"]):
                    role = "dispositif formation"
                else:
                    role = "acteur formation"
            
            # --- FINANCE & CRYPTO ---
            elif who_name in FINANCE_CRYPTO:
                if any(x in who_name for x in ["BNP Paribas", "Cr??dit Agricole", "Soci??t?? G??n??rale", "JPMorgan", "Goldman Sachs", "HSBC"]):
                    role = "banque"
                elif any(x in who_name for x in ["Revolut", "N26", "PayPal", "Stripe", "Square", "Klarna", "Wise"]):
                    role = "fintech"
                elif any(x in who_name for x in ["Binance", "Coinbase", "Kraken", "Crypto.com", "FTX"]):
                    role = "exchange crypto"
                elif any(x in who_name for x in ["Bitcoin", "BTC", "Ethereum", "ETH", "Binance Coin", "BNB", "Solana", "Cardano"]):
                    role = "cryptomonnaie"
                elif any(x in who_name for x in ["Tether", "USDT", "USD Coin", "USDC", "Dai"]):
                    role = "stablecoin"
                elif any(x in who_name for x in ["OpenSea", "Rarible", "Magic Eden"]):
                    role = "marketplace NFT"
                else:
                    role = "acteur finance"
            
            # --- R??GULATEURS ---
            elif who_name in REGULATORS:
                if any(x in who_name for x in ["Commission Europ??enne", "Parlement Europ??en", "Conseil de l'UE", "CJUE"]):
                    role = "institution UE"
                elif any(x in who_name for x in ["CNIL", "ANSSI", "ARCEP", "Arcom", "AMF", "ACPR"]):
                    role = "r??gulateur FR"
                elif any(x in who_name for x in ["FTC", "SEC", "FCC", "FDA"]):
                    role = "r??gulateur US"
                elif any(x in who_name for x in ["ICO", "FCA", "Ofcom", "CMA"]):
                    role = "r??gulateur UK"
                else:
                    role = "r??gulateur"
            
            # --- PLATEFORMES VIRTUELLES ---
            elif who_name in VIRTUAL_PLACES:
                if any(x in who_name for x in ["App Store", "Google Play", "Microsoft Store"]):
                    role = "app store"
                elif any(x in who_name for x in ["GitHub", "GitLab", "Stack Overflow"]):
                    role = "plateforme dev"
                elif any(x in who_name for x in ["Steam", "Epic Games", "GOG", "Xbox Live", "PlayStation Network"]):
                    role = "plateforme gaming"
                else:
                    role = "plateforme"

            # ========== ??? PRIORIT?? 1.5 : CAT??GORIE SIMILARITY (NOUVEAU) ==========
            
            if not role and matching_ent:
                category = matching_ent.get("category", "")
                category_roles = {
                    "ai_product": "mod??le IA",
                    "ai_company": "entreprise IA",
                    "cyber_tool": "outil cyber",
                    "cyber_org": "organisme cyber",
                    "pharma": "laboratoire pharma",
                    "health_org": "organisme sant??",
                    "edu_platform": "plateforme formation",
                    "edu_institution": "??cole/universit??",
                    "seo_tool": "outil SEO",
                    "seo_expert": "expert SEO",
                    "tech_product": "produit",
                    "big_tech": "big tech"
                }
                if category in category_roles:
                    role = category_roles[category]
                    print(f"[ROLE SIMILARITY] {who_name} ??? {role} (via {category})")

            # ========== PRIORIT?? 2 : PATTERNS CONTEXTUELS ==========

            if not role:
                # Pattern auteur (ex: "John Doe / 12 janvier 2024")
                if re.search(r'\b' + re.escape(who_lower) + r'\s*/\s*\d{1,2}\s+\w+\s+\d{4}', text_lower):
                    role = "auteur"
                elif re.search(r'\b' + re.escape(who_lower) + r'\s*/\s*\d{1,2}[-/]\d{1,2}[-/]\d{2,4}', text_lower):
                    role = "auteur"
                
                # Pattern "par X" / "de X"
                elif re.search(r'\b(?:par|de|??crit par|r??dig?? par|publi?? par)\s+' + re.escape(who_lower), text_lower):
                    role = "auteur"
                
                # Dirigeants
                elif re.search(r'(?:pdg|ceo|directeur|pr??sident|fondateur|co-fondateur)[\s\w]{0,20}' + re.escape(who_lower), text_lower):
                    role = "dirigeant"
                
                # Experts
                elif re.search(r'(?:consultant|expert|sp??cialiste)[\s\w]{0,20}' + re.escape(who_lower), text_lower):
                    role = "expert"
                
                # Entrepreneurs
                elif re.search(r'(?:entrepreneur|cr??ateur|startup)[\s\w]{0,20}' + re.escape(who_lower), text_lower):
                    role = "entrepreneur"
                
                # Chercheurs
                elif re.search(r'(?:analyste|chercheur|scientifique|professeur|docteur|dr\.)[\s\w]{0,20}' + re.escape(who_lower), text_lower):
                    role = "chercheur"
                
                # D??veloppeurs
                elif re.search(r'(?:d??veloppeur|ing??nieur|dev|programmeur|coder)[\s\w]{0,20}' + re.escape(who_lower), text_lower):
                    role = "d??veloppeur"
                
                # M??decins
                elif re.search(r'(?:m??decin|docteur|dr\.|chirurgien|praticien)[\s\w]{0,20}' + re.escape(who_lower), text_lower):
                    role = "m??decin"
                
                # Enseignants
                elif re.search(r'(?:professeur|enseignant|formateur|instructeur)[\s\w]{0,20}' + re.escape(who_lower), text_lower):
                    role = "enseignant"

            # R??le par d??faut si rien trouv??
            roles[who_name] = role if role else "acteur"

        return [roles[w] for w in who_list]

    except Exception as e:
        print(f"[6W] Error in _fw_roles_from_dep: {e}")
        import traceback
        traceback.print_exc()
        return ["acteur" for _ in who_list]

def _fw_why_all(text: str):
    """
    ???? FIX P2 : WHY enrichi avec patterns objectifs
    
    Extrait les raisons causales + NOUVEAUX patterns pour objectifs
    """
    try:
        markers = [
            # Patterns causaux directs
            r"\b(parce que|car|puisque|afin de|dans le but de|de sorte que|de fa??on ??)\b",
            r"\b(en raison de|?? cause de|gr??ce ??|du fait de)\b",
            
            # ???? FIX P2 : Patterns objectifs
            r"\bpour\s+(?:automatiser|optimiser|am??liorer|r??duire|augmenter|faciliter|permettre|assurer|garantir|s??curiser)\s+[\w\s\-']{5,50}",
            
            # Patterns indirects
            r"\bdans le cadre (?:de|des|d')\s+[\w\s\-']{5,50}",
            r"\bc'est-??-dire\s+[\w\s\-']{5,50}",
            r"\b(?:d??clench??|d??clench??e|d??clench??es|activ??|activ??e|activ??es|initi??|initi??e|initi??es|lanc??|lanc??e|lanc??es)(?:es?)?\s+par\s+[\w\s\-']{5,50}",
            r"\b(?:destin??|destin??e|destin??s|destin??es|con??u|con??ue|con??us|con??ues|pr??vu|pr??vue|pr??vus|pr??vues)(?:es?)?\s+(?:pour|??)\s+[\w\s\-']{5,50}",
            r"\bafin que\s+[\w\s\-']{5,50}",
            r"\bde mani??re ??\s+[\w\s\-']{5,50}",
            r"\bce qui permet (?:de|d')\s+[\w\s\-']{5,50}",
        ]

        all_reasons = []
        pattern = "|".join(markers)

        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            start = m.start()

            remaining = text[start:]
            end_match = re.search(r'[.!?]', remaining)
            if end_match:
                end = start + end_match.start()
            else:
                end = start + 120

            frag = re.sub(r"\s+", " ", text[start:end]).strip(" ,.;:")

            # FILTRES ANTI-POLLUTION
            if not (30 <= len(frag) <= 150):
                continue

            navigation_starts = [
                "Mon abonnement", "L'application Microsoft", "S'applique ??",
                "Besoin d'aide", "Vous voulez", "Explorez", "En savoir plus",
                "Cliquez ici", "Pour plus d'informations"
            ]
            has_navigation = any(frag.startswith(nav) for nav in navigation_starts)
            if has_navigation:
                continue

            temporal_markers = ["il y a", "depuis", "en 202", "hier", "demain", "aujourd'hui"]
            has_temporal = any(marker in frag.lower() for marker in temporal_markers)
            if has_temporal:
                continue

            has_content = bool(re.search(
                r'\b(?:augment|diminu|am??liorer|r??duire|??viter|permettre|assurer|garantir|prot??ger|'
                r'former|soigner|refl??ter|aligner|int??grer|r??cup??r|d??clencher|action|utilisateur|'
                r'v??rifier|contr??ler|g??rer|traiter|analyser|fetcher|trigger|installer|acheter|utiliser|'
                r'automatiser|optimiser|faciliter|s??curiser)\w*\b',
                frag, re.IGNORECASE
            ))

            if (has_content or len(frag) > 50) and frag not in all_reasons:
                all_reasons.append(frag)

        return all_reasons[:5]

    except Exception as e:
        print(f"[6W] Error in _fw_why_all: {e}")
        return []


def _fw_how_all(text: str):
    """Extrait les m??thodes, moyens, processus (HOW)"""
    try:
        how_markers = [
            r"\b??\s+l[''']aide\s+(?:de|d['''])\s*[\w\s\-']{2,40}",
            r"\b(?:en utilisant|gr??ce ??|via|au moyen de|par le biais de)\s+[\w\s\-']{3,40}",
            r"\bavec\s+(?:Microsoft\s+)?(?:Teams|Word|Excel|PowerPoint|Outlook|OneDrive|SharePoint|Exchange)",
            r"\b(m??thode|technique|d??marche|approche|strat??gie|proc??dure|solution)\s+(?:de\s+)?[\w\s\-']{3,40}",
            r"\ben (\w+ant)\s+[\w\s\-']{3,40}",
            r"\b(?:est|sont|sera|seront|??tait|??taient)\s+(?:utilis??|configur??|d??ploy??|activ??|install??|int??gr??|param??tr??|g??r??|mis en place|mis en ??uvre)(?:e|s|es)?\s+(?:par|via|avec|?? l'aide (?:de|d'))\s+[\w\s\-']{3,40}",
            r"\bpermet(?:tent)?\s+de\s+[\w\s\-']{5,40}",
            r"\bpermettant\s+de\s+[\w\s\-']{5,40}",
            r"\b(en (?:cr??ant|utilisant|int??grant|configurant|installant|d??ployant|param??trant))\s+[\w\s\-']{3,40}",
            r"\bdans\s+(?:Microsoft\s+)?(?:Teams|Word|Excel|PowerPoint|Outlook|OneDrive|SharePoint)",
            r"\bsur\s+(?:Windows|macOS|Linux|Android|iOS|Azure|AWS|Google Cloud)\b",
            r"\b(comment|de quelle (?:mani??re|fa??on))\s+[\w\s\-']{5,50}",
            r"\b(??tape|phase|stade)\s+(?:\d+\s*:?\s*)?[\w\s\-']{5,40}",
            r"\b(formule|recette|protocole|mode d'emploi)\s+(?:de\s+)?[\w\s\-']{3,40}",
            r"\bpar\s+(?:le\s+biais\s+de|l'interm??diaire\s+de|l'utilisation\s+de)\s+[\w\s\-']{3,40}",
        ]

        all_how = []
        combined_pattern = "|".join(how_markers)

        matches_found = list(re.finditer(combined_pattern, text, flags=re.IGNORECASE))

        for match in matches_found:
            start = match.start()
            end = match.end()

            remaining = text[end:]
            end_sentence = re.search(r'[.!?]', remaining)
            if end_sentence:
                end = end + end_sentence.start()
            else:
                end = min(end + 80, len(text))

            frag = re.sub(r"\s+", " ", text[start:end]).strip(" ,.;:")

            if not (15 <= len(frag) <= 150):
                continue

            navigation_keywords = [
                "Besoin d'aide", "Vous voulez", "Explorez", "En savoir plus",
                "Cliquez ici", "S'applique ??", "Retour ??", "Pour plus d'informations",
                "Voir", "Consulter", "D??couvrez comment",
                "T??l??chargez", "Rejoignez", "Apprendre encore plus"
            ]
            if any(nav in frag for nav in navigation_keywords):
                continue

            has_action = bool(re.search(
                r'\b(?:utiliser|cr??er|configurer|installer|d??ployer|int??grer|param??trer|'
                r'mettre en place|mettre en ??uvre|activer|d??velopper|impl??menter|automatiser|'
                r'g??rer|analyser|optimiser|s??curiser|tester|valider|ajouter|modifier|'
                r'r??cup??rer|d??clencher|traiter|g??n??rer|ex??cuter|baptiser|nommer|'
                r'connecter|communiquer|partager|stocker|synchroniser)\w*\b',
                frag, re.IGNORECASE
            ))

            temporal_markers = ["il y a", "depuis", "hier", "demain", "en 202"]
            has_temporal = any(marker in frag.lower() for marker in temporal_markers)

            significant_words = [w for w in frag.split() if len(w) > 4]
            has_substance = len(significant_words) >= 2

            if not has_temporal and (has_action or has_substance) and frag not in all_how:
                all_how.append(frag)

        return all_how[:5]

    except Exception as e:
        print(f"[6W] Error in _fw_how_all: {e}")
        return []


def _fw_confidence(who, what, where, when, why, how):
    """Calcul de confiance pour 6W"""
    s = 0.35 if who else 0.0
    s += 0.25 if what else 0.0
    s += 0.12 if where else 0.0
    s += 0.08 if when else 0.0
    s += 0.10 if why else 0.0
    s += 0.10 if how else 0.0
    return round(min(1.0, s), 2)


def detect_product_versions_post_extraction(text: str, existing_entities: List[Dict]) -> List[Dict]:
    """
    ???? FIX R??GRESSION : D??tecte produits avec versions APR??S spaCy
    
    Au lieu de prot??ger AVANT (casse tokenisation), on d??tecte APR??S avec regex.
    
    Exemple :
    - Texte : "Qwen 2.5 Pro est performant"
    - spaCy d??tecte : "Qwen" (sans version)
    - Cette fonction : d??tecte "Qwen 2.5 Pro" et REMPLACE "Qwen"
    """
    try:
        # Patterns pour mod??les avec versions
        version_patterns = [
            # Mod??les IA : Nom + chiffres + suffixe optionnel
            r'\b(Qwen|GPT|Claude|Llama|LLaMA|Mistral|Mixtral|Gemini|Grok|Yi|DeepSeek|Bard|PaLM)\s+([\d\.]+)\s*(Pro|Turbo|Ultra|Plus|Max|Mini|Sonnet|Opus|Haiku|Flash|Nano)?\b',
            # Produits Microsoft/Apple : Nom + ann??e/version
            r'\b(Office|Windows|macOS|iOS|Android)\s+([\d]+)\b',
        ]
        
        detected = []
        
        for pattern in version_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                full_name = match.group().strip()
                base_name = match.group(1)
                
                # V??rifier si d??j?? pr??sent dans existing_entities
                already_exists = any(
                    ent["text"].lower() == full_name.lower() or
                    full_name.lower() in ent["text"].lower()
                    for ent in existing_entities
                )
                
                if not already_exists:
                    # Chercher si on a le base_name seul (ex: "Qwen")
                    base_entity = next(
                        (ent for ent in existing_entities if ent["text"].lower() == base_name.lower()),
                        None
                    )
                    
                    if base_entity:
                        # REMPLACER le base par la version compl??te
                        base_entity["text"] = full_name
                        print(f"[VERSION POST] {base_name} ??? {full_name}")
                    else:
                        # AJOUTER comme nouvelle entit??
                        detected.append({
                            "text": full_name,
                            "label": "PRODUCT",
                            "source": "version_pattern"
                        })
                        print(f"[VERSION POST] Ajout {full_name}")
        
        return detected
    
    except Exception as e:
        print(f"[VERSION POST] Error: {e}")
        return []
    
# ============= ??? PHASE 3 : ENTITY SCORING SYSTEM =============

def calculate_entity_confidence_score(entity: Dict, text: str, doc: Doc) -> float:
    """
    ??? PHASE 3 + FIX P2 : Score de confiance DIFF??RENCI??
    
    Crit??res ajust??s :
    1. Source (30% - diff??renci?? similarity/version_pattern)
    2. Longueur (20% - favorise noms complets 15-30 chars)
    3. Fr??quence (15%)
    4. Position (20% - diff??renci?? par tranche de 5%)
    5. Capitalisation (10%)
    6. Cat??gorie similarity (5% bonus)
    """
    try:
        base_score = 0.5
        entity_text = entity["text"]
        source = entity.get("source", "")
        
        # 1. Score par source (30%)
        source_scores = {
            "whitelist": 0.30,
            "pattern_explicit": 0.28,
            "similarity": 0.26,
            "version_pattern": 0.24,
            "spacy": 0.20,
            "camembert": 0.15,
            "pattern": 0.10
        }
        base_score += source_scores.get(source, 0.05)
        
        # 2. Score par longueur (20%)
        length = len(entity_text)
        if 15 <= length <= 30:
            base_score += 0.20
        elif 10 <= length < 15:
            base_score += 0.15
        elif 5 <= length < 10:
            base_score += 0.10
        elif length > 30:
            base_score += 0.08
        else:
            base_score += 0.05
        
        # 3. Score par fr??quence (15%)
        text_lower = text.lower()
        entity_lower = entity_text.lower()
        frequency = text_lower.count(entity_lower)
        
        if frequency >= 5:
            base_score += 0.15
        elif frequency >= 3:
            base_score += 0.12
        elif frequency >= 2:
            base_score += 0.08
        else:
            base_score += 0.05
        
        # 4. Score par position (20%)
        first_occurrence = text_lower.find(entity_lower)
        text_length = len(text)
        
        if first_occurrence >= 0:
            position_ratio = first_occurrence / text_length
            if position_ratio < 0.05:
                base_score += 0.20
            elif position_ratio < 0.15:
                base_score += 0.15
            elif position_ratio < 0.30:
                base_score += 0.10
            elif position_ratio < 0.50:
                base_score += 0.05
        
        # 5. Score par capitalisation (10%)
        if entity_text and entity_text[0].isupper():
            words = entity_text.split()
            capitalized_words = sum(1 for w in words if w and w[0].isupper())
            cap_ratio = capitalized_words / len(words) if words else 0
            
            if cap_ratio >= 0.8:
                base_score += 0.10
            elif cap_ratio >= 0.5:
                base_score += 0.05
        
        # 6. Bonus cat??gorie similarity (5%)
        if entity.get("category"):
            base_score += 0.05
        
        final_score = min(1.0, max(0.0, base_score))
        return round(final_score, 3)
    
    except Exception as e:
        print(f"[SCORING] Error for {entity.get('text', 'unknown')}: {e}")
        return 0.5


def calculate_contextual_relevance(entity: Dict, text: str, query: Optional[str] = None) -> float:
    """
    ??? PHASE 3 - Calcule la pertinence contextuelle d'une entit?? (0-1)
    
    Crit??res :
    1. Proximit?? avec requ??te (si fournie)
    2. Cooccurrences avec autres entit??s importantes
    3. Densit?? s??mantique (mots importants autour)
    
    Exemples :
    - Query "Microsoft Copilot", entit?? "Microsoft" ??? 0.95
    - Query "Microsoft Copilot", entit?? "Qwen" ??? 0.70
    - Pas de query, entit?? fr??quente avec cooccurrences ??? 0.75
    """
    try:
        relevance_score = 0.5
        entity_text = entity["text"]
        entity_lower = entity_text.lower()
        text_lower = text.lower()
        
        # 1. Proximit?? avec requ??te (40% du score si query existe)
        if query:
            query_lower = query.lower()
            query_words = set(query_lower.split())
            entity_words = set(entity_lower.split())
            
            # Overlap exact
            overlap = query_words.intersection(entity_words)
            if overlap:
                overlap_ratio = len(overlap) / max(len(query_words), 1)
                relevance_score += 0.40 * overlap_ratio
            
            # Proximit?? dans le texte (entit?? proche de la requ??te)
            if query_lower in text_lower and entity_lower in text_lower:
                query_pos = text_lower.find(query_lower)
                entity_pos = text_lower.find(entity_lower)
                distance = abs(query_pos - entity_pos)
                
                # Plus proche = plus pertinent
                if distance < 50:  # Moins de 50 chars
                    relevance_score += 0.20
                elif distance < 200:
                    relevance_score += 0.10
        
        # 2. Cooccurrences avec entit??s importantes (30% du score)
        # Chercher si l'entit?? appara??t souvent avec d'autres entit??s connues
        important_entities = ALL_KNOWN_ENTITIES
        cooccurrence_count = 0
        
        for other_entity in list(important_entities)[:100]:  # Limiter pour perf
            if other_entity.lower() != entity_lower and other_entity.lower() in text_lower:
                # Chercher si apparaissent dans m??me phrase
                sentences = text.split('.')
                for sentence in sentences:
                    if entity_lower in sentence.lower() and other_entity.lower() in sentence.lower():
                        cooccurrence_count += 1
                        break
        
        if cooccurrence_count >= 3:
            relevance_score += 0.30
        elif cooccurrence_count >= 1:
            relevance_score += 0.15
        
        # 3. Densit?? s??mantique locale (30% du score)
        # Chercher contexte autour de l'entit??
        entity_positions = [m.start() for m in re.finditer(re.escape(entity_lower), text_lower)]
        
        if entity_positions:
            context_scores = []
            for pos in entity_positions[:3]:  # Max 3 occurrences
                # Contexte = 100 chars avant + 100 chars apr??s
                context_start = max(0, pos - 100)
                context_end = min(len(text), pos + len(entity_text) + 100)
                context = text[context_start:context_end].lower()
                
                # Compter mots "importants" dans contexte
                important_words = [
                    "d??veloppe", "lance", "annonce", "cr??e", "propose", "utilise",
                    "offre", "transforme", "am??liore", "permet", "assure",
                    "nouveau", "innovant", "r??cent", "leader", "principal"
                ]
                important_word_count = sum(1 for word in important_words if word in context)
                
                context_scores.append(important_word_count)
            
            avg_context_score = sum(context_scores) / len(context_scores)
            if avg_context_score >= 2:
                relevance_score += 0.30
            elif avg_context_score >= 1:
                relevance_score += 0.15
        
        # Normaliser
        final_relevance = min(1.0, max(0.0, relevance_score))
        
        return round(final_relevance, 3)
    
    except Exception as e:
        print(f"[RELEVANCE] Error for {entity.get('text', 'unknown')}: {e}")
        return 0.5

# ============= ??? PHASE 3 : SMART MERGING =============

def smart_merge_related_entities(entities: List[Dict], text: str) -> List[Dict]:
    """
    ??? PHASE 3 - Fusion intelligente d'entit??s apparent??es
    
    Fusionne :
    - Variantes : "Microsoft" + "Microsoft Corporation" ??? "Microsoft"
    - Abr??viations : "OMS" + "Organisation Mondiale de la Sant??" ??? garde les 2 avec lien
    - Synonymes : "Copilot" + "Microsoft Copilot" ??? "Microsoft Copilot"
    
    Contrairement ?? d??duplication (supprime), smart merge garde mais enrichit metadata
    """
    try:
        if not entities:
            return []
        
        # Grouper entit??s potentiellement li??es
        entity_groups = []
        processed = set()
        
        for i, ent1 in enumerate(entities):
            if i in processed:
                continue
                
            group = [ent1]
            text1 = ent1["text"].lower()
            
            for j, ent2 in enumerate(entities[i+1:], i+1):
                if j in processed:
                    continue
                    
                text2 = ent2["text"].lower()
                
                # Crit??res de fusion
                is_related = False
                relation_type = None
                
                # 1. L'un contient l'autre (ex: "Microsoft" dans "Microsoft Corporation")
                if text1 in text2:
                    is_related = True
                    relation_type = "substring"
                elif text2 in text1:
                    is_related = True
                    relation_type = "substring"
                
                # 2. M??me initiales (ex: "OMS" et "Organisation Mondiale Sant??")
                elif len(text1) <= 5 and text1.isupper():
                    initials = "".join([w[0] for w in text2.split() if w])
                    if initials.upper() == text1:
                        is_related = True
                        relation_type = "acronym"
                
                # 3. Similarit?? Levenshtein > 80% (typos, variantes)
                elif len(text1) > 5 and len(text2) > 5:
                    # Distance de Levenshtein simple
                    max_len = max(len(text1), len(text2))
                    # Approximation : compter chars diff??rents
                    common_chars = sum(1 for c in text1 if c in text2)
                    similarity = common_chars / max_len
                    
                    if similarity > 0.80:
                        is_related = True
                        relation_type = "similar"
                
                if is_related:
                    group.append(ent2)
                    processed.add(j)
                    
                    # Ajouter metadata de relation
                    if "related_to" not in ent1:
                        ent1["related_to"] = []
                    ent1["related_to"].append({
                        "entity": ent2["text"],
                        "relation": relation_type
                    })
            
            entity_groups.append(group)
            processed.add(i)
        
        # Pour chaque groupe, garder la meilleure entit?? + enrichir
        merged = []
        for group in entity_groups:
            if len(group) == 1:
                merged.append(group[0])
            else:
                # Trier par score (si existe) puis longueur
                best = max(group, key=lambda x: (
                    x.get("confidence_score", 0.5),
                    len(x["text"])
                ))
                
                # Enrichir avec variantes
                best["variants"] = [e["text"] for e in group if e["text"] != best["text"]]
                
                merged.append(best)
                print(f"[SMART MERGE] {', '.join([e['text'] for e in group])} ??? {best['text']}")
        
        return merged
    
    except Exception as e:
        print(f"[SMART MERGE] Error: {e}")
        return entities
    

# ============= ??? PHASE 3 : QUALITY FILTERS =============

def apply_quality_filters(entities: List[Dict], text: str, min_confidence: float = 0.3) -> List[Dict]:
    """
    ??? PHASE 3 - Filtres qualit?? adaptatifs
    
    Supprime :
    - Entit??s avec score trop faible
    - Fragments de navigation/UI persistants
    - Entit??s g??n??riques sans contexte
    - Doublons s??mantiques
    
    Conserve :
    - Toutes les entit??s whitelist/similarity (haute confiance)
    - Entit??s avec cooccurrences importantes
    """
    try:
        filtered = []
        
        # Patterns de pollution r??siduelle
        pollution_patterns = [
            r'^(?:cliquer|voir|consulter|t??l??charger|partager)$',
            r'^(?:page|site|lien|menu|bouton)$',
            r'^(?:suivant|pr??c??dent|retour|accueil)$',
            r'^\d+$',  # Chiffres seuls
            r'^[A-Z]{1,2}$',  # 1-2 lettres seules
        ]
        
        for ent in entities:
            text_clean = ent["text"].strip()
            
            # Filtres de base
            if len(text_clean) < 2:
                continue
            
            # Pollution
            is_pollution = any(re.match(p, text_clean, re.I) for p in pollution_patterns)
            if is_pollution:
                print(f"[QUALITY FILTER] Pollution removed: {text_clean}")
                continue
            
            # Score minimum
            confidence = ent.get("confidence_score", 0.5)
            if confidence < min_confidence:
                # Exception pour sources prioritaires
                if ent.get("source") not in ("whitelist", "similarity", "pattern_explicit"):
                    print(f"[QUALITY FILTER] Low confidence removed: {text_clean} (score: {confidence})")
                    continue
            
            # Entit??s g??n??riques sans contexte
            generic_terms = ["entreprise", "soci??t??", "organisation", "groupe", "compagnie"]
            if text_clean.lower() in generic_terms:
                # Garder seulement si score de pertinence ??lev??
                relevance = ent.get("relevance_score", 0.5)
                if relevance < 0.7:
                    print(f"[QUALITY FILTER] Generic term removed: {text_clean}")
                    continue
            
            filtered.append(ent)
        
        print(f"[QUALITY FILTER] {len(entities)} ??? {len(filtered)} entit??s")
        return filtered
    
    except Exception as e:
        print(f"[QUALITY FILTER] Error: {e}")
        return entities


def calculate_entity_metadata(entity: Dict, text: str, doc: Doc) -> Dict:
    """
    ??? PHASE 3 - Enrichissement metadata
    
    Ajoute :
    - first_position : Position premi??re occurrence (0-1)
    - frequency : Nombre d'occurrences
    - avg_context_sentiment : Sentiment moyen du contexte (positif/n??gatif/neutre)
    - cooccurrent_entities : Entit??s qui apparaissent souvent avec
    """
    try:
        entity_text = entity["text"]
        entity_lower = entity_text.lower()
        text_lower = text.lower()
        
        metadata = {}
        
        # 1. Position premi??re occurrence
        first_pos = text_lower.find(entity_lower)
        if first_pos >= 0:
            metadata["first_position"] = round(first_pos / len(text), 3)
        else:
            metadata["first_position"] = 1.0
        
        # 2. Fr??quence
        metadata["frequency"] = text_lower.count(entity_lower)
        
        # 3. Positions de toutes les occurrences
        positions = [m.start() for m in re.finditer(re.escape(entity_lower), text_lower)]
        metadata["all_positions"] = positions[:5]  # Max 5 pour ??viter surcharge
        
        # 4. Contexte sentiment (simple)
        positive_words = ["bon", "excellent", "innovant", "leader", "meilleur", "efficace", "performant"]
        negative_words = ["mauvais", "probl??me", "??chec", "faible", "lent", "d??faut"]
        
        contexts = []
        for pos in positions[:3]:
            context_start = max(0, pos - 50)
            context_end = min(len(text), pos + len(entity_text) + 50)
            context = text[context_start:context_end].lower()
            
            pos_count = sum(1 for w in positive_words if w in context)
            neg_count = sum(1 for w in negative_words if w in context)
            
            if pos_count > neg_count:
                contexts.append("positive")
            elif neg_count > pos_count:
                contexts.append("negative")
            else:
                contexts.append("neutral")
        
        if contexts:
            metadata["avg_sentiment"] = max(set(contexts), key=contexts.count)
        else:
            metadata["avg_sentiment"] = "neutral"
        
        return metadata
    
    except Exception as e:
        print(f"[METADATA] Error for {entity.get('text', 'unknown')}: {e}")
        return {}


def extract_5w_from_text(text: str, query: Optional[str] = None) -> dict:
    """
    ???? EXTRAIT LES 6W - VERSION FINALE PHASE 1 + 2 + 3
    
    ??? PHASE 3 AJOUT??E :
    - Entity scoring (confidence + relevance)
    - Smart merging
    - Quality filters
    - Metadata enrichment
    """
    try:
        full_text = normalize_text(text)
        full_text = resolve_simple_coreferences(full_text)

        text_length = len(full_text)
        is_long = text_length > 2000

        # WHAT
        if text_length > 500:
            intro_text = first_n_words(full_text, 300)
            doc_intro = nlp(intro_text)
            what = _fw_head_verb_and_object(doc_intro, intro_text)
        else:
            doc_intro = nlp(full_text)
            what = _fw_head_verb_and_object(doc_intro, full_text)

        # WHO/WHERE/WHEN avec query pour relevance
        doc = nlp(full_text[:8000])
        who_ents, where_ents, when_ents = _fw_pick_ents(doc, full_text, use_camembert=True, query=query)

        who_limit = 15 if is_long else 10
        where_limit = 10 if is_long else 5
        when_limit = 12 if is_long else 5

        who = _fw_topk([w["text"] for w in who_ents], who_limit)
        where = _fw_topk([w["text"] for w in where_ents], where_limit)
        when = _fw_topk([w["text"] for w in when_ents], when_limit)

        if is_long and len(who) > 10:
            explicit_products = [
                w["text"] for w in who_ents
                if w.get("source") in ("pattern_explicit", "whitelist", "similarity", "version_pattern")
            ]
            other_entities = [
                w["text"] for w in who_ents
                if w.get("source") not in ("pattern_explicit", "whitelist", "similarity", "version_pattern")
            ]
            filtered_others = _fw_filter_by_frequency(other_entities, full_text, min_count=3)
            who = explicit_products + filtered_others
            who = who[:who_limit]

        why = _fw_why_all(full_text)
        how = _fw_how_all(full_text)
        roles = _fw_roles_from_dep(doc, who,who_ents)
        conf = _fw_confidence(who, what, where, when, why, how)

        # ??? PHASE 3 : Ajouter scores dans sortie
        who_with_scores = []
        for w in who:
            matching_ent = next((e for e in who_ents if e["text"] == w), None)
            if matching_ent:
                who_with_scores.append({
                    "text": w,
                    "confidence": matching_ent.get("confidence_score", 0.5),
                    "relevance": matching_ent.get("relevance_score", 0.5),
                    "combined_score": matching_ent.get("combined_score", 0.5)
                })
            else:
                who_with_scores.append({"text": w, "confidence": 0.5, "relevance": 0.5, "combined_score": 0.5})

        out = {
            "who": who,
            "who_roles": roles,
            "who_scores": who_with_scores,  # ??? NOUVEAU
            "what": what,
            "where": where,
            "when": when,
            "why": why,
            "how": how,
            "confidence": conf,
            "who_main": who,
            "what_main": what,
            "where_main": where,
            "when_main": when,
        }
        return out
    except Exception as e:
        print(f"[6W ERROR] {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            "who": [], "who_roles": [], "who_scores": [], "what": [], "where": [], "when": [], "why": [], "how": [],
            "confidence": 0.0, "who_main": [], "what_main": [], "where_main": [], "when_main": [],
            "error": str(e)
        }



# ============================================================================
# ???? PARTIE 2 : AJOUTER CES FONCTIONS HELPER APR??S TES FONCTIONS EXISTANTES
# (linguistique)
# ============================================================================

def _split_text_into_sections(text: str, section_size: int = 500) -> list:
    """D??coupe le texte en sections pour analyse de sentiment par section"""
    words = text.split()
    sections = []
    for i in range(0, len(words), section_size):
        section = ' '.join(words[i:i + section_size])
        if len(section.strip()) > 50:
            sections.append(section)
    return sections


def _calculate_linguistic_seo_score(sentiment: dict, readability: dict, first_200: dict) -> dict:
    """Score global d'optimisation linguistique (0-100) : sentiment 30% + lisibilit?? 40% + intro 30%"""
    score = 0
    feedback = []
    
    # Sentiment (30 points) : id??al entre -0.2 et 0.6
    polarity = sentiment.get('polarity_score', 0)
    if -0.2 <= polarity <= 0.6:
        score += 30
        feedback.append("??? Sentiment ??quilibr?? et engageant")
    elif polarity > 0.6:
        score += 20
        feedback.append("?????? Ton tr??s positif : v??rifier cr??dibilit??")
    elif polarity < -0.3:
        score += 10
        feedback.append("??? Ton trop n??gatif : ajouter solutions/espoir")
    else:
        score += 20
        feedback.append("??? Sentiment acceptable")
    
    # Lisibilit?? (40 points) : cible 60-80/100
    read_score = readability.get('readability_score', 0)
    if read_score >= 70:
        score += 40
        feedback.append("??? Excellente lisibilit??")
    elif read_score >= 50:
        score += 30
        feedback.append("??? Lisibilit?? correcte")
    elif read_score >= 30:
        score += 15
        feedback.append("?????? Lisibilit?? moyenne, simplifier")
    else:
        score += 5
        feedback.append("??? Lisibilit?? faible, r??vision n??cessaire")
    
    # 200 premiers mots (30 points) : cible 70+/100
    engagement_200 = first_200.get('engagement_score', 0)
    if engagement_200 >= 80:
        score += 30
        feedback.append("??? Introduction excellente")
    elif engagement_200 >= 60:
        score += 20
        feedback.append("??? Introduction correcte")
    else:
        score += 10
        feedback.append("?????? Introduction ?? optimiser")
    
    # Grading
    if score >= 85:
        grade, status = "A", "excellent"
    elif score >= 70:
        grade, status = "B", "bon"
    elif score >= 50:
        grade, status = "C", "moyen"
    else:
        grade, status = "D", "faible"
    
    return {
        "score": score,
        "grade": grade,
        "status": status,
        "feedback": feedback,
        "priority_actions": _get_priority_actions(sentiment, readability, first_200)
    }


def _get_priority_actions(sentiment: dict, readability: dict, first_200: dict) -> list:
    """Actions prioritaires d'optimisation bas??es sur les scores linguistiques"""
    actions = []
    
    if first_200.get('engagement_score', 0) < 60:
        actions.append({
            "priority": "HIGH",
            "action": "R??optimiser les 200 premiers mots",
            "reason": "Engagement initial faible, impact sur taux de rebond",
            "target": "engagement_score > 70"
        })
    
    if readability.get('readability_score', 0) < 50:
        base = readability.get('base_metrics', {})
        actions.append({
            "priority": "HIGH",
            "action": "Simplifier le contenu",
            "reason": f"Phrases trop longues ({base.get('avg_sentence_length', 0):.1f} mots) ou vocabulaire complexe",
            "target": "readability_score > 60"
        })
    
    if sentiment.get('polarity_score', 0) < -0.3:
        actions.append({
            "priority": "MEDIUM",
            "action": "Ajuster le ton ??motionnel",
            "reason": "Ton trop n??gatif, risque de d??courager l'utilisateur",
            "target": "polarity entre -0.2 et 0.5"
        })
    
    return actions


def _interpret_polarity(polarity: float) -> str:
    """Interpr??te la polarit?? de sentiment en label lisible"""
    if polarity >= 0.5:
        return "tr??s positif/enthousiaste"
    elif polarity >= 0.2:
        return "mod??r??ment positif"
    elif polarity >= -0.2:
        return "neutre/informatif"
    elif polarity >= -0.5:
        return "empathique/problem-aware"
    else:
        return "n??gatif/alarmiste"


def _interpret_readability(score: float) -> str:
    """Interpr??te le score de lisibilit?? en niveau de langue"""
    if score >= 80:
        return "tr??s accessible (grand public)"
    elif score >= 70:
        return "accessible (grand public ??duqu??)"
    elif score >= 60:
        return "standard (lyc??e+)"
    elif score >= 50:
        return "professionnel"
    elif score >= 40:
        return "technique"
    else:
        return "expert/acad??mique"

#####################################################################
#                          ENDPOINTS                                #
#####################################################################


#####################################################################
#                          ENDPOINTS                                #
#####################################################################

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.get("/info")
def info():
    return {
        "spacy_model": nlp.meta.get("name"),
        "sbert": "all-MiniLM-L6-v2",
        "version": "adaptive_seo_analyzer_v4_with_6w",  # ???? Version 4 avec 6W
        "features": [
            "automatic_domain_detection",
            "position_weighted_analysis",
            "rare_keywords_detection",
            "adaptive_technical_terms",
            "comprehensive_page_guides",
            "200_words_analysis",
            "spacy_error_handling",
            "entity_ruler_argot",
            "camembert_ner_merge",
            "6w_extraction"  # ???? 6W au lieu de 5W
        ],
        "description": "Analyseur SEO adaptatif avec extraction 6W (Who, What, Where, When, Why, HOW)"
    }




@app.post("/seo")
def seo(payload: DocIn):
    """Endpoint principal : analyse SEO + extraction 6W + analyse linguistique"""
    
    # Initialisation d??fensive pour ??viter les None
    six_w = None
    sentiment_analysis = None
    readability_analysis = None
    first_200_linguistic = None
    sentiment_by_sections = None
    linguistic_optimization_score = None
    
    try:
        print("[SEO ENDPOINT] === D??BUT TRAITEMENT ===", flush=True)
        
        # === ??TAPE 1 : Normalisation ===
        full_text = normalize_text(payload.text)
        print(f"[SEO ENDPOINT] Texte normalis?? : {len(full_text)} chars", flush=True)
        doc = nlp(full_text)
        print(f"[SEO ENDPOINT] spaCy processing OK", flush=True)

        # === ??TAPE 2 : Extraction SEO classique ===
        basic_domain = {"detected_domain": "general", "technical_terms": []}
        result = extract_enhanced_seo(
            doc, 
            full_text, 
            payload.query, 
            payload.top_k, 
            basic_domain.get('technical_terms', [])
        )
        print(f"[SEO ENDPOINT] Extraction SEO classique OK", flush=True)

        # === ??TAPE 3 : Analyse linguistique ===
        print("[SEO ENDPOINT] ???? D??but analyse linguistique...", flush=True)
        
        # Sentiment avanc??
        try:
            sentiment_analysis = analyze_sentiment_advanced(full_text)
            print(f"[SEO ENDPOINT] ??? Sentiment: {sentiment_analysis.get('tone', 'N/A')}", flush=True)
        except Exception as e:
            print(f"[SEO ENDPOINT] ?????? Erreur sentiment: {e}", flush=True)
            sentiment_analysis = {
                "polarity_score": 0.0,
                "subjectivity_score": 0.0,
                "tone": "neutral",
                "error": str(e)
            }

        # Lisibilit??
        try:
            readability_analysis = analyze_readability(full_text)
            print(f"[SEO ENDPOINT] ??? Lisibilit??: {readability_analysis.get('readability_score', 0)}/100", flush=True)
        except Exception as e:
            print(f"[SEO ENDPOINT] ?????? Erreur lisibilit??: {e}", flush=True)
            readability_analysis = {
                "readability_score": 0,
                "interpretation": "unavailable",
                "error": str(e)
            }

        # Analyse des 200 premiers mots linguistique
        try:
            first_200_linguistic = analyze_first_200_words_linguistic(full_text, payload.query)
            print(f"[SEO ENDPOINT] ??? Engagement 200 premiers mots: {first_200_linguistic.get('engagement_score', 0)}/100", flush=True)
        except Exception as e:
            print(f"[SEO ENDPOINT] ?????? Erreur 200 premiers mots: {e}", flush=True)
            first_200_linguistic = {
                "engagement_score": 0,
                "error": str(e)
            }

        # Sentiment par sections
        try:
            sentiment_by_sections = analyze_sentiment_by_sections(full_text)
            print(f"[SEO ENDPOINT] ??? Sections analys??es: {len(sentiment_by_sections.get('sections', []))}", flush=True)
        except Exception as e:
            print(f"[SEO ENDPOINT] ?????? Erreur sentiment sections: {e}", flush=True)
            sentiment_by_sections = {
                "sections": [],
                "error": str(e)
            }

        # Score d'optimisation linguistique global
        try:
            linguistic_optimization_score = _calculate_linguistic_seo_score(
                sentiment_analysis,
                readability_analysis,
                first_200_linguistic
            )
            print(f"[SEO ENDPOINT] ??? Score optimisation: {linguistic_optimization_score.get('score', 0)}/100 ({linguistic_optimization_score.get('grade', 'N/A')})", flush=True)
        except Exception as e:
            print(f"[SEO ENDPOINT] ?????? Erreur score optimisation: {e}", flush=True)
            linguistic_optimization_score = {
                "score": 0,
                "grade": "N/A",
                "status": "error",
                "error": str(e)
            }

        print("[SEO ENDPOINT] === ANALYSE LINGUISTIQUE TERMIN??E ===", flush=True)

        # === ??TAPE 4 : Extraction des 6W ===
        print("[SEO ENDPOINT] ???? D??BUT EXTRACTION 6W...", flush=True)
        
        try:
            six_w = extract_5w_from_text(full_text, query=payload.query)
            print(f"[SEO ENDPOINT] Type six_w: {type(six_w)}", flush=True)
            
            if six_w is None:
                print("[SEO ENDPOINT] ??? ERREUR : six_w est None !", flush=True)
                six_w = {
                    "who": [], "who_roles": [], "who_scores": [],
                    "what": [], "where": [], "when": [], "why": [], "how": [],
                    "confidence": 0.0,
                    "who_main": [], "what_main": [], "where_main": [], "when_main": [],
                    "error": "extract_5w_from_text returned None"
                }
            else:
                print(f"[SEO ENDPOINT] ??? 6W extrait avec succ??s", flush=True)
                print(f"[SEO ENDPOINT] ???? WHO: {len(six_w.get('who', []))} entit??s", flush=True)
                print(f"[SEO ENDPOINT] ???? WHAT: {len(six_w.get('what', []))} actions", flush=True)
                print(f"[SEO ENDPOINT] ???? WHERE: {len(six_w.get('where', []))} lieux", flush=True)
                print(f"[SEO ENDPOINT] ??? WHEN: {len(six_w.get('when', []))} temporalit??s", flush=True)
                print(f"[SEO ENDPOINT] ??? WHY: {len(six_w.get('why', []))} raisons", flush=True)
                print(f"[SEO ENDPOINT] ???? HOW: {len(six_w.get('how', []))} m??thodes", flush=True)
                print(f"[SEO ENDPOINT] ???? Confidence: {six_w.get('confidence', 0.0)}", flush=True)
        
        except Exception as e:
            print(f"[SEO ENDPOINT] ??? EXCEPTION dans extraction 6W: {e}", flush=True)
            import traceback
            traceback.print_exc()
            six_w = {
                "who": [], "who_roles": [], "who_scores": [],
                "what": [], "where": [], "when": [], "why": [], "how": [],
                "confidence": 0.0,
                "who_main": [], "what_main": [], "where_main": [], "when_main": [],
                "error": str(e)
            }

        print("[SEO ENDPOINT] === FIN TRAITEMENT ===", flush=True)

        # ETAPE 7 : Analyse d'intention SEO approfondie

        print("[SEO ENDPOINT] 🎯 Début analyse d'intention...")

        try:
            # Analyse d'intention complète
            intent_analysis = analyze_full_intent_stack(
                text=full_text,
                query=payload.query,
                competitor_texts=None  # Ou payload.competitor_texts si tu les fournis
            )
            
            print(f"[SEO ENDPOINT] ✅ Intention: {intent_analysis['intent_classification']['primary_intent']}")
            print(f"[SEO ENDPOINT] ✅ Alignement: {intent_analysis['content_alignment']['alignment_score']}/100")
            
        except Exception as e:
            print(f"[SEO ENDPOINT] ⚠️ Erreur analyse intention: {e}")
            intent_analysis = {
                'error': str(e),
                'query': payload.query
            }

        print("[SEO ENDPOINT] === ANALYSE INTENTION TERMINÉE ===")


        # === ??TAPE 5 : Construction de la r??ponse ===
        return {
            "docId": payload.docId,
            "title": payload.title,
            "query": payload.query,
            "length": {
                "words": word_count(full_text), 
                "chars": len(full_text)
            },
            "full": result,
            "six_w": six_w if six_w is not None else {
                "who": [], "who_roles": [], "what": [], "where": [], 
                "when": [], "why": [], "how": [], "confidence": 0.0
            },
            # Analyse d'intention
            "intent_analysis": intent_analysis,
            "linguistic_analysis": {
                "sentiment": sentiment_analysis or {"error": "not computed"},
                "readability": readability_analysis or {"error": "not computed"},
                "first_200_words_linguistic": first_200_linguistic or {"error": "not computed"},
                "sentiment_by_sections": sentiment_by_sections or {"error": "not computed"},
                "optimization_score": linguistic_optimization_score or {"error": "not computed"}
            },
            "query_analysis": {
                "target_query": payload.query,
                "query_density": result.get('first_200_words', {}).get('query_density', 0),
                "optimization_status": "analyzed"
            }
        }

    except Exception as e:
        print(f"[SEO ENDPOINT] ????????? ERREUR GLOBALE: {str(e)}", flush=True)
        import traceback
        traceback.print_exc()
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=500, 
            content={
                "error": "seo_analysis_failed", 
                "detail": str(e),
                "six_w": None,
                "linguistic_analysis": None
            }
        )


@app.post("/seo/corpus")
def analyze_corpus(payload: CorpusIn):
    """Analyse s??mantique du corpus SERP complet avec adaptation automatique au domaine"""
    try:
        results = []

        for i, page in enumerate(payload.pages[:10]):
            try:
                full_text = normalize_text(page.text)
                print(f"Page {i+1}: {len(full_text)} chars, {word_count(full_text)} words")
                print(f"Preview: {full_text[:100]}...")
                print(f"URL: {page.url}")
                print("---")

                if not full_text.strip() or word_count(full_text) < 5:
                    print(f"Page {i+1} REJET??E: texte trop court")
                    continue

                try:
                    doc = nlp(full_text[:8000])
                    basic_result = extract_enhanced_seo(doc, full_text, payload.query, payload.top_k, [])
                except Exception as spacy_error:
                    print(f"Erreur spaCy page {i+1}: {str(spacy_error)}")
                    try:
                        doc = nlp(full_text[:2000])
                        basic_result = extract_enhanced_seo(doc, full_text, payload.query, payload.top_k, [])
                        print(f"Page {i+1} analys??e avec texte r??duit")
                    except Exception as fallback_error:
                        print(f"Page {i+1} impossible ?? analyser m??me en fallback: {str(fallback_error)}")
                        basic_result = {
                            "entities": [],
                            "ngrams": {"unigrams": [], "bigrams": [], "trigrams": []},
                            "keyphrases": [],
                            "first_200_words": {
                                "word_count": word_count(first_n_words(full_text, 200)),
                                "entities": [],
                                "top_keywords": [],
                                "query_present": payload.query.lower() in full_text.lower() if payload.query else False
                            }
                        }

                position = page.position if page.position > 0 else (i + 1)
                basic_result["weight"] = calculate_serp_position_weight(position)
                basic_result["position"] = position
                basic_result["url"] = page.url
                basic_result["title"] = page.title
                basic_result["text"] = full_text
                results.append(basic_result)

            except Exception as page_error:
                print(f"Erreur compl??te page {i}: {str(page_error)}")
                continue

        if not results:
            return {"error": "No pages could be processed", "corpus_summary": {"processed": 0}}

        try:
            domain_info = detect_domain_from_corpus(results, payload.query)
        except Exception as domain_error:
            print(f"Erreur d??tection domaine: {str(domain_error)}")
            domain_info = {"detected_domain": "general", "technical_terms": [], "confidence": 0}

        technical_terms = domain_info.get('technical_terms', [])
        for result in results:
            try:
                for kw in result.get('keyphrases', []):
                    kw['seo_potential'] = calculate_keyword_seo_potential(kw['text'], payload.query, technical_terms)
                    kw['combined_score'] = kw['yake_score'] * kw['seo_potential']

                if result.get('text'):
                    result['first_200_words'] = analyze_first_200_words_corpus(result['text'], payload.query, technical_terms)
            except Exception as recalc_error:
                print(f"Erreur recalcul page {result.get('position', 'unknown')}: {str(recalc_error)}")

        try:
            serp_patterns = analyze_serp_semantic_patterns(results, payload.query, domain_info)
            rare_keywords = identify_rare_keywords(results, payload.query)
            diversity_analysis = calculate_keyword_diversity_score(results)
        except Exception as analysis_error:
            print(f"Erreur analyse patterns: {str(analysis_error)}")
            serp_patterns = {"error": str(analysis_error)}
            rare_keywords = []
            diversity_analysis = {}

        page_guides = []
        for result in results[:5]:
            try:
                guide = generate_comprehensive_page_guide(result, domain_info, payload.query)
                page_guides.append(guide)
            except Exception as guide_error:
                print(f"Erreur guide page {result.get('position', 'unknown')}: {str(guide_error)}")

        all_entities = []
        all_keywords = Counter()

        try:
            for result in results:
                weight = result["weight"]

                for ent in result.get("entities", []):
                    ent_copy = ent.copy()
                    ent_copy["serp_weight"] = weight * ent.get('seo_relevance', 0.5)
                    all_entities.append(ent_copy)

                for kw in result.get("keyphrases", []):
                    all_keywords[kw["text"]] += kw.get("combined_score", 1.0) * weight

            all_entities.sort(key=lambda x: x.get('serp_weight', 0), reverse=True)
        except Exception as aggregation_error:
            print(f"Erreur agr??gation: {str(aggregation_error)}")

        return {
            "corpus_summary": {
                "total_pages": len(payload.pages),
                "processed": len(results),
                "query": payload.query,
                "analysis_type": "adaptive_serp_corpus_analysis_with_6w"  # ????
            },
            "domain_detection": domain_info,
            "serp_patterns": serp_patterns,
            "rare_keywords": {
                "opportunities": rare_keywords,
                "total_rare_found": len(rare_keywords),
                "diversity_analysis": diversity_analysis
            },
            "aggregated_entities": all_entities[:payload.top_k],
            "aggregated_keywords": [
                {"text": k, "serp_score": round(v, 2)}
                for k, v in all_keywords.most_common(payload.top_k)
            ],
            "content_brief": {
                "target_query": payload.query,
                "detected_domain": domain_info.get('detected_domain', 'general'),
                "recommended_entities": [e['text'] for e in all_entities[:10] if e.get('serp_weight', 0) > 0.3],
                "semantic_field": [k for k, v in all_keywords.most_common(15)],
                "technical_vocabulary": domain_info.get('technical_terms', []),
                "rare_opportunities": [kw['text'] for kw in rare_keywords[:5] if kw['rarity_score'] > 1.0],
                "first_200_strategy": serp_patterns.get('first_200_words_patterns', {}),
                "content_insights": serp_patterns.get('content_strategy_insights', []),
                "position_strategy": generate_position_insights(results)
            },
            "page_guides": page_guides,
            "individual_results": results[:3]
        }

    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=500, content={
            "error": "corpus_analysis_failed",
            "detail": str(e),
            "corpus_summary": {"processed": 0}
        })

@app.post("/seo/guide")
def seo_guide(payload: GuideIn):
    c = payload.corpus
    domain = c.get("domain_detection", {}).get("detected_domain", "general")
    brief = c.get("content_brief", {})
    query = payload.target_query or brief.get("target_query", "")
    serp = c.get("serp_patterns", {})
    tech_terms = brief.get("technical_vocabulary", [])
    rec_entities = brief.get("recommended_entities", [])
    sem_field = brief.get("semantic_field", [])
    rare = brief.get("rare_opportunities", [])
    first200 = brief.get("first_200_strategy", {})

    page_guide = _pick_page_result_for_url(c, payload.url)
    wordcount_current = page_guide.get("content_analysis", {}).get("word_count", 0)
    top_entities_page = page_guide.get("content_analysis", {}).get("top_entities", [])[:5]
    page_recos = page_guide.get("recommendations", [])

    h1 = payload.page_title or (query.capitalize() if query else "Guide complet")
    outline = _choose_outline(sem_field, rec_entities or top_entities_page, payload.max_h2)

    meta_title = _mk_meta_title(h1, payload.brand_name)
    meta_desc  = _mk_meta_desc(query or h1, f"{domain} ??? {payload.target_audience}")

    dens_min, dens_max = 1.5, 2.5
    if first200.get("avg_query_density"):
        avg = first200["avg_query_density"]
        dens_min = round(max(1.2, avg*0.8), 1)
        dens_max = round(min(3.0, avg*1.2), 1)

    internal_links = _build_internal_links(sem_field, count=5)

    faq = []
    for k in (rare[:3] if rare else sem_field[:3]):
        faq.append({
          "q": f"{k} : que faut-il savoir ?",
          "a": f"R??pondez simplement, puis d??taillez {k} avec un exemple concret, un chiffre ou un mini-cas."
        })

    schema_type = "FAQPage" if faq else "Article"

    sections = []
    for idx, h2 in enumerate(outline, 1):
        sections.append({
          "id": idx,
          "h2": h2,
          "keypoints": [
             f"Inclure la requ??te ou un synonyme dans l'intro de section",
             f"Int??grer 1???2 entit??s pertinentes ({', '.join(rec_entities[:3])})",
             f"Illustrer avec 1 exemple, 1 donn??e, 1 mini-liste"
          ],
          "supporting_terms": sem_field[(idx-1)*2: idx*2] + tech_terms[:2]
        })

    visuals = [
      {"type":"diagramme", "alt": f"Processus {query}", "where":"Section M??thodologie"},
      {"type":"tableau comparatif", "alt": f"Comparatif options {query}", "where":"Section B??n??fices"}
    ]

    guide = {
      "meta": {
        "generated_at": datetime.utcnow().isoformat()+"Z",
        "url": payload.url,
        "domain": domain,
        "tone": payload.tone,
        "wordcount_current": wordcount_current
      },
      "brief": {
        "h1": h1,
        "meta_title": meta_title,
        "meta_description": meta_desc,
        "target_query": query,
        "density_target_percent": [dens_min, dens_max],
        "first_200_words": {
          "objectif": "160???190 mots, placer la requ??te, 2 entit??s sp??cialis??es, promesse + plan."
        },
        "entities_prioritaires": (rec_entities or top_entities_page)[:8],
        "champ_lexical": sem_field[:15],
        "termes_techniques": tech_terms[:10],
        "opportunites_rares": rare[:5]
      },
      "outline": sections,
      "internal_linking": {
        "model_sentence": "Phrase 1. {ANCHOR}. Phrase 3.",
        "links": internal_links
      },
      "faq": faq,
      "schema_org": {
        "recommended": schema_type,
        "notes": "G??n??rer JSON-LD en sortie de r??daction"
      },
      "visuals": visuals,
      "page_specific_recos": page_recos
    }

    md = [f"# {guide['brief']['h1']}",
          f"_Requ??te cible_ : **{guide['brief']['target_query']}**  \n_Tonalit??_ : {payload.tone}  \n_Domaine_ : {domain}",
          f"\n**Title** : {guide['brief']['meta_title']}\n**Meta description** : {guide['brief']['meta_description']}",
          f"\n**Objectif 200 premiers mots** : {guide['brief']['first_200_words']['objectif']}  \n**Densit?? cible** : {dens_min}???{dens_max}%",
          "\n## Plan propos??"]
    for s in guide["outline"]:
        md.append(f"### {s['h2']}\n- Points cl??s : " + "; ".join(s["keypoints"]) +
                  f"\n- Termes d'appui : {', '.join(s['supporting_terms'])}")
    md.append("\n## Maillage interne (mod??le 3 phrases)")
    for l in guide["internal_linking"]["links"]:
        md.append(f"- **Ancre** : {l['anchor']} ??? {l['sentence_before']} {l['sentence_link']}. {l['sentence_after']}")
    if guide["faq"]:
        md.append("\n## FAQ")
        for qa in guide["faq"]:
            md.append(f"**Q. {qa['q']}**\n\n{qa['a']}\n")
    md.append("\n## Sch??ma.org recommand??\n- " + guide["schema_org"]["recommended"])
    if guide["page_specific_recos"]:
        md.append("\n## Recos rapides (page actuelle)\n- " + "\n- ".join(guide["page_specific_recos"]))
    guide_markdown = "\n\n".join(md)

    return {
      "guide": guide,
      "markdown": guide_markdown
    }
