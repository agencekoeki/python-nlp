from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import os, re, math
import numpy as np
from collections import Counter, defaultdict

import spacy
from spacy.tokens import Doc
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from rapidfuzz import process
import yake

from pydantic import BaseModel
from datetime import datetime


# ------------- Analyses linguistique -------------

from seo_linguistic_analysis import (
    analyze_sentiment_advanced,
    analyze_readability,
    analyze_first_200_words_linguistic,
    analyze_sentiment_by_sections
)

# ------------- Modèles -------------
nlp = spacy.load("fr_core_news_md")
sbert = SentenceTransformer("all-MiniLM-L6-v2")

try:
    hf_ner = pipeline("token-classification", model="Jean-Baptiste/camembert-ner", aggregation_strategy="simple", use_fast=True)
except Exception as e:
    hf_ner = None

STOP = set("a ai ait ainsi alors apres assez au auprès auquel aussi autre autres avant avec avoir bien car ce cela ces cette comme comment d dans de des du donc dont en encore entre est et etre il ils elle elles on nous vous je tu leur leurs les la le un une au aux des mais ou où ne pas plus pour pourquoi quand que quel quelle quelles quels qui sans se ses son sa sur tres très tout tous vers vos votre vos ceci cela ça c".split())

# Entités SEO pertinentes
SEO_ENTITY_TYPES = {'ORG', 'GPE', 'PRODUCT', 'EVENT', 'WORK_OF_ART', 'LAW', 'LANGUAGE', 'DATE', 'TIME', 'PERCENT', 'MONEY', 'QUANTITY', 'ORDINAL', 'CARDINAL'}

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

# ------------- Détection automatique du domaine -------------
def detect_domain_from_corpus(results: List[Dict], query: str) -> Dict:
    """Détecte automatiquement le domaine/thématique du corpus"""
    
    # Collecter tous les mots-clés du corpus
    all_keywords = []
    all_entities = []
    
    for result in results:
        weight = result.get('weight', 1.0)
        
        # Mots-clés pondérés
        for kw in result.get('keyphrases', []):
            for _ in range(int(kw.get('combined_score', 1.0) * weight)):
                all_keywords.extend(kw['text'].lower().split())
        
        # Entités
        for ent in result.get('entities', []):
            if ent.get('seo_relevance', 0) > 0.5:
                all_entities.append(ent['text'].lower())
    
    # Analyser les mots les plus fréquents (hors stop words)
    keyword_freq = Counter(all_keywords)
    domain_keywords = [word for word, freq in keyword_freq.most_common(20) 
                      if len(word) > 3 and word not in STOP]
    
    # Détecter des patterns de domaines
    domain_indicators = {
        'juridique': ['droit', 'loi', 'juridique', 'legal', 'tribunal', 'avocat', 'notaire', 'fiscal', 'succession', 'donation', 'testament'],
        'cuisine': ['recette', 'cuisiner', 'cuisson', 'ingredients', 'plat', 'cuisine', 'gastronomie', 'chef', 'restaurant', 'saveur'],
        'tech': ['technologie', 'digital', 'software', 'application', 'système', 'ordinateur', 'internet', 'données', 'algorithme', 'programmation'],
        'sante': ['santé', 'médical', 'traitement', 'maladie', 'symptome', 'docteur', 'patient', 'thérapie', 'médecin', 'clinique'],
        'finance': ['finance', 'argent', 'investissement', 'banque', 'crédit', 'prêt', 'économie', 'bourse', 'épargne', 'assurance'],
        'sport': ['sport', 'entrainement', 'exercice', 'fitness', 'muscle', 'performance', 'competition', 'athlete', 'coach', 'équipe'],
        'immobilier': ['immobilier', 'maison', 'appartement', 'achat', 'vente', 'location', 'propriété', 'logement', 'terrain', 'construction'],
        'automobile': ['voiture', 'automobile', 'véhicule', 'conduite', 'permis', 'moteur', 'carburant', 'assurance', 'garage', 'réparation'],
        'jardinage': ['jardin', 'plante', 'fleur', 'potager', 'arbre', 'culture', 'semis', 'arrosage', 'terreau', 'jardinage'],
        'beaute': ['beauté', 'cosmétique', 'soin', 'peau', 'maquillage', 'parfum', 'coiffure', 'esthétique', 'produit', 'visage']
    }
    
    # Score chaque domaine
    domain_scores = {}
    for domain, indicators in domain_indicators.items():
        score = sum(keyword_freq.get(indicator, 0) for indicator in indicators)
        if score > 0:
            domain_scores[domain] = score
    
    # Domaine détecté
    detected_domain = max(domain_scores, key=domain_scores.get) if domain_scores else 'general'
    domain_confidence = domain_scores.get(detected_domain, 0) / max(sum(keyword_freq.values()), 1)
    
    # Extraire les termes techniques spécifiques au corpus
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
    """Extrait automatiquement les termes techniques du corpus analysé"""
    
    # Critères pour identifier un terme technique
    technical_criteria = {
        'length': lambda w: 4 <= len(w) <= 15,  # Longueur appropriée
        'specificity': lambda w: w not in ['faire', 'avoir', 'être', 'aller', 'voir', 'savoir', 'pouvoir', 'vouloir'],  # Pas des verbes courants
        'complexity': lambda w: len(w.split()) <= 1,  # Mots simples pour l'instant
    }
    
    technical_terms = []
    for keyword in keywords:
        if all(criteria(keyword) for criteria in technical_criteria.values()):
            technical_terms.append(keyword)
    
    return technical_terms[:10]  # Top 10 termes techniques

# ------------- Fonctions SEO adaptatives -------------
def calculate_serp_position_weight(position: int) -> float:
    """Calcule le poids basé sur la position SERP réelle (comme YourTextGuru)"""
    if position <= 0:
        position = 1
    
    # Pondération logarithmique inversée + bonus positions premium
    base_weight = 1.0 / math.log(position + 1)
    
    # Bonus spécial pour les positions premium
    if position == 1:
        base_weight *= 1.5  # Position 1 = poids x1.5
    elif position <= 3:
        base_weight *= 1.2  # Top 3 = poids x1.2
    elif position <= 5:
        base_weight *= 1.1  # Top 5 = poids x1.1
    
    # Normaliser pour avoir des valeurs plus lisibles
    return round(base_weight, 3)

def calculate_keyword_density(text: str, keyword: str) -> float:
    """Calcule la densité d'un mot-clé dans le texte"""
    if not keyword:
        return 0.0
    words = re.findall(r'\b\w+\b', text.lower())
    keyword_lower = keyword.lower()
    keyword_count = sum(1 for word in words if keyword_lower in word)
    total_words = len(words)
    return (keyword_count / total_words * 100) if total_words > 0 else 0.0

def extract_seo_entities(doc: Doc, text: str) -> List[Dict]:
    """Extrait uniquement les entités pertinentes pour le SEO"""
    entities = []
    for ent in doc.ents:
        # Filtrer les entités non pertinentes pour le SEO
        if (ent.label_ in SEO_ENTITY_TYPES and 
            len(ent.text.strip()) > 2 and 
            not re.match(r'^[^\w]*$', ent.text) and
            ent.text.lower() not in STOP):
            
            seo_relevance = calculate_seo_relevance(ent.text, ent.label_)
            
            # Ne garder que les entités avec une bonne pertinence SEO
            if seo_relevance > 0.3:
                # CORRECTION: retirer l'utilisation de ent._.get() qui cause l'erreur
                entities.append({
                    "start": ent.start_char,
                    "end": ent.end_char,
                    "text": ent.text,
                    "label": ent.label_,
                    "source": "spacy_filtered",
                    "score": 1.0,  # Score fixe au lieu d'utiliser ent._.get()
                    "seo_relevance": seo_relevance
                })
    
    # Trier par pertinence SEO
    entities.sort(key=lambda x: x['seo_relevance'], reverse=True)
    return entities

def calculate_seo_relevance(entity_text: str, entity_label: str) -> float:
    """Calcule la pertinence SEO d'une entité (version adaptative)"""
    base_score = 0.5
    
    # Bonus pour certains types d'entités importantes en SEO
    if entity_label == 'ORG': base_score += 0.3  # Organisations/marques
    elif entity_label == 'PRODUCT': base_score += 0.4  # Produits
    elif entity_label == 'GPE': base_score += 0.2  # Lieux géographiques
    elif entity_label in ['MONEY', 'PERCENT']: base_score += 0.3  # Données chiffrées importantes
    elif entity_label == 'LAW': base_score += 0.2  # Aspects légaux
    
    # Bonus pour longueur appropriée (ni trop court ni trop long)
    word_count_ent = len(entity_text.split())
    if 2 <= word_count_ent <= 4: base_score += 0.1
    elif word_count_ent == 1 and len(entity_text) > 4: base_score += 0.05
    
    # Malus pour entités trop courtes ou éléments de navigation
    if len(entity_text) < 3: base_score -= 0.4
    
    # Malus pour termes de navigation/interface (universel)
    navigation_terms = ['cliquer', 'accéder', 'partager', 'imprimer', 'fermer', 'format', 'copier', 'envoyer', 'hashtag', 'facebook', 'twitter', 'linkedin', 'menu', 'bouton', 'lien', 'retour', 'suivant', 'précédent']
    if any(nav in entity_text.lower() for nav in navigation_terms): 
        base_score -= 0.6
    
    # Malus pour éléments techniques peu pertinents (codes, références)
    if re.match(r'^[A-Z0-9]{3,8}$', entity_text):  # Codes comme F2961, DMTG
        base_score -= 0.3
    
    return max(0.0, min(1.0, base_score))

def calculate_keyword_seo_potential(keyword: str, query: str, technical_terms: List[str] = []) -> float:
    """Calcule le potentiel SEO d'un mot-clé de manière adaptative"""
    base_score = 0.5
    
    # Bonus si lié à la requête principale
    if query:
        query_words = set(query.lower().split())
        keyword_words = set(keyword.lower().split())
        overlap = len(query_words.intersection(keyword_words))
        if overlap > 0:
            base_score += 0.3 * (overlap / len(query_words))
    
    # Bonus pour longueur optimale
    word_count_kw = len(keyword.split())
    if word_count_kw == 2:
        base_score += 0.2
    elif word_count_kw == 3:
        base_score += 0.3
    elif word_count_kw == 1 and len(keyword) > 4:
        base_score += 0.1
    
    # Malus pour mots vides
    if any(stop in keyword.lower() for stop in STOP):
        base_score -= 0.2
    
    # Bonus pour termes techniques détectés automatiquement
    if technical_terms and any(term in keyword.lower() for term in technical_terms):
        base_score += 0.2
    
    # Bonus pour termes avec suffixes techniques/spécialisés
    technical_suffixes = ['tion', 'ment', 'age', 'ique', 'able', 'eur', 'ance', 'ence']
    if any(keyword.lower().endswith(suffix) for suffix in technical_suffixes):
        base_score += 0.1
    
    return max(0.0, min(1.0, base_score))

def analyze_first_200_words_corpus(text: str, query: str, technical_terms: List[str] = []) -> Dict:
    """Analyse des 200 premiers mots pour comprendre les patterns SERP"""
    first_200 = first_n_words(text, 200)
    
    try:
        doc_200 = nlp(first_200)
        # Entités dans les 200 premiers mots
        entities_200 = extract_seo_entities(doc_200, first_200)
    except Exception as e:
        print(f"Erreur analyse 200 mots: {str(e)}")
        entities_200 = []
    
    # Présence de la requête principale
    query_in_first_200 = query.lower() in first_200.lower() if query else False
    
    # Mots-clés YAKE pour les 200 premiers mots
    try:
        kw_extractor = yake.KeywordExtractor(lan="fr", n=3, top=15)
        yake_kps_200 = kw_extractor.extract_keywords(first_200)
    except Exception as e:
        print(f"Erreur YAKE 200 mots: {str(e)}")
        yake_kps_200 = []
    
    return {
        "word_count": word_count(first_200),
        "char_count": len(first_200),
        "query_present": query_in_first_200,
        "query_density": calculate_keyword_density(first_200, query) if query else 0.0,
        "entities": entities_200[:10],
        "top_keywords": [{"text": p, "score": float(1.0/(s+1e-9)), "seo_potential": calculate_keyword_seo_potential(p, query, technical_terms)} for p,s in yake_kps_200],
        "structure_score": calculate_structure_score(first_200),
        "technical_terms_present": len([term for term in technical_terms if term in first_200.lower()])
    }

def calculate_structure_score(text: str) -> float:
    """Évalue la qualité structurelle du contenu"""
    score = 0.0
    
    # Longueur appropriée
    word_count_text = word_count(text)
    if 150 <= word_count_text <= 200:
        score += 25.0
    elif 100 <= word_count_text < 150:
        score += 15.0
    
    # Nombre de phrases
    sentences = [s.strip() for s in text.split('.') if s.strip()]
    if len(sentences) >= 3:
        score += 25.0
    
    # Variété dans la longueur des phrases
    sentence_lengths = [len(s.split()) for s in sentences]
    if sentence_lengths and max(sentence_lengths) - min(sentence_lengths) > 5:
        score += 25.0
    
    # Présence d'éléments structurants
    if any(marker in text for marker in [':', ';', '•', '-']):
        score += 25.0
    
    return score

def extract_enhanced_seo(doc: Doc, text: str, query: Optional[str], top_k: int, technical_terms: List[str] = []) -> Dict:
    """Extraction SEO avancée pour analyse corpus SERP"""
    
    try:
        # Entités SEO pertinentes uniquement
        entities = extract_seo_entities(doc, text)
        
        # N-grammes optimisés
        uni = Counter(ngrams_from_doc(doc, 1))
        bi = Counter(ngrams_from_doc(doc, 2))
        tri = Counter(ngrams_from_doc(doc, 3))
        
        # Mots-clés YAKE améliorés avec potentiel SEO adaptatif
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
        
        # Trier par score combiné (YAKE × potentiel SEO)
        yake_ranked.sort(key=lambda x: x['combined_score'], reverse=True)
        
        # Analyse des 200 premiers mots
        first_200_analysis = analyze_first_200_words_corpus(text, query, technical_terms)
        
        return {
            "entities": entities[:top_k],
            "ngrams": {
                "unigrams": [{"text": t, "tf": int(c), "density": round(c/sum(uni.values())*100, 2) if uni else 0} for t,c in uni.most_common(top_k)],
                "bigrams": [{"text": t, "tf": int(c)} for t,c in bi.most_common(top_k)],
                "trigrams": [{"text": t, "tf": int(c)} for t,c in tri.most_common(top_k)]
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

def identify_rare_keywords(all_results: List[Dict], query: str) -> List[Dict]:
    """Identifie les mots-clés rares (opportunités SEO à la YourTextGuru)"""
    keyword_pages = defaultdict(list)
    keyword_scores = defaultdict(float)
    
    # Collecter tous les mots-clés et leur provenance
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
        
        # Critères pour mots-clés "rares" (opportunités)
        if 1 <= frequency <= 2 and len(appearances) > 0:
            # Calculer le potentiel de rareté
            avg_position = sum(app['position'] for app in appearances) / frequency
            avg_seo_potential = sum(app['seo_potential'] for app in appearances) / frequency
            total_weight = sum(app['weight'] for app in appearances)
            
            # Score de rareté : plus c'est rare et bien positionné, plus c'est précieux
            rarity_score = (3.0 / frequency) * avg_seo_potential * total_weight
            
            # Bonus si présent dans le top 3
            if any(app['position'] <= 3 for app in appearances):
                rarity_score *= 1.5
            
            # Bonus si lié à la requête principale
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
    
    # Trier par score de rareté décroissant
    rare_keywords.sort(key=lambda x: x['rarity_score'], reverse=True)
    
    return rare_keywords[:15]  # Top 15 opportunités

def classify_rare_keyword_opportunity(keyword: str, frequency: int, avg_position: float) -> str:
    """Classifie le type d'opportunité pour un mot-clé rare"""
    if frequency == 1:
        if avg_position <= 3:
            return "exclusive_top3"  # Exclusif et bien positionné = pépite
        elif avg_position <= 7:
            return "exclusive_mid"   # Exclusif position moyenne = opportunité
        else:
            return "exclusive_low"   # Exclusif mal positionné = à tester
    elif frequency == 2:
        if avg_position <= 5:
            return "semi_rare_good"  # Peu fréquent bien positionné = intéressant
        else:
            return "semi_rare_avg"   # Peu fréquent position moyenne = potentiel
    else:
        return "common"

def calculate_keyword_diversity_score(results: List[Dict]) -> Dict:
    """Calcule la diversité sémantique du corpus (richesse lexicale)"""
    all_keywords = set()
    position_keywords = defaultdict(set)
    
    for result in results:
        position = result.get('position', 0)
        for kw in result.get('keyphrases', []):
            all_keywords.add(kw['text'])
            position_keywords[position].add(kw['text'])
    
    # Diversité par tranches de positions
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
    """Analyse les patterns sémantiques du corpus SERP avec info domaine"""
    if not results:
        return {"error": "No results for SERP pattern analysis"}
    
    # Agrégation des entités par pertinence
    serp_entities = defaultdict(list)
    serp_keywords = Counter()
    serp_first_200_patterns = []
    
    total_weight = 0
    
    for result in results:
        weight = result.get('weight', 1.0)
        total_weight += weight
        
        # Collecte des entités avec leurs scores
        for entity in result.get('entities', []):
            if entity.get('seo_relevance', 0) > 0.4:
                serp_entities[entity['text']].append({
                    'weight': weight,
                    'relevance': entity['seo_relevance'],
                    'label': entity['label']
                })
        
        # Collecte des mots-clés pondérés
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
    
    # Calcul des entités dominantes SERP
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
            'label': occurrences[0]['label']  # Label le plus fréquent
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
    """Génère des insights basés sur l'analyse des positions SERP"""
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
        insights.append(f"Top 3 SERP : moyenne {top3_avg_entities:.1f} entités par page (référence qualité)")
    
    # Insights sur les différences positionnelles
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
            insights.append(f"Mots-clés exclusifs top 5 : {len(exclusive_top)} termes discriminants")
    
    return insights

def generate_content_strategy(entities: List[Dict], keywords: Counter, query: str, domain_info: Dict) -> List[str]:
    """Génère des insights stratégiques adaptés au domaine détecté"""
    insights = []
    
    domain = domain_info.get('detected_domain', 'general')
    technical_terms = domain_info.get('technical_terms', [])
    
    # Analyse des entités dominantes
    if entities:
        top_entities = [e['text'] for e in entities[:5] if e['serp_importance'] > 0.1]
        if top_entities:
            insights.append(f"Entités clés {domain} à intégrer : {', '.join(top_entities[:3])}")
    
    # Analyse des mots-clés sémantiques dominants
    semantic_keywords = [k for k, score in keywords.most_common(10) if score > 5]
    if semantic_keywords:
        insights.append(f"Champ lexical {domain} dominant : {', '.join(semantic_keywords[:5])}")
    
    # Termes techniques détectés
    if technical_terms:
        insights.append(f"Termes techniques {domain} détectés : {', '.join(technical_terms[:5])}")
    
    # Stratégie de densité adaptée au domaine
    if query:
        insights.append(f"Densité cible '{query}' pour secteur {domain} : 1.5-2.5%")
    
    # Structure recommandée adaptée
    insights.append(f"Structure 200 premiers mots secteur {domain} : 160-190 mots, 2-3 entités spécialisées")
    
    return insights

def generate_comprehensive_page_guide(result: Dict, domain_info: Dict, query: str) -> Dict:
    """Génère un guide complet par page pour le client"""
    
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
    """Génère des recommandations spécifiques par page"""
    recommendations = []
    
    domain = domain_info.get('detected_domain', 'general')
    first_200 = result.get('first_200_words', {})
    
    # Recommandations sur la requête principale
    if not first_200.get('query_present', False) and query:
        recommendations.append(f"⚠️ CRITIQUE: Intégrer '{query}' dans les 200 premiers mots")
    
    # Recommandations sur les entités
    entity_count = len(result.get('entities', []))
    if entity_count < 3:
        recommendations.append(f"📈 Enrichir avec plus d'entités {domain} (actuellement {entity_count}, cible: 3-5)")
    
    # Recommandations sur la structure
    structure_score = first_200.get('structure_score', 0)
    if structure_score < 50:
        recommendations.append(f"📝 Améliorer la structure des 200 premiers mots (score: {structure_score}/100)")
    
    # Recommandations sur la densité
    query_density = first_200.get('query_density', 0)
    if query and query_density < 1.0:
        recommendations.append(f"🔍 Augmenter la densité de '{query}' (actuellement {query_density:.1f}%, cible: 1.5-2.5%)")
    elif query_density > 3.0:
        recommendations.append(f"⚠️ Réduire la densité de '{query}' (actuellement {query_density:.1f}%, risque sur-optimisation)")
    
    # Recommandations sur les mots-clés techniques
    technical_terms_present = first_200.get('technical_terms_present', 0)
    technical_terms = domain_info.get('technical_terms', [])
    if technical_terms and technical_terms_present < 2:
        recommendations.append(f"🎯 Intégrer plus de termes {domain}: {', '.join(technical_terms[:3])}")
    
    return recommendations




class GuideIn(BaseModel):
    url: str
    page_title: str = ""
    page_text: str
    target_query: str
    corpus: Dict[str, Any]                 # la réponse complète de /seo/corpus
    brand_name: Optional[str] = None
    tone: Optional[str] = "professionnel, clair, concret"
    target_audience: Optional[str] = "dirigeants de TPE/PME"
    max_h2: int = 6
    lang: str = "fr"

def _pick_page_result_for_url(corpus: Dict, url: str) -> Dict:
    # essaie de trouver la page correspondante dans page_guides, sinon fallback
    guides = corpus.get("page_guides", [])
    for g in guides:
        if g.get("page_info", {}).get("url") == url:
            return g
    # si pas trouvé: prend le meilleur “individual_results” (position la plus haute)
    cand = sorted(corpus.get("individual_results", []), key=lambda r: r.get("position", 999))[:1]
    if cand:
        return generate_comprehensive_page_guide(cand[0], corpus.get("domain_detection", {}), corpus.get("content_brief",{}).get("target_query"))
    return {}

def _mk_meta_title(h1: str, brand: Optional[str], limit=60) -> str:
    base = h1 if len(h1) <= limit else (h1[:limit-1].rstrip() + "…")
    return f"{base} | {brand}" if brand and len(f"{base} | {brand}") <= limit else base[:limit]

def _mk_meta_desc(query: str, value_prop: str, limit=155) -> str:
    # 150–160 chars, promesse + CTA soft
    raw = f"{query.capitalize()} : {value_prop}. Conseils concrets, exemples, checklist. Demandez votre audit gratuit."
    return raw if len(raw) <= limit else raw[:limit-1].rstrip() + "…"

def _slugify(s: str) -> str:
    s = re.sub(r"[^a-z0-9\- ]", "", s.lower())
    s = re.sub(r"\s+", "-", s).strip("-")
    return re.sub(r"-{2,}", "-", s)

def _choose_outline(kw: list, entities: list, max_h2: int) -> list:
    # H2 à partir du champ lexical + entités dominantes
    base = [k for k,_ in kw[:12]] if isinstance(kw[0], tuple) else kw[:12]
    ents = [e for e in entities[:8]]
    seeds = []
    # thématiques typiques
    buckets = [
      "Définition & enjeux",
      "Bénéfices & cas d’usage",
      "Méthodologie pas-à-pas",
      "Points de vigilance & erreurs",
      "Exemples chiffrés / cas réels",
      "FAQ"
    ]
    for b in buckets:
        if b not in seeds: seeds.append(b)
    # injecte 2–3 entités sémantiques en sous-angles
    for e in ents[:3]:
        lbl = e if isinstance(e, str) else e.get("text","")
        if lbl and lbl not in seeds:
            seeds.append(f"{lbl} : que faut-il couvrir ?")
    return seeds[:max_h2]

def _build_internal_links(semantic_field: list, count=5) -> list:
    # ancrages variés et courts
    out = []
    for i, term in enumerate(semantic_field[:count]):
        out.append({
          "anchor": term[:45],
          "sentence_before": "Approfondissez ce point.",
          "sentence_link": f"Voir notre guide sur {term}",
          "sentence_after": "Vous pourrez l’appliquer immédiatement.",
        })
    return out






# ============================================================================
# 📍 PARTIE Linguistique
# ============================================================================

def _split_text_into_sections(text: str, section_size: int = 500) -> list:
    """Découpe le texte en sections pour analyse de sentiment par section"""
    words = text.split()
    sections = []
    for i in range(0, len(words), section_size):
        section = ' '.join(words[i:i + section_size])
        if len(section.strip()) > 50:
            sections.append(section)
    return sections


def _calculate_linguistic_seo_score(sentiment: dict, readability: dict, first_200: dict) -> dict:
    """Score global d'optimisation linguistique (0-100) : sentiment 30% + lisibilité 40% + intro 30%"""
    score = 0
    feedback = []
    
    # Sentiment (30 points) : idéal entre -0.2 et 0.6
    polarity = sentiment.get('polarity_score', 0)
    if -0.2 <= polarity <= 0.6:
        score += 30
        feedback.append("✅ Sentiment équilibré et engageant")
    elif polarity > 0.6:
        score += 20
        feedback.append("⚠️ Ton très positif : vérifier crédibilité")
    elif polarity < -0.3:
        score += 10
        feedback.append("❌ Ton trop négatif : ajouter solutions/espoir")
    else:
        score += 20
        feedback.append("✓ Sentiment acceptable")
    
    # Lisibilité (40 points) : cible 60-80/100
    read_score = readability.get('readability_score', 0)
    if read_score >= 70:
        score += 40
        feedback.append("✅ Excellente lisibilité")
    elif read_score >= 50:
        score += 30
        feedback.append("✓ Lisibilité correcte")
    elif read_score >= 30:
        score += 15
        feedback.append("⚠️ Lisibilité moyenne, simplifier")
    else:
        score += 5
        feedback.append("❌ Lisibilité faible, révision nécessaire")
    
    # 200 premiers mots (30 points) : cible 70+/100
    engagement_200 = first_200.get('engagement_score', 0)
    if engagement_200 >= 80:
        score += 30
        feedback.append("✅ Introduction excellente")
    elif engagement_200 >= 60:
        score += 20
        feedback.append("✓ Introduction correcte")
    else:
        score += 10
        feedback.append("⚠️ Introduction à optimiser")
    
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
    """Actions prioritaires d'optimisation basées sur les scores linguistiques"""
    actions = []
    
    if first_200.get('engagement_score', 0) < 60:
        actions.append({
            "priority": "HIGH",
            "action": "Réoptimiser les 200 premiers mots",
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
            "action": "Ajuster le ton émotionnel",
            "reason": "Ton trop négatif, risque de décourager l'utilisateur",
            "target": "polarity entre -0.2 et 0.5"
        })
    
    return actions


def _interpret_polarity(polarity: float) -> str:
    """Interprète la polarité de sentiment en label lisible"""
    if polarity >= 0.5:
        return "très positif/enthousiaste"
    elif polarity >= 0.2:
        return "modérément positif"
    elif polarity >= -0.2:
        return "neutre/informatif"
    elif polarity >= -0.5:
        return "empathique/problem-aware"
    else:
        return "négatif/alarmiste"


def _interpret_readability(score: float) -> str:
    """Interprète le score de lisibilité en niveau de langue"""
    if score >= 80:
        return "très accessible (grand public)"
    elif score >= 70:
        return "accessible (grand public éduqué)"
    elif score >= 60:
        return "standard (lycée+)"
    elif score >= 50:
        return "professionnel"
    elif score >= 40:
        return "technique"
    else:
        return "expert/académique"






#=====================================#
#------------- Endpoints -------------#
#=====================================#

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.get("/info")
def info():
    return {
        "spacy_model": nlp.meta.get("name"), 
        "sbert": "all-MiniLM-L6-v2", 
        "version": "adaptive_seo_analyzer_v4_with_linguistics",
        "features": [
            "automatic_domain_detection", 
            "position_weighted_analysis", 
            "rare_keywords_detection", 
            "adaptive_technical_terms",
            "comprehensive_page_guides",
            "200_words_analysis",
            "spacy_error_handling",
            "sentiment_analysis_bert",
            "readability_analysis_multi_metrics",
            "linguistic_optimization_scoring",
            "serp_linguistic_benchmarking"
        ],
        "description": "Analyseur SEO adaptatif avec analyse linguistique complète (sentiment + lisibilité)"
    }

@app.post("/seo")
def seo(payload: DocIn):
    """Analyse SEO d'un document individuel avec analyse linguistique (sentiment + lisibilité)"""
    try:
        full_text = normalize_text(payload.text)
        doc = nlp(full_text)
        
        basic_domain = {"detected_domain": "general", "technical_terms": []}
        result = extract_enhanced_seo(doc, full_text, payload.query, payload.top_k, basic_domain.get('technical_terms', []))

        # Analyses linguistiques
        sentiment_analysis = analyze_sentiment_advanced(full_text)
        readability_analysis = analyze_readability(full_text)
        first_200_linguistic = analyze_first_200_words_linguistic(full_text)
        sections = _split_text_into_sections(full_text)
        sentiment_by_sections = analyze_sentiment_by_sections(full_text, sections)
        linguistic_optimization_score = _calculate_linguistic_seo_score(sentiment_analysis, readability_analysis, first_200_linguistic)

        return {
            "docId": payload.docId,
            "title": payload.title,
            "length": {"words": word_count(full_text), "chars": len(full_text)},
            "full": result,
            "linguistic_analysis": {
                "sentiment": sentiment_analysis,
                "readability": readability_analysis,
                "first_200_words_linguistic": first_200_linguistic,
                "sentiment_by_sections": sentiment_by_sections,
                "optimization_score": linguistic_optimization_score
            },
            "query_analysis": {
                "target_query": payload.query,
                "query_density": result.get('first_200_words', {}).get('query_density', 0),
                "optimization_status": "analyzed_with_linguistics"
            }
        }
    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=500, content={"error": "seo_failed", "detail": str(e)})



@app.post("/seo/corpus")
def analyze_corpus(payload: CorpusIn):
    """Analyse sémantique du corpus SERP avec domaine adaptatif + analyse linguistique"""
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
                    print(f"Page {i+1} REJETÉE: texte trop court")
                    continue
                    
                try:
                    doc = nlp(full_text[:8000])
                    basic_result = extract_enhanced_seo(doc, full_text, payload.query, payload.top_k, [])
                except Exception as spacy_error:
                    print(f"Erreur spaCy page {i+1}: {str(spacy_error)}")
                    try:
                        doc = nlp(full_text[:2000])
                        basic_result = extract_enhanced_seo(doc, full_text, payload.query, payload.top_k, [])
                        print(f"Page {i+1} analysée avec texte réduit")
                    except Exception as fallback_error:
                        print(f"Page {i+1} impossible à analyser même en fallback: {str(fallback_error)}")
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
                print(f"Erreur complète page {i}: {str(page_error)}")
                continue

        if not results:
            return {"error": "No pages could be processed", "corpus_summary": {"processed": 0}}

        try:
            domain_info = detect_domain_from_corpus(results, payload.query)
        except Exception as domain_error:
            print(f"Erreur détection domaine: {str(domain_error)}")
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
            print(f"Erreur agrégation: {str(aggregation_error)}")

        # Analyse linguistique du corpus SERP
        corpus_linguistic_patterns = {
            "sentiment_patterns": [],
            "readability_patterns": [],
            "linguistic_recommendations": [],
            "top3_averages": {}
        }
        
        for result in results[:5]:
            if result.get('text'):
                try:
                    page_sentiment = analyze_sentiment_advanced(result['text'])
                    corpus_linguistic_patterns["sentiment_patterns"].append({
                        "position": result.get('position', 0),
                        "polarity": page_sentiment.get('polarity_score', 0),
                        "tone": page_sentiment.get('tone_classification', 'unknown'),
                        "url": result.get('url', '')
                    })
                    
                    page_readability = analyze_readability(result['text'])
                    corpus_linguistic_patterns["readability_patterns"].append({
                        "position": result.get('position', 0),
                        "score": page_readability.get('readability_score', 0),
                        "level": page_readability.get('language_level', {}).get('level', 'unknown'),
                        "url": result.get('url', '')
                    })
                except Exception as ling_error:
                    print(f"Erreur analyse linguistique page {result.get('position')}: {str(ling_error)}")
                    continue
        
        if corpus_linguistic_patterns["sentiment_patterns"]:
            top3_sentiment = [p['polarity'] for p in corpus_linguistic_patterns["sentiment_patterns"][:3]]
            top3_readability = [p['score'] for p in corpus_linguistic_patterns["readability_patterns"][:3]]
            
            if top3_sentiment:
                avg_sentiment = sum(top3_sentiment) / len(top3_sentiment)
                avg_readability = sum(top3_readability) / len(top3_readability)
                
                corpus_linguistic_patterns["top3_averages"] = {
                    "sentiment_polarity": round(avg_sentiment, 3),
                    "readability_score": round(avg_readability, 1),
                    "sentiment_interpretation": _interpret_polarity(avg_sentiment),
                    "readability_interpretation": _interpret_readability(avg_readability)
                }
                
                corpus_linguistic_patterns["linguistic_recommendations"] = [
                    f"🎯 Ton émotionnel cible : {_interpret_polarity(avg_sentiment)} (polarity: {avg_sentiment:.2f})",
                    f"📖 Lisibilité cible : {avg_readability:.0f}/100 ({_interpret_readability(avg_readability)})",
                    f"💡 Aligner votre contenu sur ces standards pour maximiser vos chances de ranking dans le top 3"
                ]

        return {
            "corpus_summary": {
                "total_pages": len(payload.pages),
                "processed": len(results),
                "query": payload.query,
                "analysis_type": "adaptive_serp_corpus_analysis_with_linguistics"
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
            "linguistic_serp_analysis": corpus_linguistic_patterns,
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
    """Génère un guide de rédaction avec guidelines linguistiques basées sur le top 3 SERP"""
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
    
    # Récupération données linguistiques
    linguistic_serp = c.get("linguistic_serp_analysis", {})
    top3_linguistic = linguistic_serp.get("top3_averages", {})

    page_guide = _pick_page_result_for_url(c, payload.url)
    wordcount_current = page_guide.get("content_analysis", {}).get("word_count", 0)
    top_entities_page = page_guide.get("content_analysis", {}).get("top_entities", [])[:5]
    page_recos = page_guide.get("recommendations", [])

    h1 = payload.page_title or (query.capitalize() if query else "Guide complet")
    outline = _choose_outline(sem_field, rec_entities or top_entities_page, payload.max_h2)

    meta_title = _mk_meta_title(h1, payload.brand_name)
    meta_desc  = _mk_meta_desc(query or h1, f"{domain} • {payload.target_audience}")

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
          "a": f"Répondez simplement, puis détaillez {k} avec un exemple concret, un chiffre ou un mini-cas."
        })

    schema_type = "FAQPage" if faq else "Article"

    sections = []
    for idx, h2 in enumerate(outline, 1):
        sections.append({
          "id": idx,
          "h2": h2,
          "keypoints": [
             f"Inclure la requête ou un synonyme dans l'intro de section",
             f"Intégrer 1–2 entités pertinentes ({', '.join(rec_entities[:3])})",
             f"Illustrer avec 1 exemple, 1 donnée, 1 mini-liste"
          ],
          "supporting_terms": sem_field[(idx-1)*2: idx*2] + tech_terms[:2]
        })

    visuals = [
      {"type":"diagramme", "alt": f"Processus {query}", "where":"Section Méthodologie"},
      {"type":"tableau comparatif", "alt": f"Comparatif options {query}", "where":"Section Bénéfices"}
    ]

    # Guidelines linguistiques basées sur le top 3 SERP
    linguistic_guidelines = {}
    if top3_linguistic:
        linguistic_guidelines = {
            "tone_target": {
                "polarity_range": [
                    round(top3_linguistic.get('sentiment_polarity', 0) - 0.1, 2),
                    round(top3_linguistic.get('sentiment_polarity', 0) + 0.1, 2)
                ],
                "interpretation": top3_linguistic.get('sentiment_interpretation', 'modérément positif'),
                "recommendation": "Adopter un ton similaire au top 3 SERP pour maximiser l'alignement avec l'intention de recherche"
            },
            "readability_target": {
                "score_range": [
                    int(top3_linguistic.get('readability_score', 70) - 5),
                    int(top3_linguistic.get('readability_score', 70) + 5)
                ],
                "interpretation": top3_linguistic.get('readability_interpretation', 'accessible'),
                "recommendation": f"Viser une lisibilité autour de {top3_linguistic.get('readability_score', 70):.0f}/100"
            },
            "writing_tips": [
                f"Longueur phrases : 15-20 mots (détectée chez les top performers)",
                f"Ton émotionnel : {top3_linguistic.get('sentiment_interpretation', 'modérément positif')}",
                "Introduction : empathique + promesse claire dans les 200 premiers mots",
                "Structure : varier la longueur des phrases pour maintenir l'engagement"
            ]
        }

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
          "objectif": "160–190 mots, placer la requête, 2 entités spécialisées, promesse + plan."
        },
        "entities_prioritaires": (rec_entities or top_entities_page)[:8],
        "champ_lexical": sem_field[:15],
        "termes_techniques": tech_terms[:10],
        "opportunites_rares": rare[:5]
      },
      "linguistic_guidelines": linguistic_guidelines,
      "outline": sections,
      "internal_linking": {
        "model_sentence": "Phrase 1. {ANCHOR}. Phrase 3.",
        "links": internal_links
      },
      "faq": faq,
      "schema_org": {
        "recommended": schema_type,
        "notes": "Générer JSON-LD en sortie de rédaction"
      },
      "visuals": visuals,
      "page_specific_recos": page_recos
    }

    md = [f"# {guide['brief']['h1']}",
          f"_Requête cible_ : **{guide['brief']['target_query']}**  \n_Tonalité_ : {payload.tone}  \n_Domaine_ : {domain}",
          f"\n**Title** : {guide['brief']['meta_title']}\n**Meta description** : {guide['brief']['meta_description']}",
          f"\n**Objectif 200 premiers mots** : {guide['brief']['first_200_words']['objectif']}  \n**Densité cible** : {dens_min}–{dens_max}%"]
    
    if linguistic_guidelines:
        md.append("\n## 📝 Guidelines linguistiques (basées sur le top 3 SERP)")
        md.append(f"- **Ton émotionnel** : {linguistic_guidelines['tone_target']['interpretation']}")
        md.append(f"- **Lisibilité cible** : {linguistic_guidelines['readability_target']['score_range'][0]}-{linguistic_guidelines['readability_target']['score_range'][1]}/100")
        for tip in linguistic_guidelines.get('writing_tips', []):
            md.append(f"- {tip}")
    
    md.append("\n## Plan proposé")
    for s in guide["outline"]:
        md.append(f"### {s['h2']}\n- Points clés : " + "; ".join(s["keypoints"]) +
                  f"\n- Termes d'appui : {', '.join(s['supporting_terms'])}")
    md.append("\n## Maillage interne (modèle 3 phrases)")
    for l in guide["internal_linking"]["links"]:
        md.append(f"- **Ancre** : {l['anchor']} — {l['sentence_before']} {l['sentence_link']}. {l['sentence_after']}")
    if guide["faq"]:
        md.append("\n## FAQ")
        for qa in guide["faq"]:
            md.append(f"**Q. {qa['q']}**\n\n{qa['a']}\n")
    md.append("\n## Schéma.org recommandé\n- " + guide["schema_org"]["recommended"])
    if guide["page_specific_recos"]:
        md.append("\n## Recos rapides (page actuelle)\n- " + "\n- ".join(guide["page_specific_recos"]))
    guide_markdown = "\n\n".join(md)

    return {
      "guide": guide,
      "markdown": guide_markdown
    }
