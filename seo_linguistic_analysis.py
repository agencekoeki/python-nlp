"""
Module d'analyse linguistique avancée pour le SEO (100% local)
- Analyse des sentiments (CamemBERT français)
- Analyse sémantique (pertinence query/contenu)
- Lisibilité (métriques françaises LIX, Kandel & Moles)
- Topic coverage (complétude du contenu)
- Structure éditoriale
"""

import re
from typing import Dict, List, Optional, Tuple
from collections import Counter
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Librairies pour sentiment (français)
try:
    from transformers import pipeline
    # CamemBERT spécialisé pour le sentiment français
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="cmarkea/distilcamembert-base-sentiment",
        device=-1  # CPU, change à 0 pour GPU
    )
    HAS_SENTIMENT = True
except Exception as e:
    print(f"⚠️ CamemBERT sentiment non disponible: {e}")
    print("   Fallback sur modèle multilingue...")
    try:
        sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model="nlptown/bert-base-multilingual-uncased-sentiment",
            top_k=None
        )
        HAS_SENTIMENT = True
    except:
        HAS_SENTIMENT = False

# Embeddings sémantiques (multilingue)
try:
    from sentence_transformers import SentenceTransformer
    # Modèle compact et performant pour le français
    semantic_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    HAS_SEMANTIC = True
except Exception as e:
    print(f"⚠️ Sentence-transformers non disponible: {e}")
    HAS_SEMANTIC = False

# spaCy pour analyse structurelle
try:
    import spacy
    nlp_analysis = spacy.load("fr_core_news_lg")
    HAS_SPACY = True
except Exception as e:
    print(f"⚠️ spaCy français non disponible: {e}")
    HAS_SPACY = False


# ============================================================================
# ANALYSE DES SENTIMENTS (CamemBERT français)
# ============================================================================

def analyze_sentiment_advanced(text: str, sample_size: int = 512) -> Dict:
    """
    Analyse le sentiment avec CamemBERT (optimisé français)
    
    Returns:
        - sentiment_dominant: positive/negative/neutral
        - polarity_score: -1 à +1
        - confidence: niveau de confiance
        - distribution: répartition des sentiments
    """
    if not HAS_SENTIMENT or not text.strip():
        return _fallback_sentiment()
    
    try:
        chunks = _split_text_chunks(text, sample_size)
        sentiments = []
        
        for chunk in chunks[:10]:
            result = sentiment_pipeline(chunk[:512])
            if result and len(result) > 0:
                sentiments.append(result[0] if isinstance(result, list) else result)
        
        if not sentiments:
            return _fallback_sentiment()
        
        # Agréger les résultats
        sentiment_scores = _aggregate_sentiment_scores(sentiments)
        dominant = max(sentiment_scores, key=sentiment_scores.get)
        
        # Calculer polarité (-1 à +1)
        polarity = _calculate_polarity(sentiment_scores)
        
        return {
            'sentiment_dominant': dominant,
            'polarity_score': round(polarity, 3),
            'confidence': round(sentiment_scores[dominant], 3),
            'distribution': sentiment_scores,
            'tone_classification': _classify_tone_for_seo(polarity),
            'seo_recommendations': _sentiment_seo_recommendations(polarity, dominant)
        }
        
    except Exception as e:
        print(f"Erreur analyse sentiment: {e}")
        return _fallback_sentiment()


def _aggregate_sentiment_scores(sentiments: List[Dict]) -> Dict:
    """Agrège les scores de sentiment de CamemBERT"""
    scores = {'negative': 0, 'neutral': 0, 'positive': 0}
    
    for s in sentiments:
        label = s.get('label', '').lower()
        score = s.get('score', 0)
        
        if any(x in label for x in ['1 star', '2 star', 'negative', 'neg']):
            scores['negative'] += score
        elif any(x in label for x in ['3 star', 'neutral', 'neu']):
            scores['neutral'] += score
        elif any(x in label for x in ['4 star', '5 star', 'positive', 'pos']):
            scores['positive'] += score
    
    # Normaliser
    total = sum(scores.values())
    if total > 0:
        for k in scores:
            scores[k] = round(scores[k] / total, 3)
    
    return scores


def _calculate_polarity(scores: Dict) -> float:
    """Calcule la polarité globale (-1 à +1)"""
    return scores.get('positive', 0) - scores.get('negative', 0)


def _fallback_sentiment() -> Dict:
    return {
        'sentiment_dominant': 'neutral',
        'polarity_score': 0.0,
        'confidence': 0.0,
        'distribution': {},
        'tone_classification': 'neutral_informative',
        'seo_recommendations': ['Installer transformers pour analyse: pip install transformers']
    }


def _classify_tone_for_seo(polarity: float) -> str:
    """Classifie le ton pour recommandations SEO"""
    if polarity >= 0.5:
        return "enthusiastic_positive"
    elif polarity >= 0.2:
        return "moderately_positive"
    elif polarity >= -0.2:
        return "neutral_informative"
    elif polarity >= -0.5:
        return "empathetic_problem"
    else:
        return "negative_warning"


def _sentiment_seo_recommendations(polarity: float, dominant: str) -> List[str]:
    """Recommandations SEO basées sur le sentiment"""
    recommendations = []
    
    if polarity > 0.6:
        recommendations.append("✅ Ton très positif : excellent pour pages commerciales")
    elif polarity > 0.3:
        recommendations.append("✅ Ton modéré positif : bon équilibre crédibilité/engagement")
    elif -0.2 <= polarity <= 0.2:
        recommendations.append("ℹ️ Ton neutre : adapté au contenu informatif")
    elif polarity < -0.3:
        recommendations.append("⚠️ Ton négatif : ajouter solutions/espoir")
    
    recommendations.append("💡 Structure idéale : intro empathique + corps factuel + conclusion motivante")
    
    return recommendations


# ============================================================================
# ANALYSE SÉMANTIQUE (pertinence query/contenu)
# ============================================================================

def analyze_semantic_relevance(text: str, query: Optional[str] = None) -> Dict:
    """
    Analyse la pertinence sémantique entre le contenu et la requête
    Utilise des embeddings pour mesurer la similarité
    """
    if not HAS_SEMANTIC or not query or not text.strip():
        return {
            'relevance_score': 0.0,
            'is_relevant': False,
            'recommendation': 'Query manquante ou analyse sémantique non disponible'
        }
    
    try:
        # Embeddings
        query_embedding = semantic_model.encode([query])
        
        # Analyser l'intro (crucial pour SEO)
        intro_text = ' '.join(text.split()[:100])
        intro_embedding = semantic_model.encode([intro_text])
        
        # Analyser le corps complet
        body_text = text[:2000]  # Premiers 2000 chars
        body_embedding = semantic_model.encode([body_text])
        
        # Similarités
        intro_similarity = cosine_similarity(query_embedding, intro_embedding)[0][0]
        body_similarity = cosine_similarity(query_embedding, body_embedding)[0][0]
        
        # Score pondéré (intro compte plus)
        relevance_score = 0.6 * intro_similarity + 0.4 * body_similarity
        
        return {
            'relevance_score': round(relevance_score, 3),
            'intro_relevance': round(intro_similarity, 3),
            'body_relevance': round(body_similarity, 3),
            'is_relevant': relevance_score >= 0.6,
            'recommendation': _semantic_recommendation(relevance_score, intro_similarity)
        }
        
    except Exception as e:
        print(f"Erreur analyse sémantique: {e}")
        return {'error': str(e)}


def _semantic_recommendation(relevance: float, intro_rel: float) -> str:
    """Recommandation basée sur la pertinence sémantique"""
    if relevance >= 0.75:
        return "✅ Excellente pertinence sémantique"
    elif relevance >= 0.6:
        return "✓ Bonne pertinence, contenu aligné avec la requête"
    elif intro_rel < 0.5:
        return "🔴 PRIORITÉ : Réintégrer la requête cible dans l'introduction"
    else:
        return "⚠️ Pertinence moyenne : renforcer les mots-clés sémantiques"


def analyze_topic_coverage(text: str, query: Optional[str] = None) -> Dict:
    """
    Analyse la complétude du contenu (couvre-t-il les sous-topics attendus ?)
    """
    if not HAS_SEMANTIC or not query:
        return {'coverage_score': 0, 'note': 'Query manquante'}
    
    try:
        # Extraire les topics principaux attendus (extraction simple)
        expected_topics = _extract_expected_topics(query)
        
        # Vérifier leur présence dans le texte
        covered_topics = []
        text_lower = text.lower()
        
        for topic in expected_topics:
            if topic.lower() in text_lower:
                covered_topics.append(topic)
        
        coverage_rate = len(covered_topics) / len(expected_topics) if expected_topics else 0
        
        return {
            'coverage_score': round(coverage_rate * 100),
            'expected_topics_count': len(expected_topics),
            'covered_topics_count': len(covered_topics),
            'missing_topics': [t for t in expected_topics if t not in covered_topics],
            'recommendation': _coverage_recommendation(coverage_rate)
        }
        
    except Exception as e:
        print(f"Erreur topic coverage: {e}")
        return {'error': str(e)}


def _extract_expected_topics(query: str) -> List[str]:
    """
    Extraction simple des topics attendus basée sur la requête
    Pour une approche avancée, utiliser un modèle de question-answering
    """
    topics = [query]
    
    # Ajouter des variations communes
    words = query.lower().split()
    
    # Topics standards pour tout contenu
    common_topics = ['comment', 'pourquoi', 'avantages', 'fonctionnement', 'utilisation']
    topics.extend([f"{query} {t}" for t in common_topics])
    
    # Si c'est un produit/service, ajouter prix, comparaison
    if any(w in words for w in ['logiciel', 'outil', 'service', 'solution']):
        topics.extend([f"{query} prix", f"{query} tarif", f"{query} gratuit"])
    
    return topics[:10]  # Top 10


def _coverage_recommendation(rate: float) -> str:
    """Recommandation basée sur le taux de couverture"""
    if rate >= 0.8:
        return "✅ Excellente couverture des topics"
    elif rate >= 0.6:
        return "✓ Bonne couverture, quelques topics manquants"
    elif rate >= 0.4:
        return "⚠️ Couverture moyenne : enrichir avec sous-topics manquants"
    else:
        return "🔴 PRIORITÉ : Contenu incomplet, ajouter sections manquantes"


# ============================================================================
# LISIBILITÉ (métriques françaises)
# ============================================================================

def analyze_readability(text: str) -> Dict:
    """
    Analyse de lisibilité avec métriques FRANÇAISES (LIX, Kandel & Moles)
    """
    if not text.strip():
        return {'error': 'empty_text'}
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Métriques de base
    base_metrics = _calculate_base_readability(text)
    
    if base_metrics.get('error'):
        return {
            'readability_score': 0,
            'language_level': _classify_language_level(0, base_metrics),
            'base_metrics': base_metrics,
            'seo_recommendations': ["❌ Impossible d'analyser le texte"]
        }
    
    # Métriques françaises
    french_metrics = _calculate_french_readability(base_metrics, text)
    
    # Score global (basé sur LIX)
    readability_score = _lix_to_score(french_metrics['lix_score'])
    
    # Niveau de langue
    language_level = _classify_language_level(readability_score, base_metrics)
    
    return {
        'readability_score': readability_score,
        'language_level': language_level,
        'base_metrics': base_metrics,
        'french_metrics': french_metrics,
        'seo_recommendations': _readability_seo_recommendations(
            readability_score,
            language_level,
            base_metrics,
            french_metrics
        )
    }


def _calculate_base_readability(text: str) -> Dict:
    """Métriques de base"""
    words = re.findall(r'\b[\w]+(?:[-\'\'\u2019]\w+)*\b', text, flags=re.UNICODE)
    word_count = len(words)
    
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    sentence_count = len(sentences)
    
    if word_count == 0:
        return {'error': 'no_words'}
    
    char_count = len(''.join(words))
    avg_word_length = char_count / word_count
    avg_sentence_length = word_count / max(sentence_count, 1)
    
    # Mots longs (>6 lettres - critère français)
    long_words = [w for w in words if len(w) > 6]
    long_word_ratio = len(long_words) / word_count
    
    # Diversité lexicale
    unique_words = set(w.lower() for w in words)
    lexical_diversity = len(unique_words) / word_count
    
    # Variance longueur phrases
    sentence_lengths = [len(re.findall(r'\b\w+\b', s)) for s in sentences]
    sentence_length_variance = np.var(sentence_lengths) if len(sentence_lengths) > 1 else 0
    
    return {
        'word_count': word_count,
        'sentence_count': sentence_count,
        'avg_word_length': round(avg_word_length, 2),
        'avg_sentence_length': round(avg_sentence_length, 1),
        'long_word_ratio': round(long_word_ratio, 3),
        'lexical_diversity': round(lexical_diversity, 3),
        'sentence_length_variance': round(sentence_length_variance, 2)
    }


def _calculate_french_readability(base: Dict, text: str) -> Dict:
    """
    Calcule les métriques de lisibilité FRANÇAISES
    
    LIX (Läsbarhetsindex) : Adapté au français
    Score = (mots / phrases) + (100 × mots_longs / mots)
    
    < 30 = Très facile (enfants)
    30-40 = Facile (grand public)
    40-50 = Moyen (lycée/universitaire)
    50-60 = Difficile (spécialisé)
    > 60 = Très difficile (académique)
    """
    
    word_count = base['word_count']
    sentence_count = base['sentence_count']
    long_word_ratio = base['long_word_ratio']
    
    # LIX score
    lix = (word_count / sentence_count) + (100 * long_word_ratio)
    
    # Indice de Kandel & Moles (français)
    # Basé sur longueur moyenne des mots
    kandel_moles = base['avg_word_length'] * 9.5
    
    return {
        'lix_score': round(lix, 1),
        'lix_interpretation': _interpret_lix(lix),
        'kandel_moles_index': round(kandel_moles, 1),
        'recommended_for': 'français natif'
    }


def _interpret_lix(lix: float) -> str:
    """Interprétation du score LIX"""
    if lix < 30:
        return "Très facile (enfants 8-11 ans)"
    elif lix < 40:
        return "Facile (grand public)"
    elif lix < 50:
        return "Moyen (lycée/université)"
    elif lix < 60:
        return "Difficile (spécialisé)"
    else:
        return "Très difficile (académique)"


def _lix_to_score(lix: float) -> int:
    """Convertit LIX en score 0-100"""
    # LIX inversé : plus c'est bas, mieux c'est
    if lix < 30:
        return 90
    elif lix < 40:
        return 75
    elif lix < 50:
        return 55
    elif lix < 60:
        return 35
    else:
        return 15


def _classify_language_level(score: int, base_metrics: Dict) -> Dict:
    """Classifie le niveau de langue"""
    if score >= 80:
        level, grade, audience = "très_facile", "primaire_college", "grand_public"
    elif score >= 60:
        level, grade, audience = "facile", "lycee", "grand_public_educate"
    elif score >= 40:
        level, grade, audience = "moyen", "universitaire", "professionnels"
    elif score >= 20:
        level, grade, audience = "difficile", "specialise", "experts"
    else:
        level, grade, audience = "très_difficile", "academique", "chercheurs"
    
    return {
        'level': level,
        'grade_equivalent': grade,
        'target_audience': audience,
        'accessibility': 'haute' if score >= 60 else 'moyenne' if score >= 40 else 'faible'
    }


def _readability_seo_recommendations(score: int, level: Dict, base: Dict, french: Dict) -> List[str]:
    """Recommandations SEO basées sur lisibilité"""
    recommendations = []
    
    # Score global
    if score >= 70:
        recommendations.append("✅ Excellente lisibilité : favorise engagement")
    elif score >= 50:
        recommendations.append("✓ Lisibilité correcte pour l'audience cible")
    elif score >= 30:
        recommendations.append("⚠️ Lisibilité moyenne : simplifier")
    else:
        recommendations.append("❌ Lisibilité faible : révision nécessaire")
    
    # LIX spécifique
    lix = french.get('lix_score', 0)
    if lix > 55:
        recommendations.append(f"📉 Score LIX élevé ({lix}) : raccourcir phrases et mots")
    
    # Longueur phrases
    if base.get('avg_sentence_length', 0) > 25:
        recommendations.append(f"✂️ Phrases trop longues ({base['avg_sentence_length']:.1f} mots). Cible: 15-20")
    
    # Audience
    audience = level.get('target_audience')
    if audience == 'grand_public':
        recommendations.append("🎯 Adapté au B2C grand public")
    elif audience == 'professionnels':
        recommendations.append("🎯 Adapté au B2B professionnel")
    
    return recommendations


# ============================================================================
# ANALYSE DE STRUCTURE
# ============================================================================

def analyze_content_structure(text: str) -> Dict:
    """
    Analyse la structure éditoriale du contenu
    """
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    words = text.split()
    
    # Longueurs paragraphes
    para_lengths = [len(p.split()) for p in paragraphs]
    avg_para_length = np.mean(para_lengths) if para_lengths else 0
    
    # Détection de listes/énumérations
    list_markers = len(re.findall(r'^\s*[-•*]\s', text, re.MULTILINE))
    numbered_lists = len(re.findall(r'^\s*\d+[\.)]\s', text, re.MULTILINE))
    
    return {
        'paragraph_count': len(paragraphs),
        'avg_paragraph_length': round(avg_para_length, 1),
        'has_lists': list_markers > 0 or numbered_lists > 0,
        'list_count': list_markers + numbered_lists,
        'structure_score': _calculate_structure_score(len(paragraphs), avg_para_length, list_markers),
        'recommendations': _structure_recommendations(len(paragraphs), avg_para_length)
    }


def _calculate_structure_score(para_count: int, avg_length: float, lists: int) -> int:
    """Score de qualité de structure (0-100)"""
    score = 50
    
    # Nombre de paragraphes
    if 5 <= para_count <= 15:
        score += 20
    elif para_count < 3:
        score -= 20
    
    # Longueur paragraphes
    if 50 <= avg_length <= 150:
        score += 20
    elif avg_length > 200:
        score -= 15
    
    # Présence de listes
    if lists > 0:
        score += 10
    
    return max(0, min(100, score))


def _structure_recommendations(para_count: int, avg_length: float) -> List[str]:
    """Recommandations structure"""
    recommendations = []
    
    if para_count < 3:
        recommendations.append("📄 Trop peu de paragraphes : aérer le contenu")
    elif para_count > 20:
        recommendations.append("📚 Beaucoup de paragraphes : regrouper par sections")
    
    if avg_length > 200:
        recommendations.append("✂️ Paragraphes trop longs : découper en 100-150 mots")
    elif avg_length < 30:
        recommendations.append("📝 Paragraphes trop courts : développer les idées")
    
    return recommendations if recommendations else ["✅ Structure éditoriale équilibrée"]


# ============================================================================
# ANALYSE 200 PREMIERS MOTS (avec sémantique)
# ============================================================================

def analyze_first_200_words_linguistic(text: str, query: Optional[str] = None) -> Dict:
    """
    Analyse approfondie des 200 premiers mots (zone critique SEO)
    """
    words = re.findall(r'\S+', text)
    first_200_text = ' '.join(words[:200])
    
    if len(words) < 50:
        return {'error': 'text_too_short', 'word_count': len(words)}
    
    # Sentiment
    sentiment_200 = analyze_sentiment_advanced(first_200_text)
    
    # Lisibilité
    readability_200 = analyze_readability(first_200_text)
    
    # Pertinence sémantique (si query fournie)
    semantic_200 = analyze_semantic_relevance(first_200_text, query) if query else {}
    
    # Score d'engagement combiné
    engagement_score = _calculate_engagement_score(
        sentiment_200,
        readability_200,
        semantic_200
    )
    
    return {
        'word_count': min(len(words), 200),
        'sentiment': {
            'polarity': sentiment_200.get('polarity_score', 0),
            'tone': sentiment_200.get('tone_classification', 'unknown')
        },
        'readability': {
            'score': readability_200.get('readability_score', 0),
            'level': readability_200.get('language_level', {}).get('level', 'unknown')
        },
        'semantic_relevance': semantic_200.get('relevance_score', 0),
        'engagement_score': engagement_score,
        'seo_critical_recommendations': _first_200_critical_recommendations(
            sentiment_200,
            readability_200,
            semantic_200,
            engagement_score
        )
    }


def _calculate_engagement_score(sentiment: Dict, readability: Dict, semantic: Dict) -> int:
    """Score d'engagement des 200 premiers mots (0-100)"""
    read_score = readability.get('readability_score', 50)
    polarity = sentiment.get('polarity_score', 0)
    semantic_score = semantic.get('relevance_score', 0.5) * 100 if semantic else 50
    
    # Pondération : 40% lisibilité, 30% sentiment, 30% sémantique
    sentiment_bonus = 100 if -0.2 <= polarity <= 0.6 else 60
    
    return int(0.4 * read_score + 0.3 * sentiment_bonus + 0.3 * semantic_score)


def _first_200_critical_recommendations(
    sentiment: Dict,
    readability: Dict,
    semantic: Dict,
    engagement: int
) -> List[str]:
    """Recommandations critiques pour intro"""
    recommendations = []
    
    if engagement >= 80:
        recommendations.append("✅ EXCELLENT : Introduction optimale")
    elif engagement >= 60:
        recommendations.append("✓ BON : Introduction correcte")
    elif engagement >= 40:
        recommendations.append("⚠️ MOYEN : Introduction à optimiser")
    else:
        recommendations.append("❌ CRITIQUE : Révision nécessaire")
    
    # Priorités
    if readability.get('readability_score', 0) < 50:
        recommendations.append("🔴 Simplifier l'intro (trop complexe)")
    
    if semantic.get('relevance_score', 1) < 0.6:
        recommendations.append("🔴 Intégrer la requête cible dès l'intro")
    
    if sentiment.get('polarity_score', 0) < -0.3:
        recommendations.append("🔴 Ton trop négatif : ajouter de l'espoir")
    
    return recommendations


# ============================================================================
# ANALYSE PAR SECTIONS
# ============================================================================

def analyze_sentiment_by_sections(text: str, sections: Optional[List[str]] = None) -> Dict:
    """Analyse le sentiment par sections pour vérifier cohérence"""
    if not HAS_SENTIMENT:
        return {'error': 'sentiment_unavailable'}
    
    if sections is None:
        sections = [s.strip() for s in re.split(r'\n\s*\n', text) if s.strip() and len(s.strip()) > 50]
        if len(sections) <= 1:
            words = text.split()
            sections = [' '.join(words[i:i+500]) for i in range(0, len(words), 500)]
    
    section_sentiments = []
    for i, section_text in enumerate(sections, 1):
        if len(section_text.strip()) < 20:
            continue
        
        analysis = analyze_sentiment_advanced(section_text)
        section_sentiments.append({
            'section_number': i,
            'polarity': analysis['polarity_score'],
            'tone': analysis['tone_classification'],
            'preview': section_text[:50] + '...'
        })
    
    if section_sentiments:
        polarities = [s['polarity'] for s in section_sentiments]
        variance = np.var(polarities) if len(polarities) > 1 else 0.0
        
        return {
            'sections': section_sentiments,
            'emotional_variance': round(variance, 3),
            'consistency_score': round(1.0 - min(variance, 1.0), 3),
            'recommendation': _consistency_recommendation(variance)
        }
    
    return {'sections': [], 'emotional_variance': 0.0, 'consistency_score': 1.0}


def _consistency_recommendation(variance: float) -> str:
    """Recommandation cohérence émotionnelle"""
    if variance < 0.1:
        return "✅ Cohérence émotionnelle excellente"
    elif variance < 0.3:
        return "✓ Cohérence acceptable"
    else:
        return "⚠️ Variations importantes : harmoniser le ton"


# ============================================================================
# HELPERS
# ============================================================================

def _split_text_chunks(text: str, chunk_size: int = 500) -> List[str]:
    """Découpe le texte en chunks"""
    words = text.split()
    return [' '.join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]