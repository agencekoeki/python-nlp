"""
Module d'analyse linguistique avancée pour le SEO
- Analyse des sentiments (ton émotionnel)
- Analyse du niveau de langue (lisibilité, complexité)
"""

import re
from typing import Dict, List, Optional
from collections import Counter
import numpy as np

# Librairies pour sentiment
try:
    from transformers import pipeline
    # Modèle multilingue pour le français
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment",
        top_k=None
    )
    HAS_SENTIMENT = True
except Exception as e:
    print(f"⚠️ Sentiment analysis non disponible: {e}")
    HAS_SENTIMENT = False

# Librairies pour lisibilité
try:
    import textstat
    textstat.set_lang("fr")
    HAS_TEXTSTAT = True
except ImportError:
    print("⚠️ textstat non disponible (pip install textstat)")
    HAS_TEXTSTAT = False


# ============================================================================
# ANALYSE DES SENTIMENTS
# ============================================================================

def analyze_sentiment_advanced(text: str, sample_size: int = 512) -> Dict:
    """
    Analyse le sentiment du texte avec un modèle transformer
    
    Returns:
        - sentiment_global: dominant (positive/negative/neutral)
        - score: confiance du sentiment dominant
        - distribution: répartition des sentiments
        - tone_recommendation: conseil SEO basé sur le sentiment
    """
    if not HAS_SENTIMENT or not text.strip():
        return _fallback_sentiment()
    
    try:
        # Découper en chunks pour les longs textes (transformers = max 512 tokens)
        chunks = _split_text_chunks(text, sample_size)
        sentiments = []
        
        for chunk in chunks[:10]:  # Max 10 chunks pour performance
            result = sentiment_pipeline(chunk[:512])
            if result and len(result) > 0:
                # Format: [{'label': '5 stars', 'score': 0.8}, ...]
                sentiments.extend(result[0])
        
        if not sentiments:
            return _fallback_sentiment()
        
        # Convertir les labels en sentiment (1-5 stars → negative/neutral/positive)
        sentiment_scores = {
            'very_negative': 0,
            'negative': 0,
            'neutral': 0,
            'positive': 0,
            'very_positive': 0
        }
        
        for s in sentiments:
            label = s['label'].lower()
            score = s['score']
            
            if '1 star' in label:
                sentiment_scores['very_negative'] += score
            elif '2 star' in label:
                sentiment_scores['negative'] += score
            elif '3 star' in label:
                sentiment_scores['neutral'] += score
            elif '4 star' in label:
                sentiment_scores['positive'] += score
            elif '5 star' in label:
                sentiment_scores['very_positive'] += score
        
        # Normaliser
        total = sum(sentiment_scores.values())
        if total > 0:
            for k in sentiment_scores:
                sentiment_scores[k] = round(sentiment_scores[k] / total, 3)
        
        # Déterminer le sentiment dominant
        dominant = max(sentiment_scores, key=sentiment_scores.get)
        
        # Score de positivité global (-1 à +1)
        polarity = (
            sentiment_scores['very_positive'] * 1.0 +
            sentiment_scores['positive'] * 0.5 +
            sentiment_scores['neutral'] * 0.0 +
            sentiment_scores['negative'] * -0.5 +
            sentiment_scores['very_negative'] * -1.0
        )
        
        return {
            'sentiment_dominant': dominant,
            'polarity_score': round(polarity, 3),  # -1 (très négatif) à +1 (très positif)
            'confidence': round(sentiment_scores[dominant], 3),
            'distribution': sentiment_scores,
            'tone_classification': _classify_tone_for_seo(polarity),
            'seo_recommendations': _sentiment_seo_recommendations(polarity, dominant)
        }
        
    except Exception as e:
        print(f"Erreur analyse sentiment: {e}")
        return _fallback_sentiment()


def _fallback_sentiment() -> Dict:
    """Analyse de sentiment simplifiée (fallback)"""
    return {
        'sentiment_dominant': 'neutral',
        'polarity_score': 0.0,
        'confidence': 0.0,
        'distribution': {},
        'tone_classification': 'neutral_informative',
        'seo_recommendations': ['Installer transformers pour analyse précise: pip install transformers torch']
    }


def _classify_tone_for_seo(polarity: float) -> str:
    """Classifie le ton pour des recommandations SEO"""
    if polarity >= 0.5:
        return "enthusiastic_positive"  # Bon pour pages produit/service
    elif polarity >= 0.2:
        return "moderately_positive"    # Bon pour pages institutionnelles
    elif polarity >= -0.2:
        return "neutral_informative"    # Bon pour contenu éducatif
    elif polarity >= -0.5:
        return "empathetic_problem"     # Bon pour pages "problème/solution"
    else:
        return "negative_warning"       # Attention : peut nuire à l'engagement


def _sentiment_seo_recommendations(polarity: float, dominant: str) -> List[str]:
    """Génère des recommandations SEO basées sur le sentiment"""
    recommendations = []
    
    if polarity > 0.6:
        recommendations.append("✅ Ton très positif : excellent pour pages commerciales")
    elif polarity > 0.3:
        recommendations.append("✅ Ton modérément positif : bon équilibre crédibilité/engagement")
    elif -0.2 <= polarity <= 0.2:
        recommendations.append("ℹ️ Ton neutre : adapté au contenu informatif/éducatif")
    elif polarity < -0.3:
        recommendations.append("⚠️ Ton négatif : risque d'impact sur engagement. Ajouter solutions/espoir")
    
    # Recommandations par section
    recommendations.append("💡 Conseil : intro empathique + corps factuel + conclusion motivante")
    
    return recommendations


def analyze_sentiment_by_sections(text: str, sections: List[str]) -> Dict:
    """
    Analyse le sentiment de différentes sections de la page
    Utile pour vérifier la cohérence émotionnelle du contenu
    """
    if not HAS_SENTIMENT:
        return {'error': 'sentiment_analysis_unavailable'}
    
    section_sentiments = []
    
    for i, section_text in enumerate(sections, 1):
        if len(section_text.strip()) < 20:
            continue
        
        analysis = analyze_sentiment_advanced(section_text)
        section_sentiments.append({
            'section_number': i,
            'polarity': analysis['polarity_score'],
            'tone': analysis['tone_classification'],
            'preview': section_text[:50] + '...' if len(section_text) > 50 else section_text
        })
    
    # Calculer la variance émotionnelle (trop de variation = manque de cohérence)
    if section_sentiments:
        polarities = [s['polarity'] for s in section_sentiments]
        emotional_variance = np.var(polarities) if len(polarities) > 1 else 0.0
        
        return {
            'sections': section_sentiments,
            'emotional_variance': round(emotional_variance, 3),
            'consistency_score': round(1.0 - min(emotional_variance, 1.0), 3),  # 0-1
            'recommendation': _consistency_recommendation(emotional_variance)
        }
    
    return {'sections': [], 'emotional_variance': 0.0, 'consistency_score': 1.0}


def _consistency_recommendation(variance: float) -> str:
    """Recommandation sur la cohérence émotionnelle"""
    if variance < 0.1:
        return "✅ Cohérence émotionnelle excellente"
    elif variance < 0.3:
        return "✓ Cohérence émotionnelle acceptable"
    else:
        return "⚠️ Variations émotionnelles importantes : harmoniser le ton"


# ============================================================================
# ANALYSE DU NIVEAU DE LANGUE
# ============================================================================

def analyze_readability(text: str) -> Dict:
    """
    Analyse complète de la lisibilité et complexité du texte
    
    Métriques clés :
    - Flesch Reading Ease (0-100, plus haut = plus facile)
    - Gunning Fog Index (années scolarité nécessaires)
    - Longueur moyenne phrases/mots
    - Complexité lexicale
    """
    
    if not text.strip():
        return {'error': 'empty_text'}
    
    # Nettoyage
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Métriques de base (toujours disponibles)
    base_metrics = _calculate_base_readability(text)
    
    # Métriques avancées (si textstat disponible)
    if HAS_TEXTSTAT:
        advanced_metrics = _calculate_advanced_readability(text)
    else:
        advanced_metrics = {
            'note': 'Installer textstat pour métriques avancées: pip install textstat'
        }
    
    # Score global de lisibilité (0-100)
    readability_score = _calculate_overall_readability_score(base_metrics, advanced_metrics)
    
    # Niveau de langue détecté
    language_level = _classify_language_level(readability_score, base_metrics)
    
    return {
        'readability_score': readability_score,  # 0-100 (100 = très facile)
        'language_level': language_level,
        'base_metrics': base_metrics,
        'advanced_metrics': advanced_metrics,
        'seo_recommendations': _readability_seo_recommendations(
            readability_score, 
            language_level,
            base_metrics
        )
    }


def _calculate_base_readability(text: str) -> Dict:
    """Calcule les métriques de base (sans dépendances externes)"""
    
    # Comptage mots
    words = re.findall(r'\b\w+(?:[-'']\w+)*\b', text, flags=re.UNICODE)
    word_count = len(words)
    
    # Comptage phrases (approximatif)
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    sentence_count = len(sentences)
    
    # Comptage caractères
    char_count = len(''.join(words))
    
    if word_count == 0:
        return {'error': 'no_words'}
    
    # Longueurs moyennes
    avg_word_length = char_count / word_count
    avg_sentence_length = word_count / max(sentence_count, 1)
    
    # Mots complexes (>3 syllabes, approximation simple)
    complex_words = [w for w in words if _count_syllables_approx(w) > 3]
    complex_word_ratio = len(complex_words) / word_count
    
    # Mots longs (>6 lettres)
    long_words = [w for w in words if len(w) > 6]
    long_word_ratio = len(long_words) / word_count
    
    # Diversité lexicale (Type-Token Ratio)
    unique_words = set(w.lower() for w in words)
    lexical_diversity = len(unique_words) / word_count
    
    # Distribution longueur des phrases
    sentence_lengths = [len(re.findall(r'\b\w+\b', s)) for s in sentences]
    sentence_length_variance = np.var(sentence_lengths) if len(sentence_lengths) > 1 else 0
    
    return {
        'word_count': word_count,
        'sentence_count': sentence_count,
        'avg_word_length': round(avg_word_length, 2),
        'avg_sentence_length': round(avg_sentence_length, 1),
        'complex_word_ratio': round(complex_word_ratio, 3),
        'long_word_ratio': round(long_word_ratio, 3),
        'lexical_diversity': round(lexical_diversity, 3),
        'sentence_length_variance': round(sentence_length_variance, 2),
        'sentence_length_distribution': {
            'min': min(sentence_lengths) if sentence_lengths else 0,
            'max': max(sentence_lengths) if sentence_lengths else 0,
            'median': int(np.median(sentence_lengths)) if sentence_lengths else 0
        }
    }


def _calculate_advanced_readability(text: str) -> Dict:
    """Calcule les scores de lisibilité standards (nécessite textstat)"""
    
    try:
        # Scores de lisibilité français
        flesch_score = textstat.flesch_reading_ease(text)
        
        # Gunning Fog (années de scolarité nécessaires)
        gunning_fog = textstat.gunning_fog(text)
        
        # SMOG Index (pour textes longs)
        smog = textstat.smog_index(text) if len(text) > 500 else None
        
        # Coleman-Liau Index
        coleman_liau = textstat.coleman_liau_index(text)
        
        return {
            'flesch_reading_ease': round(flesch_score, 1),  # 0-100
            'gunning_fog_index': round(gunning_fog, 1),     # années scolarité
            'smog_index': round(smog, 1) if smog else None,
            'coleman_liau_index': round(coleman_liau, 1),
            'interpretation': _interpret_flesch_score(flesch_score)
        }
    except Exception as e:
        return {'error': f'textstat_error: {e}'}


def _count_syllables_approx(word: str) -> int:
    """
    Compte approximatif des syllabes (pour français)
    Méthode simple : compte les voyelles consécutives
    """
    word = word.lower()
    vowels = 'aeiouyàâäéèêëïîôùûü'
    syllable_count = 0
    previous_was_vowel = False
    
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not previous_was_vowel:
            syllable_count += 1
        previous_was_vowel = is_vowel
    
    return max(1, syllable_count)  # Au moins 1 syllabe


def _calculate_overall_readability_score(base: Dict, advanced: Dict) -> int:
    """
    Calcule un score global de lisibilité (0-100)
    100 = très facile à lire, 0 = très difficile
    """
    
    if base.get('error'):
        return 0
    
    score = 50  # Base neutre
    
    # Facteurs positifs (facilitent la lecture)
    if base['avg_sentence_length'] <= 15:
        score += 10
    elif base['avg_sentence_length'] <= 20:
        score += 5
    elif base['avg_sentence_length'] > 30:
        score -= 15
    
    if base['avg_word_length'] <= 5:
        score += 10
    elif base['avg_word_length'] > 7:
        score -= 10
    
    if base['complex_word_ratio'] < 0.1:
        score += 15
    elif base['complex_word_ratio'] > 0.25:
        score -= 20
    
    # Variance des phrases (diversité = bon)
    if 20 < base['sentence_length_variance'] < 100:
        score += 5
    elif base['sentence_length_variance'] > 150:
        score -= 5
    
    # Si on a Flesch, on l'utilise
    if 'flesch_reading_ease' in advanced and not advanced.get('error'):
        flesch = advanced['flesch_reading_ease']
        score = int(0.6 * score + 0.4 * flesch)  # Pondération 60/40
    
    return max(0, min(100, score))


def _classify_language_level(score: int, base_metrics: Dict) -> Dict:
    """
    Classifie le niveau de langue pour des recommandations SEO
    """
    
    if score >= 80:
        level = "très_facile"
        grade = "primaire_college"
        audience = "grand_public"
    elif score >= 60:
        level = "facile"
        grade = "lycee"
        audience = "grand_public_educate"
    elif score >= 40:
        level = "moyen"
        grade = "universitaire"
        audience = "professionnels"
    elif score >= 20:
        level = "difficile"
        grade = "specialise"
        audience = "experts"
    else:
        level = "très_difficile"
        grade = "academique"
        audience = "chercheurs"
    
    return {
        'level': level,
        'grade_equivalent': grade,
        'target_audience': audience,
        'accessibility': 'haute' if score >= 60 else 'moyenne' if score >= 40 else 'faible'
    }


def _interpret_flesch_score(score: float) -> str:
    """Interprétation du score Flesch"""
    if score >= 90:
        return "Très facile (11 ans)"
    elif score >= 80:
        return "Facile (12 ans)"
    elif score >= 70:
        return "Assez facile (13 ans)"
    elif score >= 60:
        return "Standard (14-15 ans)"
    elif score >= 50:
        return "Assez difficile (16-17 ans)"
    elif score >= 30:
        return "Difficile (universitaire)"
    else:
        return "Très difficile (académique)"


def _readability_seo_recommendations(score: int, level: Dict, base: Dict) -> List[str]:
    """Génère des recommandations SEO basées sur la lisibilité"""
    
    recommendations = []
    
    # Score global
    if score >= 70:
        recommendations.append("✅ Excellente lisibilité : favorise engagement et temps sur page")
    elif score >= 50:
        recommendations.append("✓ Lisibilité correcte : adaptée à la plupart des audiences")
    elif score >= 30:
        recommendations.append("⚠️ Lisibilité moyenne : peut freiner l'engagement")
    else:
        recommendations.append("❌ Lisibilité faible : risque fort de rebond")
    
    # Longueur des phrases
    if base.get('avg_sentence_length', 0) > 25:
        recommendations.append(
            f"📉 Phrases trop longues ({base['avg_sentence_length']:.1f} mots/phrase). "
            "Cible : 15-20 mots"
        )
    
    # Complexité lexicale
    if base.get('complex_word_ratio', 0) > 0.2:
        recommendations.append(
            f"🔤 Vocabulaire complexe ({base['complex_word_ratio']*100:.1f}% mots complexes). "
            "Simplifier ou expliquer"
        )
    
    # Variété des phrases
    if base.get('sentence_length_variance', 0) < 10:
        recommendations.append("📝 Varier la longueur des phrases pour meilleur rythme")
    
    # Audience cible
    audience = level.get('target_audience', 'inconnu')
    if audience == 'grand_public':
        recommendations.append("🎯 Niveau adapté au grand public B2C")
    elif audience == 'professionnels':
        recommendations.append("🎯 Niveau adapté aux professionnels B2B")
    elif audience == 'experts':
        recommendations.append("⚠️ Niveau expert : limité à une audience technique")
    
    return recommendations


# ============================================================================
# ANALYSE COMBINÉE (200 PREMIERS MOTS)
# ============================================================================

def analyze_first_200_words_linguistic(text: str) -> Dict:
    """
    Analyse linguistique spécifique des 200 premiers mots
    Crucial pour l'engagement et le SEO
    """
    
    words = re.findall(r'\S+', text)
    first_200_text = ' '.join(words[:200])
    
    if len(words) < 50:
        return {'error': 'text_too_short', 'word_count': len(words)}
    
    # Sentiment des 200 premiers mots
    sentiment_200 = analyze_sentiment_advanced(first_200_text)
    
    # Lisibilité des 200 premiers mots
    readability_200 = analyze_readability(first_200_text)
    
    # Engagement score (combinaison sentiment + lisibilité)
    engagement_score = _calculate_engagement_score(sentiment_200, readability_200)
    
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
        'engagement_score': engagement_score,  # 0-100
        'seo_critical_recommendations': _first_200_critical_recommendations(
            sentiment_200, 
            readability_200, 
            engagement_score
        )
    }


def _calculate_engagement_score(sentiment: Dict, readability: Dict) -> int:
    """
    Score d'engagement des 200 premiers mots (0-100)
    Combine sentiment et lisibilité
    """
    
    # Lisibilité (50% du score)
    readability_score = readability.get('readability_score', 50)
    
    # Sentiment (50% du score)
    # Pour l'intro, légèrement positif ou empathique = bon
    polarity = sentiment.get('polarity_score', 0)
    
    if -0.2 <= polarity <= 0.6:  # Zone idéale
        sentiment_score = 100
    elif polarity > 0.6:  # Trop positif = suspect
        sentiment_score = 70
    elif polarity < -0.5:  # Trop négatif = rebutant
        sentiment_score = 40
    else:
        sentiment_score = 60
    
    return int(0.5 * readability_score + 0.5 * sentiment_score)


def _first_200_critical_recommendations(sentiment: Dict, readability: Dict, engagement: int) -> List[str]:
    """Recommandations critiques pour les 200 premiers mots"""
    
    recommendations = []
    
    if engagement >= 80:
        recommendations.append("✅ EXCELLENT : Introduction engageante et accessible")
    elif engagement >= 60:
        recommendations.append("✓ BON : Introduction correcte, marge d'amélioration")
    elif engagement >= 40:
        recommendations.append("⚠️ MOYEN : Introduction à optimiser")
    else:
        recommendations.append("❌ CRITIQUE : Introduction peu engageante, révision nécessaire")
    
    # Priorités d'optimisation
    polarity = sentiment.get('polarity_score', 0)
    read_score = readability.get('readability_score', 0)
    
    if read_score < 50:
        recommendations.append("🔴 PRIORITÉ : Simplifier les 200 premiers mots (trop complexes)")
    
    if polarity < -0.3:
        recommendations.append("🔴 PRIORITÉ : Ton trop négatif en intro, ajouter de l'espoir/solutions")
    
    if polarity > 0.7:
        recommendations.append("⚠️ Attention : Ton très positif en intro, vérifier crédibilité")
    
    return recommendations


# ============================================================================
# HELPERS
# ============================================================================

def _split_text_chunks(text: str, chunk_size: int = 500) -> List[str]:
    """Découpe le texte en chunks pour les modèles avec limite de tokens"""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size):
        chunk = ' '.join(words[i:i + chunk_size])
        chunks.append(chunk)
    
    return chunks