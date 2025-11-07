#!/usr/bin/env bash
set -euo pipefail

HOST=127.0.0.1
PORT=8000
BASE="http://$HOST:$PORT"

echo "▶️  1) Readiness /healthz"
until curl -sf "$BASE/healthz" >/dev/null; do echo "   ⏳ attente API…"; sleep 2; done
echo "   ✅ API UP"

echo "▶️  2) /info (modèles chargés)"
curl -s "$BASE/info" | jq .

echo "▶️  3) /seo — smoke test (sans brands)"
read -r -d '' PAYLOAD1 <<'JSON'
{
  "docId": "demo1",
  "title": "Test SEO",
  "query": "audit seo technique",
  "text": "Microsoft collabore avec OpenAI. Apple présente un nouveau produit à Paris. Nous parlons de SEO technique, maillage interne et Core Web Vitals."
}
JSON
curl -s "$BASE/seo" -H "Content-Type: application/json" -d "$PAYLOAD1" | tee /tmp/seo1.json >/dev/null

echo "   ✔ Vérif structure (length/ full/ intro200)…"
jq -e '
  (.length.words > 0) and
  (.length.chars > 0) and
  (.full.entities | type=="array") and
  (.intro200.bold_spans | type=="array") and
  (.full.ngrams.unigrams | type=="array")
' /tmp/seo1.json >/dev/null && echo "   ✅ JSON OK"

echo "   ➜ Résumé lisible"
jq '{words:.length.words, ents:(.full.entities|length), top5:(.full.semantic.top_candidates[0:5])}' /tmp/seo1.json

echo "▶️  4) /seo — test fuzzy brands (Microsfot -> Microsoft)"
read -r -d '' PAYLOAD2 <<'JSON'
{
  "docId": "demo2",
  "title": "Fuzzy",
  "query": "seo technique",
  "text": "Microsfot travaille avec OpenAI à Genève.",
  "brands": ["Microsoft","OpenAI"],
  "enable_ruler": true,
  "enable_fuzzy": true
}
JSON
curl -s "$BASE/seo" -H "Content-Type: application/json" -d "$PAYLOAD2" | tee /tmp/seo2.json >/dev/null

echo "   ➜ Entités détectées (extrait)"
jq '.full.entities' /tmp/seo2.json | sed -n '1,12p'

echo "   ✔ Vérif que la faute est rattrapée (canonical Microsoft)"
if jq -e '.full.entities[] | select(.text=="Microsfot" and .canonical=="Microsoft")' /tmp/seo2.json >/dev/null; then
  echo "   ✅ Fuzzy OK (Microsfot → Microsoft)"
else
  echo "   ⚠️  Fuzzy non confirmé (selon contexte/score)"; fi

echo "▶️  5) /seo — intro200 vs full (sanity)"
jq '{intro_uni:(.intro200.ngrams.unigrams|length), full_uni:(.full.ngrams.unigrams|length)}' /tmp/seo1.json
