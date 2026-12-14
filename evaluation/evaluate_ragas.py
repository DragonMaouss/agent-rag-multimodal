import os
import re
import sys
import json
import math
import asyncio
import logging
import requests
from datetime import datetime
from dotenv import load_dotenv

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings as RagasHuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    FactualCorrectness,
)

from src.config import settings
from src.auth import create_access_token, USERS_DB

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("ragas_eval")

BASE_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DATASET_PATH = "evaluation/golden_dataset.json"
SAMPLES_CACHE_PATH = "evaluation/ragas_samples_cache.json"
REPORT_PATH = "evaluation/ragas_report.json"

EVAL_USERNAME = os.getenv("EVAL_USERNAME", "admin")
EVAL_PASSWORD = os.getenv("EVAL_PASSWORD", "")

async def _safe_score(coro_factory, metric_name: str, sample_id: int, max_retries: int = 2) -> float | None:
    """Exécute une métrique Ragas sans multiplier les retries sur erreur déterministe."""
    for attempt in range(max_retries):
        try:
            res = await coro_factory()
            val = float(res.value if hasattr(res, "value") else res)
            return None if math.isnan(val) else round(val, 4)
        except Exception as e:
            err_str = str(e)
            if "token repeat limit reached" in err_str or attempt == max_retries - 1:
                logger.warning("Échec métrique '%s' sur test %d : %s", metric_name, sample_id, e)
                return None
            wait_time = 20 * (attempt + 1) if ("429" in err_str or "quota" in err_str.lower()) else 2
            await asyncio.sleep(wait_time)
    return None

def get_auth_headers() -> dict:
    """
    Authentifie l'utilisateur via /login si EVAL_PASSWORD est défini dans .env,
    sinon génère un jeton JWT admin localement via src.auth.create_access_token.
    """
    if EVAL_PASSWORD:
        res = requests.post(
            f"{BASE_API_URL}/login",
            data={"username": EVAL_USERNAME, "password": EVAL_PASSWORD},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=15,
        )
        res.raise_for_status()
        token = res.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    user = USERS_DB.get(EVAL_USERNAME)
    if not user:
        raise ValueError(f"Utilisateur d'évaluation '{EVAL_USERNAME}' introuvable dans USERS_DB.")

    logger.info("EVAL_PASSWORD absent du .env : génération d'un jeton JWT local pour '%s'.", user.username)
    token = create_access_token(data={"sub": user.username, "roles": user.roles})
    return {"Authorization": f"Bearer {token}"}


def clean_reference_text(text: str) -> str:
    """Supprime les éventuels marqueurs du golden_dataset."""
    return re.sub(r"\[cite:[^\]]+\]", "", text).strip()


def clean_agent_answer(answer: str) -> str:
    """Retire le bloc automatique '*Sources vérifiées :*' avant le scoring sémantique."""
    return re.split(r"\n+\*Sources vérifiées :\*", answer)[0].strip()


def collect_samples(dataset: list, headers: dict) -> list[dict]:
    """Interroge /query pour chaque question et sauvegarde les enregistrements bruts."""
    raw_records: list[dict] = []

    for item in dataset:
        test_id = item["id"]
        question = item["question"]
        reference = clean_reference_text(item["ground_truth"])

        logger.info("[%d/%d] Requête : %s", test_id, len(dataset), question)
        try:
            resp = requests.post(
                f"{BASE_API_URL}/query",
                json={"query": question, "use_cache": False},  # [MODIFIÉ] Évalue la pipeline réelle
                headers=headers,
                timeout=600,
            )
            if resp.status_code != 200:
                logger.warning("Échec HTTP %d sur test %d : %s", resp.status_code, test_id, resp.text)
                continue

            payload = resp.json()
            answer = clean_agent_answer(payload.get("answer", ""))
            contexts = payload.get("retrieved_contexts", [])

            # [AJOUTÉ] Vérification pre-flight : arrêt immédiat si la recherche interne échoue sur le 1er test
            if test_id == 1 and item.get("expected_sources") and len(contexts) == 0:
                raise RuntimeError(
                    "Arrêt immédiat (pre-flight check) : 0 contexte récupéré sur le test 1. "
                    "Vérifiez que l'API FastAPI a bien été redémarrée après vos modifications et que Qdrant est indexé. "
                    f"Réponse reçue : {answer[:250]}"
                )

            raw_records.append(
                {
                    "id": test_id,
                    "question": question,
                    "reference": reference,
                    "response": answer,
                    "retrieved_contexts": contexts,
                    "expected_sources": item.get("expected_sources", []),
                    "retrieved_sources": [s.get("source") for s in payload.get("sources", [])],
                    "contexts_count": len(contexts),
                }
            )
        except RuntimeError:  # [AJOUTÉ] Propager l'arrêt pre-flight sans le masquer
            raise
        except Exception as e:
            logger.error("Erreur sur le test %d : %s", test_id, e)

    with open(SAMPLES_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(raw_records, f, ensure_ascii=False, indent=2)
    logger.info("Échantillons collectés sauvegardés dans : %s", SAMPLES_CACHE_PATH)

    return raw_records


async def _safe_score(coro_factory, metric_name: str, sample_id: int, max_retries: int = 5) -> float | None:
    """Gère les erreurs 429 (RPM Gemini) avec attente adaptée à la fenêtre de 60s."""
    for attempt in range(max_retries):
        try:
            res = await coro_factory()
            val = float(res.value if hasattr(res, "value") else res)
            return None if math.isnan(val) else round(val, 4)
        except Exception as e:
            err_str = str(e)
            if attempt == max_retries - 1:
                logger.warning("Échec métrique '%s' sur test %d : %s", metric_name, sample_id, e)
                return None
            # Pause longue sur saturation de quota (429 / ResourceExhausted)
            wait_time = 20 * (attempt + 1) if ("429" in err_str or "quota" in err_str.lower()) else 2 ** attempt
            await asyncio.sleep(wait_time)
    return None


async def score_all_records(raw_records: list[dict]) -> list[dict]:
    """Évalue l'ensemble des échantillons via ragas.metrics.collections."""
    eval_client = AsyncOpenAI(
        api_key="ollama",
        base_url=f"{settings.ollama_base_url}/v1",
    )
    evaluator_llm = llm_factory(
        settings.eval_llm_model,  # qwen2.5:14b
        provider="openai",
        client=eval_client,
    )
    evaluator_embeddings = RagasHuggingFaceEmbeddings(
        model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device="cpu",
    )

    faithfulness = Faithfulness(llm=evaluator_llm)
    answer_relevancy = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    context_precision = ContextPrecisionWithReference(llm=evaluator_llm)
    context_recall = ContextRecall(llm=evaluator_llm)
    factual_correctness = FactualCorrectness(llm=evaluator_llm)

    semaphore = asyncio.Semaphore(1)

    async def evaluate_one(rec: dict) -> dict:
        async with semaphore:
            sample_id = rec["id"]
            question = rec["question"]
            response = rec["response"]
            reference = rec["reference"]
            contexts = rec["retrieved_contexts"]

            logger.info("Scoring Ragas [test %d]...", sample_id)

            scores = {
                "faithfulness": (
                    await _safe_score(
                        lambda: faithfulness.ascore(
                            user_input=question,
                            response=response,
                            retrieved_contexts=contexts,
                        ),
                        "faithfulness",
                        sample_id,
                    )
                    if contexts
                    else None
                ),
                "answer_relevancy": await _safe_score(
                    lambda: answer_relevancy.ascore(
                        user_input=question,
                        response=response,
                    ),
                    "answer_relevancy",
                    sample_id,
                ),
                "context_precision": (
                    await _safe_score(
                        lambda: context_precision.ascore(
                            user_input=question,
                            reference=reference,
                            retrieved_contexts=contexts,
                        ),
                        "context_precision",
                        sample_id,
                    )
                    if contexts
                    else None
                ),
                "context_recall": (
                    await _safe_score(
                        lambda: context_recall.ascore(
                            user_input=question,
                            retrieved_contexts=contexts,
                            reference=reference,
                        ),
                        "context_recall",
                        sample_id,
                    )
                    if contexts
                    else None
                ),
                "factual_correctness": await _safe_score(
                    lambda: factual_correctness.ascore(
                        response=response,
                        reference=reference,
                    ),
                    "factual_correctness",
                    sample_id,
                ),
            }

            clean_meta = {k: v for k, v in rec.items() if k != "retrieved_contexts"}
            return {**clean_meta, "ragas_scores": scores}

    return await asyncio.gather(*(evaluate_one(rec) for rec in raw_records))


def run_ragas_evaluation(use_cache: bool = False):
    if use_cache and os.path.exists(SAMPLES_CACHE_PATH):
        logger.info("Chargement des échantillons depuis le cache : %s", SAMPLES_CACHE_PATH)
        with open(SAMPLES_CACHE_PATH, "r", encoding="utf-8") as f:
            raw_records = json.load(f)
    else:
        if not os.path.exists(DATASET_PATH):
            logger.error("Fichier introuvable : %s", DATASET_PATH)
            return
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        headers = get_auth_headers()
        raw_records = collect_samples(dataset, headers)

    if not raw_records:
        logger.error("Aucun échantillon disponible. Vérifiez que l'API FastAPI est démarrée.")
        return

    logger.info("Lancement du scoring Ragas sur %d échantillons...", len(raw_records))
    detailed_results = asyncio.run(score_all_records(raw_records))

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "factual_correctness",
    ]
    # [MODIFIÉ] Retourne None au lieu de 0.0 si aucun échantillon n'a pu être noté sur la métrique
    metrics_mean = {}
    for name in metric_names:
        valid_values = [
            item["ragas_scores"][name]
            for item in detailed_results
            if item["ragas_scores"].get(name) is not None
        ]
        metrics_mean[name] = round(sum(valid_values) / len(valid_values), 4) if valid_values else None

    # [MODIFIÉ] Ajout du suivi du nombre d'échantillons ayant réellement récupéré des contextes
    summary = {
        "timestamp": datetime.utcnow().isoformat(),
        "total_evaluated": len(detailed_results),
        "samples_with_contexts": sum(1 for item in detailed_results if item.get("contexts_count", 0) > 0),
        "metrics_mean": metrics_mean,
    }

    report = {"summary": summary, "details": detailed_results}
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # [MODIFIÉ] Affichage clair N/A lorsqu'une métrique n'a aucun contexte évaluable
    print("\n=== Résultats Moyens Ragas ===")
    print(f"- Échantillons avec contexte : {summary['samples_with_contexts']}/{summary['total_evaluated']}")
    for metric_name, val in metrics_mean.items():
        display_val = f"{val:.4f}" if val is not None else "N/A (aucun contexte récupéré)"
        print(f"- {metric_name:<27} : {display_val}")
    print(f"\nRapport détaillé sauvegardé dans : {REPORT_PATH}")


if __name__ == "__main__":
    use_cached_samples = "--use-cache" in sys.argv
    run_ragas_evaluation(use_cache=use_cached_samples)