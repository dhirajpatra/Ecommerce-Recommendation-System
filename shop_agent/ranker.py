import os
import lightgbm as lgb
import pandas as pd

MODEL_PATH = "models/lgbm_ranker.txt"
_booster = None
_model_mtime = 0.0


def _get_booster() -> lgb.Booster:
    global _booster, _model_mtime
    current_mtime = os.path.getmtime(MODEL_PATH)
    if _booster is None or current_mtime > _model_mtime:
        _booster = lgb.Booster(model_file=MODEL_PATH)
        _model_mtime = current_mtime
    return _booster


def rerank_candidates(user_profile: dict, candidates: list[dict], top_k: int = 3) -> list[dict]:
    if not candidates:
        return []

    pref_brand = user_profile.get("preferred_brand")
    avg_spend = max(float(user_profile.get("avg_spend") or 10000.0), 1.0)

    feature_rows = [
        {
            "hybrid_rrf_score": c["hybrid_rrf_score"],
            "brand_match": 1.0 if (pref_brand and c["brand"].lower() == pref_brand.lower()) else 0.0,
            "price_ratio": c["price"] / avg_spend,
            "rating": c["rating"],
            "discount_pct": c["discount_pct"],
        }
        for c in candidates
    ]

    scores = _get_booster().predict(pd.DataFrame(feature_rows))

    for c, score in zip(candidates, scores):
        c["ml_rank_score"] = round(float(score), 4)
        c["brand_affinity_match"] = bool(pref_brand and c["brand"].lower() == pref_brand.lower())

    return sorted(candidates, key=lambda x: x["ml_rank_score"], reverse=True)[:top_k]
