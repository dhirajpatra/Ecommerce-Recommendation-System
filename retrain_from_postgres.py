import os
import shutil
import tempfile
import pandas as pd
import lightgbm as lgb
from shop_agent.db import get_conn

MODEL_PATH = "models/lgbm_ranker.txt"
MIN_QUERY_GROUPS = 25


def retrain_ranker() -> dict:
    os.makedirs("models", exist_ok=True)

    sql = """
    SELECT
        DENSE_RANK() OVER (ORDER BY i.user_id, i.query_text) AS query_group,
        i.hybrid_rrf_score,
        CASE
            WHEN u.preferred_brand IS NOT NULL AND LOWER(u.preferred_brand) = LOWER(p.brand)
            THEN 1.0 ELSE 0.0
        END AS brand_match,
        (p.price::float / GREATEST(u.avg_spend::float, 1.0)) AS price_ratio,
        p.rating::float AS rating,
        p.discount_pct::float AS discount_pct,
        i.relevance_label
    FROM interactions i
    JOIN users u ON i.user_id = u.user_id
    JOIN products p ON i.product_id = p.product_id
    ORDER BY query_group ASC;
    """

    with get_conn() as conn:
        df = pd.read_sql_query(sql, conn)

    if df.empty:
        return {"status": "skipped", "reason": "No interaction rows found in PostgreSQL."}

    group_sizes = df.groupby("query_group").size()
    # Filter to query groups with at least 2 items so LambdaRank can compute pairwise gradients
    valid_groups = group_sizes[group_sizes >= 2].index
    df = df[df["query_group"].isin(valid_groups)].sort_values("query_group")

    if len(valid_groups) < MIN_QUERY_GROUPS:
        return {
            "status": "skipped",
            "reason": f"Need at least {MIN_QUERY_GROUPS} multi-item query groups; found {len(valid_groups)}.",
        }

    features = ["hybrid_rrf_score", "brand_match", "price_ratio", "rating", "discount_pct"]
    groups = df.groupby("query_group").size().to_numpy()

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=15,
        random_state=42,
    )
    ranker.fit(df[features], df["relevance_label"], group=groups)

    # Atomic file swap so live inference never reads a partially written model
    with tempfile.NamedTemporaryFile(dir="models", delete=False, suffix=".txt") as tmp:
        tmp_path = tmp.name
    ranker.booster_.save_model(tmp_path)
    shutil.move(tmp_path, MODEL_PATH)

    return {
        "status": "retrained",
        "rows_used": int(len(df)),
        "query_groups": int(len(valid_groups)),
        "model_path": MODEL_PATH,
    }


if __name__ == "__main__":
    print(retrain_ranker())
