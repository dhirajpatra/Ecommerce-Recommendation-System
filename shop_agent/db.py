import os
import psycopg
from pgvector.psycopg import register_vector
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

genai_client = genai.Client()
DB_URL = os.getenv("DATABASE_URL")


def get_conn():
    conn = psycopg.connect(DB_URL)
    register_vector(conn)
    return conn


def embed_text(text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
    res = genai_client.models.embed_content(
        model="text-embedding-004",
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=768,
        ),
    )
    return res.embeddings[0].values


def hybrid_search(
    query_text: str,
    brand: str | None = None,
    max_price: float | None = None,
    limit: int = 20,
) -> list[dict]:
    query_vec = embed_text(query_text, task_type="RETRIEVAL_QUERY")

    sql = """
    WITH filtered AS (
        SELECT product_id, sku, name, brand, categories, price, margin_pct,
               stock, rating, discount_pct, warranty, laptop_models,
               compatible_part_numbers, short_description, description, images,
               related_skus, search_tsv, embedding
        FROM products
        WHERE stock > 0
          AND (%s::text IS NULL OR LOWER(brand) = LOWER(%s))
          AND (%s::numeric IS NULL OR price <= %s)
    ),
    vec_ranked AS (
        SELECT product_id,
               ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS vec_rank,
               1 - (embedding <=> %s::vector) AS cosine_sim
        FROM filtered
        ORDER BY embedding <=> %s::vector ASC
        LIMIT 40
    ),
    kw_ranked AS (
        SELECT product_id,
               ROW_NUMBER() OVER (
                   ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC
               ) AS kw_rank
        FROM filtered
        WHERE search_tsv @@ websearch_to_tsquery('english', %s)
        LIMIT 40
    )
    SELECT
        f.product_id, f.sku, f.name, f.brand, f.categories,
        f.price::float, f.margin_pct::float, f.stock, f.rating::float,
        f.discount_pct::float, f.warranty, f.laptop_models,
        f.compatible_part_numbers, f.short_description, f.description,
        f.images, f.related_skus,
        COALESCE(v.cosine_sim, 0.0)::float AS cosine_sim,
        (
            COALESCE(1.0 / (60 + v.vec_rank), 0.0) +
            COALESCE(1.5 / (60 + k.kw_rank), 0.0)
        )::float AS hybrid_rrf_score
    FROM filtered f
    LEFT JOIN vec_ranked v ON f.product_id = v.product_id
    LEFT JOIN kw_ranked k ON f.product_id = k.product_id
    WHERE v.product_id IS NOT NULL OR k.product_id IS NOT NULL
    ORDER BY hybrid_rrf_score DESC
    LIMIT %s;
    """

    params = (
        brand, brand,
        max_price, max_price,
        query_vec, query_vec, query_vec,
        query_text, query_text,
        limit,
    )

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [desc[0] for desc in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def get_user_profile(user_id: str) -> dict:
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT user_id, preferred_brand, avg_spend::float FROM users WHERE user_id = %s",
            (user_id,),
        )
        row = cur.fetchone()
        if not row:
            return {"user_id": user_id, "preferred_brand": None, "avg_spend": 10000.0}
        return {"user_id": row[0], "preferred_brand": row[1], "avg_spend": row[2]}

def log_interaction(
    user_id: str,
    sku: str,
    query_text: str,
    event_type: str,
    hybrid_rrf_score: float = 0.02,
) -> dict:
    label_map = {"impression": 0, "click": 1, "cart": 2, "purchase": 3}
    relevance_label = label_map.get(event_type.lower(), 1)

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT product_id, brand, price::float FROM products WHERE sku = %s",
            (sku,),
        )
        prod = cur.fetchone()
        if not prod:
            return {"status": "error", "message": f"SKU {sku} not found."}

        product_id, brand, price = prod

        # Ensure user exists (handles cold-start users)
        cur.execute(
            """
            INSERT INTO users (user_id, preferred_brand, avg_spend)
            VALUES (%s, %s, %s)
            ON CONFLICT (user_id) DO NOTHING
            """,
            (user_id, brand, price),
        )

        # Insert interaction log for LightGBM retraining
        cur.execute(
            """
            INSERT INTO interactions (user_id, product_id, query_text, hybrid_rrf_score, event_type, relevance_label)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (user_id, product_id, query_text, hybrid_rrf_score, event_type.lower(), relevance_label),
        )

        # Update user affinity when user adds to cart or purchases
        if relevance_label >= 2:
            cur.execute(
                """
                UPDATE users
                SET preferred_brand = %s,
                    avg_spend = ROUND(((avg_spend * 0.7) + (%s * 0.3))::numeric, 2)
                WHERE user_id = %s
                """,
                (brand, price, user_id),
            )

        conn.commit()
        return {
            "status": "logged",
            "user_id": user_id,
            "sku": sku,
            "event_type": event_type.lower(),
            "updated_affinity_brand": brand if relevance_label >= 2 else None,
        }

# Update the SELECT clause in hybrid_search() inside shop_agent/db.py to include margin_pct & related_skus:
# SELECT f.product_id, f.sku, f.name, f.brand, f.category,
#        f.price::float, f.margin_pct::float, f.stock, f.rating::float,
#        f.discount_pct::float, f.related_skus, f.description, ...

def get_related_upsells(sku: str, max_items: int = 2) -> list[dict]:
    """
    Finds in-stock cross-category accessories (chargers, keyboards, upgrades)
    matching the same laptop brand & models, ranked by compatibility + profit margin.
    """
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT product_id, woo_id, brand, product_type, laptop_models, related_skus, embedding
            FROM products
            WHERE sku = %s
            """,
            (sku,),
        )
        base = cur.fetchone()
        if not base:
            return []

        brand, base_type, laptop_models, related_skus, base_emb = base
        results = []

        # 1. Cross-category model match (e.g., Battery -> Compatible Charger/Keyboard for same laptop model)
        if laptop_models:
            cur.execute(
                """
                SELECT product_id, woo_id, sku, name, brand, product_type, price::float, margin_pct::float,
                       stock, warranty, laptop_models, compatible_part_numbers,
                       short_description, 'model_matched_accessory' AS upsell_source
                FROM products
                WHERE stock > 0
                  AND sku <> %s
                  AND LOWER(brand) = LOWER(%s)
                  AND product_type <> %s
                  AND search_tsv @@ websearch_to_tsquery('english', %s)
                ORDER BY
                    ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) DESC,
                    margin_pct DESC
                LIMIT %s;
                """,
                (sku, brand, base_type, laptop_models[:200], laptop_models[:200], max_items),
            )
            cols = [d[0] for d in cur.description]
            results.extend(dict(zip(cols, r)) for r in cur.fetchall())

        # 2. Fallback to explicit related_skus or same-brand high-margin items
        remaining = max_items - len(results)
        if remaining > 0:
            excluded = [sku] + [r["sku"] for r in results]
            cur.execute(
                """
                SELECT sku, name, brand, product_type, price::float, margin_pct::float,
                       stock, warranty, laptop_models, compatible_part_numbers,
                       short_description, 'brand_related' AS upsell_source
                FROM products
                WHERE stock > 0
                  AND LOWER(brand) = LOWER(%s)
                  AND NOT (sku = ANY(%s))
                ORDER BY
                    CASE WHEN sku = ANY(%s) THEN 0 ELSE 1 END,
                    (1 - (embedding <=> %s::vector)) + (margin_pct::float / 200.0) DESC
                LIMIT %s;
                """,
                (brand, excluded, related_skus or [], base_emb, remaining),
            )
            cols = [d[0] for d in cur.description]
            results.extend(dict(zip(cols, r)) for r in cur.fetchall())

        return results

