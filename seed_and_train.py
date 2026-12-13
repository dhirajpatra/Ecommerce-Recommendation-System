import os
import random
import numpy as np
import pandas as pd
import lightgbm as lgb
from shop_agent.db import get_conn, embed_text

os.makedirs("models", exist_ok=True)

PRODUCTS = [
    ("SKU-101", "Sony WH-1000XM5", "Sony", "headphones", 24990, 12, 4.8, 10, "Lightweight over-ear wireless noise cancelling headphones with crystal clear mic for flights and office calls"),
    ("SKU-102", "Bose QuietComfort Ultra", "Bose", "headphones", 29900, 8, 4.7, 5, "Premium ANC over-ear headphones with spatial audio and plush earcups for long travel"),
    ("SKU-103", "Sennheiser Accentum Plus", "Sennheiser", "headphones", 13990, 15, 4.5, 15, "50-hour battery wireless over-ear headphones with hybrid ANC and clear voice pickup"),
    ("SKU-104", "JBL Tune 770NC", "JBL", "headphones", 5999, 25, 4.3, 20, "Budget lightweight adaptive noise cancelling over-ear headphones with multipoint Bluetooth"),
    ("SKU-105", "Soundcore Space One", "Anker", "headphones", 7999, 0, 4.4, 12, "Out of stock active noise cancelling headphones for commuting"),
    ("SKU-106", "Sony WF-1000XM5 Earbuds", "Sony", "headphones", 19990, 10, 4.6, 8, "Compact in-ear true wireless noise cancelling earbuds with bone conduction mic"),
    ("SKU-201", "Apple MacBook Air M3", "Apple", "laptops", 104900, 6, 4.9, 5, "Ultra-thin 1.24kg fanless laptop with 18-hour battery life for coding and travel"),
    ("SKU-202", "ASUS Zenbook 14 OLED", "ASUS", "laptops", 79990, 11, 4.6, 12, "Lightweight 1.2kg OLED ultrabook with Ryzen 7 processor and all-day battery"),
    ("SKU-203", "Lenovo ThinkPad E14", "Lenovo", "laptops", 62990, 14, 4.5, 10, "Durable business laptop with tactile keyboard and Linux compatibility"),
    ("SKU-204", "HP Pavilion Plus 14", "HP", "laptops", 68500, 9, 4.3, 18, "Compact metal laptop with 2.8K display for students and remote work"),
    ("SKU-301", "LG UltraGear 27GN800", "LG", "monitors", 22500, 10, 4.6, 15, "27-inch QHD 144Hz IPS gaming and productivity monitor with 1ms response"),
    ("SKU-302", "Dell UltraSharp U2723QE", "Dell", "monitors", 48900, 5, 4.8, 5, "27-inch 4K IPS Black USB-C hub monitor with 90W power delivery for Mac and PC"),
    ("SKU-303", "BenQ GW2790QT", "BenQ", "monitors", 18990, 16, 4.5, 10, "27-inch QHD ergonomic eye-care coding monitor with USB-C and daisy chain"),
]

USERS = [
    ("user_1", "Sony", 22000.0),
    ("user_2", "JBL", 8000.0),
    ("user_3", "ASUS", 85000.0),
    ("user_4", "Dell", 40000.0),
]

QUERIES = [
    "noise cancelling headphones for flights",
    "budget wireless headphones with mic",
    "lightweight laptop for coding and travel",
    "usb-c monitor for programming",
]


def seed_database():
    with open("schema.sql", "r") as f:
        schema_sql = f.read()

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(schema_sql)

        for u in USERS:
            cur.execute(
                "INSERT INTO users (user_id, preferred_brand, avg_spend) VALUES (%s, %s, %s)",
                u,
            )

        for p in PRODUCTS:
            sku, name, brand, cat, price, stock, rating, disc, desc = p
            emb = embed_text(f"{name} {brand} {cat}: {desc}", task_type="RETRIEVAL_DOCUMENT")
            cur.execute(
                """
                INSERT INTO products (sku, name, brand, category, price, stock, rating, discount_pct, description, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (sku, name, brand, cat, price, stock, rating, disc, desc, emb),
            )
        conn.commit()
    print("Seeded users and products with embeddings.")


def generate_logs_and_train():
    rng = np.random.default_rng(42)
    rows = []

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT product_id, brand, category, price::float, rating::float, discount_pct::float FROM products")
        products = cur.fetchall()

        # Simulate 400 search sessions (queries)
        for query_group_id in range(400):
            u_id, pref_brand, avg_spend = random.choice(USERS)
            q_text = random.choice(QUERIES)

            for prod_id, brand, cat, price, rating, disc in products:
                brand_match = 1.0 if brand == pref_brand else 0.0
                price_ratio = price / max(avg_spend, 1.0)
                rrf_score = float(rng.uniform(0.005, 0.033))

                # Ground-truth behavioral utility function
                utility = (
                    25.0 * rrf_score
                    + 1.8 * brand_match
                    - 0.9 * abs(price_ratio - 1.0)
                    + 0.4 * (rating - 4.0)
                    + 0.02 * disc
                    + rng.normal(0, 0.25)
                )

                if utility > 2.2:
                    label, event = 3, "purchase"
                elif utility > 1.5:
                    label, event = 2, "cart"
                elif utility > 0.9:
                    label, event = 1, "click"
                else:
                    label, event = 0, "impression"

                rows.append({
                    "query_group": query_group_id,
                    "user_id": u_id,
                    "product_id": prod_id,
                    "query_text": q_text,
                    "hybrid_rrf_score": rrf_score,
                    "brand_match": brand_match,
                    "price_ratio": price_ratio,
                    "rating": rating,
                    "discount_pct": disc,
                    "event_type": event,
                    "relevance_label": label,
                })

        # Persist sample logs into PostgreSQL
        cur.executemany(
            """
            INSERT INTO interactions (user_id, product_id, query_text, hybrid_rrf_score, event_type, relevance_label)
            VALUES (%(user_id)s, %(product_id)s, %(query_text)s, %(hybrid_rrf_score)s, %(event_type)s, %(relevance_label)s)
            """,
            rows[:500],
        )
        conn.commit()

    df = pd.DataFrame(rows)
    features = ["hybrid_rrf_score", "brand_match", "price_ratio", "rating", "discount_pct"]
    groups = df.groupby("query_group").size().to_numpy()

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        random_state=42,
    )
    ranker.fit(df[features], df["relevance_label"], group=groups)
    ranker.booster_.save_model("models/lgbm_ranker.txt")
    print("Saved trained LightGBM ranker to models/lgbm_ranker.txt")


if __name__ == "__main__":
    seed_database()
    generate_logs_and_train()
