import csv
import sys
from shop_agent.db import get_conn, embed_text


def import_products_csv(csv_path: str):
    imported = 0
    with open(csv_path, mode="r", encoding="utf-8-sig") as f, get_conn() as conn, conn.cursor() as cur:
        reader = csv.DictReader(f)
        for row in reader:
            sku = row["sku"].strip()
            name = row["name"].strip()
            brand = row["brand"].strip()
            category = row["category"].strip().lower()
            price = float(row["price"])
            cost_price = float(row.get("cost_price") or (price * 0.75))
            stock = int(row.get("stock", 0))
            rating = float(row.get("rating", 4.0))
            discount_pct = float(row.get("discount_pct", 0.0))
            description = row["description"].strip()

            raw_related = row.get("related_skus", "").strip()
            related_skus = [s.strip() for s in raw_related.split("|") if s.strip()]

            emb = embed_text(
                f"{name} {brand} {category}: {description}",
                task_type="RETRIEVAL_DOCUMENT",
            )

            cur.execute(
                """
                INSERT INTO products (
                    sku, name, brand, category, price, cost_price,
                    stock, rating, discount_pct, related_skus, description, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (sku) DO UPDATE SET
                    name = EXCLUDED.name,
                    brand = EXCLUDED.brand,
                    category = EXCLUDED.category,
                    price = EXCLUDED.price,
                    cost_price = EXCLUDED.cost_price,
                    stock = EXCLUDED.stock,
                    rating = EXCLUDED.rating,
                    discount_pct = EXCLUDED.discount_pct,
                    related_skus = EXCLUDED.related_skus,
                    description = EXCLUDED.description,
                    embedding = EXCLUDED.embedding;
                """,
                (
                    sku, name, brand, category, price, cost_price,
                    stock, rating, discount_pct, related_skus, description, emb,
                ),
            )
            imported += 1
        conn.commit()
    print(f"Upserted {imported} products from {csv_path}.")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "catalog.csv"
    import_products_csv(path)
