import csv
import re
import sys
from shop_agent.db import get_conn, embed_text

KNOWN_BRANDS = ["DELL", "ACER", "ASUS", "HP", "LENOVO", "APPLE", "MSI", "TOSHIBA", "SONY"]

def extract_brand(sku: str, categories: list[str], name: str) -> str:
    combined = f"{sku} {' '.join(categories)} {name}".upper()
    if "BAT-LE-" in combined or "LENOVO" in combined:
        return "Lenovo"
    for b in KNOWN_BRANDS:
        if b in combined:
            return b.capitalize() if b != "HP" else "HP"
    return "Generic"

def parse_attributes(row: dict) -> dict:
    attrs = {"warranty": "6M WARRANTY", "laptop model": "", "compatible part number": ""}
    for idx in (1, 2, 3, 4):
        attr_name = (row.get(f"Attribute {idx} name") or "").strip().lower()
        attr_val = (row.get(f"Attribute {idx} value(s)") or "").strip()
        if attr_name and attr_val:
            attrs[attr_name] = attr_val
    return attrs

def import_woocommerce_csv(csv_path: str, default_margin_pct: float = 28.0):
    imported = 0
    with open(csv_path, mode="r", encoding="utf-8-sig") as f, get_conn() as conn, conn.cursor() as cur:
        reader = csv.DictReader(f)
        for row in reader:
            if (row.get("Published") or "1").strip() != "1":
                continue

            sku = row["SKU"].strip()
            woo_id = int(row["ID"]) if row.get("ID", "").isdigit() else None
            name = row["Name"].strip()
            price = float(row["Regular price"])
            cost_price = float(row.get("Cost price") or round(price * (1 - default_margin_pct / 100.0), 2))

            stock_status = (row.get("Stock status") or "INSTOCK").strip().upper()
            stock = int(row.get("Stock") or 0) if stock_status == "INSTOCK" else 0

            categories = [c.strip().upper() for c in (row.get("Categories") or "").split(",") if c.strip()]
            images = [img.strip() for img in (row.get("Images") or "").split(",") if img.strip()]
            brand = extract_brand(sku, categories, name)

            attrs = parse_attributes(row)
            warranty = attrs.get("warranty", "")
            laptop_models = attrs.get("laptop model", "")
            part_numbers = attrs.get("compatible part number", "")
            short_desc = (row.get("Short description") or "").strip()
            desc = (row.get("Description") or "").strip()

            # Rich semantic text combining part numbers, models, and specs
            embed_payload = (
                f"{name} | Brand: {brand} | Part Numbers: {part_numbers} | "
                f"Compatible Models: {laptop_models} | Specs: {desc} | {short_desc}"
            )
            emb = embed_text(embed_payload, task_type="RETRIEVAL_DOCUMENT")

            cur.execute(
                """
                INSERT INTO products (
                    woo_id, sku, name, brand, categories, price, cost_price,
                    stock, warranty, laptop_models, compatible_part_numbers,
                    short_description, description, images, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (sku) DO UPDATE SET
                    name = EXCLUDED.name,
                    brand = EXCLUDED.brand,
                    categories = EXCLUDED.categories,
                    price = EXCLUDED.price,
                    cost_price = EXCLUDED.cost_price,
                    stock = EXCLUDED.stock,
                    warranty = EXCLUDED.warranty,
                    laptop_models = EXCLUDED.laptop_models,
                    compatible_part_numbers = EXCLUDED.compatible_part_numbers,
                    short_description = EXCLUDED.short_description,
                    description = EXCLUDED.description,
                    images = EXCLUDED.images,
                    embedding = EXCLUDED.embedding;
                """,
                (
                    woo_id, sku, name, brand, categories, price, cost_price,
                    stock, warranty, laptop_models, part_numbers,
                    short_desc, desc, images, emb,
                ),
            )
            imported += 1

        # Auto-link same-brand higher-capacity or sibling batteries as related_skus
        cur.execute("""
            UPDATE products p1
            SET related_skus = ARRAY(
                SELECT p2.sku
                FROM products p2
                WHERE p2.brand = p1.brand
                  AND p2.sku <> p1.sku
                  AND p2.stock > 0
                ORDER BY (1 - (p2.embedding <=> p1.embedding)) + (p2.margin_pct::float / 200.0) DESC
                LIMIT 3
            );
        """)
        conn.commit()
    print(f"Imported {imported} WooCommerce products and linked related SKUs.")

def detect_product_type(categories: list[str], name: str, sku: str) -> str:
    text = f"{' '.join(categories)} {name} {sku}".upper()
    if "CHARGER" in text or "ADAPTER" in text or "ADP-" in text:
        return "charger"
    if "KEYBOARD" in text or "KB-" in text:
        return "keyboard"
    if "SSD" in text or "RAM" in text or "MEMORY" in text:
        return "upgrade"
    return "battery"


def parse_attributes(row: dict) -> dict:
    # Default every product to 6M WARRANTY unless explicitly overridden
    attrs = {"warranty": "6M WARRANTY", "laptop model": "", "compatible part number": ""}
    for idx in (1, 2, 3, 4):
        attr_name = (row.get(f"Attribute {idx} name") or "").strip().lower()
        attr_val = (row.get(f"Attribute {idx} value(s)") or "").strip()
        if attr_name and attr_val:
            attrs[attr_name] = attr_val
    if not attrs.get("warranty"):
        attrs["warranty"] = "6M WARRANTY"
    return attrs


if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "woocommerce_products.csv"
    import_woocommerce_csv(csv_file)
