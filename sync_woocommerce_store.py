import re
import html
import requests
from shop_agent.db import get_conn, embed_text

STORE_API_URL = "https://ramdevitworld.com"
KNOWN_BRANDS = ["DELL", "ACER", "ASUS", "HP", "LENOVO", "APPLE", "MSI", "TOSHIBA", "SONY"]

def strip_html(raw: str) -> str:
    clean = re.sub(r"<[^>]+>", " ", raw or "")
    return re.sub(r"\s+", " ", html.unescape(clean)).strip()

def extract_brand(sku: str, categories: list[str], name: str) -> str:
    combined = f"{sku} {' '.join(categories)} {name}".upper()
    if "BAT-LE-" in combined or "LENOVO" in combined:
        return "Lenovo"
    for b in KNOWN_BRANDS:
        if b in combined:
            return b.capitalize() if b != "HP" else "HP"
    return "Generic"

def detect_product_type(categories: list[str], name: str, sku: str) -> str:
    text = f"{' '.join(categories)} {name} {sku}".upper()
    if "CHARGER" in text or "ADAPTER" in text or "ADA-" in text:
        return "charger"
    return "battery"

def sync_all_products(default_margin_pct: float = 28.0):
    page = 1
    total_synced = 0

    with get_conn() as conn, conn.cursor() as cur:
        while True:
            resp = requests.get(STORE_API_URL, params={"per_page": 50, "page": page}, timeout=20)
            if resp.status_code != 200:
                break
            items = resp.json()
            if not items:
                break

            for item in items:
                woo_id = item.get("id")
                sku = (item.get("sku") or f"WOO-{woo_id}").strip()
                name = strip_html(item.get("name", ""))
                short_desc = strip_html(item.get("short_description", ""))
                desc = strip_html(item.get("description", ""))

                # Prices in WooCommerce Store API are in minor currency units (paise -> divide by 100)
                prices = item.get("prices", {})
                minor_unit = int(prices.get("currency_minor_unit", 2))
                divisor = 10 ** minor_unit
                sale_price = float(prices.get("price", 0)) / divisor
                regular_price = float(prices.get("regular_price", sale_price * divisor)) / divisor
                if sale_price <= 0:
                    continue

                discount_pct = round(((regular_price - sale_price) / regular_price) * 100.0, 2) if regular_price > sale_price else 0.0
                cost_price = round(sale_price * (1 - default_margin_pct / 100.0), 2)

                stock = 20 if item.get("is_in_stock", True) else 0
                rating = float(item.get("average_rating") or 4.5)
                categories = [c["name"].strip().upper() for c in item.get("categories", [])]
                images = [img["src"] for img in item.get("images", []) if img.get("src")]

                # Extract WooCommerce global attributes (laptop model, compatible part number, warranty)
                attr_map = {}
                for attr in item.get("attributes", []):
                    key = attr.get("name", "").strip().lower()
                    vals = [t.get("name", "").strip() for t in attr.get("terms", []) if t.get("name")]
                    attr_map[key] = ", ".join(vals)

                warranty = attr_map.get("warranty") or "6M WARRANTY"
                laptop_models = attr_map.get("laptop model", "")
                part_numbers = attr_map.get("compatible part number", "")
                brand = extract_brand(sku, categories, name)
                product_type = detect_product_type(categories, name, sku)

                embed_payload = (
                    f"{name} | Type: {product_type} | Brand: {brand} | "
                    f"Part Numbers: {part_numbers} | Models: {laptop_models} | {short_desc} | {desc}"
                )
                emb = embed_text(embed_payload, task_type="RETRIEVAL_DOCUMENT")

                cur.execute(
                    """
                    INSERT INTO products (
                        woo_id, sku, name, brand, product_type, categories, price, cost_price,
                        stock, rating, discount_pct, warranty, laptop_models,
                        compatible_part_numbers, short_description, description, images, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (sku) DO UPDATE SET
                        name = EXCLUDED.name,
                        brand = EXCLUDED.brand,
                        product_type = EXCLUDED.product_type,
                        categories = EXCLUDED.categories,
                        price = EXCLUDED.price,
                        cost_price = EXCLUDED.cost_price,
                        stock = EXCLUDED.stock,
                        rating = EXCLUDED.rating,
                        discount_pct = EXCLUDED.discount_pct,
                        warranty = EXCLUDED.warranty,
                        laptop_models = EXCLUDED.laptop_models,
                        compatible_part_numbers = EXCLUDED.compatible_part_numbers,
                        short_description = EXCLUDED.short_description,
                        description = EXCLUDED.description,
                        images = EXCLUDED.images,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        woo_id, sku, name, brand, product_type, categories, sale_price, cost_price,
                        stock, rating, discount_pct, warranty, laptop_models,
                        part_numbers, short_desc, desc, images, emb,
                    ),
                )
                total_synced += 1

            page += 1

        conn.commit()
    print(f"Synced {total_synced} live products (batteries & adapters) from ramdevitworld.com.")

if __name__ == "__main__":
    sync_all_products()
