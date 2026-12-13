-- Setup database
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS interactions CASCADE;
DROP TABLE IF EXISTS products CASCADE;
DROP TABLE IF EXISTS users CASCADE;

CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    preferred_brand TEXT,
    avg_spend NUMERIC(10, 2)
);

CREATE TABLE products (
    product_id SERIAL PRIMARY KEY,
    woo_id INT,
    sku TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    brand TEXT NOT NULL,
    categories TEXT[] NOT NULL DEFAULT '{}',
    price NUMERIC(10, 2) NOT NULL,
    cost_price NUMERIC(10, 2) NOT NULL DEFAULT 0.0,
    margin_pct NUMERIC(5, 2) GENERATED ALWAYS AS (
        CASE WHEN price > 0 THEN ROUND(((price - cost_price) / price) * 100.0, 2) ELSE 0.0 END
    ) STORED,
    stock INT NOT NULL DEFAULT 0,
    rating NUMERIC(3, 2) NOT NULL DEFAULT 4.5,
    discount_pct NUMERIC(5, 2) NOT NULL DEFAULT 0.0,
    warranty TEXT,
    laptop_models TEXT NOT NULL DEFAULT '',
    compatible_part_numbers TEXT NOT NULL DEFAULT '',
    short_description TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    images TEXT[] NOT NULL DEFAULT '{}',
    related_skus TEXT[] NOT NULL DEFAULT '{}',
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(sku, '') || ' ' || coalesce(compatible_part_numbers, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(laptop_models, '') || ' ' || coalesce(name, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(brand, '') || ' ' || coalesce(short_description, '') || ' ' || coalesce(description, '')), 'C')
    ) STORED,
    embedding VECTOR(768),
    product_type TEXT NOT NULL DEFAULT 'battery',
    warranty TEXT NOT NULL DEFAULT '6M WARRANTY',
);

CREATE INDEX idx_products_tsv ON products USING GIN (search_tsv);
CREATE INDEX idx_products_embedding ON products USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_products_filter ON products (brand, price, stock);

CREATE TABLE interactions (
    interaction_id SERIAL PRIMARY KEY,
    user_id TEXT REFERENCES users(user_id),
    product_id INT REFERENCES products(product_id),
    query_text TEXT NOT NULL,
    hybrid_rrf_score FLOAT NOT NULL,
    event_type TEXT NOT NULL,
    relevance_label INT NOT NULL
);
