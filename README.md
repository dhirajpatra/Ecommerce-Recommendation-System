# Agentic E-Commerce Recommendation System

An end-to-end conversational shopping and product recommendation system built with **Google Agent Development Kit (ADK)**, **PostgreSQL + `pgvector` hybrid search**, and a **LightGBM Learning-to-Rank** model with profit-margin optimization and automated cross-category upselling.

---

## Architecture Overview

The system uses a three-stage pipeline to enforce exact compatibility, honor budget and stock constraints, optimize profit margins, and learn continuously from user interactions:

1. **Hybrid Retrieval (`PostgreSQL + pgvector + tsvector`):**
   * Filters hard constraints first (`stock > 0`, brand/category, maximum price).
   * Combines weighted full-text keyword ranking (`ts_rank_cd` on SKUs, part numbers, and compatible models) with dense vector cosine similarity (`text-embedding-004`, 768 dimensions) using **Reciprocal Rank Fusion (RRF)**.
2. **ML Re-Ranking & Margin Optimization (`LightGBM LambdaRank`):**
   * Scores retrieved candidates using user affinity (`brand_match`, `price_ratio`), product ratings, discounts, and `hybrid_rrf_score`.
   * Applies a configurable profit-margin weight (`MARGIN_WEIGHT`) to boost higher-margin items without breaking user relevance or compatibility.
3. **Agentic Orchestration & Upselling (`Google ADK`):**
   * Clarifies missing requirements (such as laptop model or part number), executes hybrid search + ML ranking, enforces a **6-Month Warranty** across quotes, suggests cross-category accessories (e.g., pairing compatible adapters with batteries), and logs live user feedback (`click`, `cart`, `purchase`) into PostgreSQL.

---

## Project Structure

```text
adk-hybrid-recommender/
├── README.md
├── docker-compose.yml            # PostgreSQL 17 (pgvector) + FastAPI ADK server
├── Dockerfile                    # Python 3.11 + LightGBM + ADK runtime
├── requirements.txt              # Python dependencies
├── schema.sql                    # Database tables, weighted tsvector, HNSW vector index
├── seed_and_train.py             # Generates synthetic interaction logs & baseline ML model
├── import_woocommerce_csv.py     # Imports WooCommerce CSV exports with embeddings
├── sync_woocommerce_store.py     # Syncs live catalog via WooCommerce Store REST API
├── retrain_from_postgres.py      # Retrains LightGBM ranker from live PostgreSQL interactions
├── server.py                     # FastAPI server with persistent PostgreSQL ADK sessions
├── widget.html                   # Standalone floating storefront chat widget snippet
├── models/
│   └── lgbm_ranker.txt           # Trained LightGBM LambdaRank booster (hot-reloaded)
├── eval/
│   └── recommender.evalset.json  # Automated ADK evaluation test cases
└── shop_agent/
    ├── __init__.py
    ├── .env                      # Local environment configuration
    ├── test_config.json          # Evaluation scoring thresholds
    ├── db.py                     # Hybrid RRF search, upsell queries, interaction logging
    ├── ranker.py                 # Hot-reloading LightGBM inference & margin scoring
    └── agent.py                  # Google ADK root_agent, tools & session state logic
```

---

## Prerequisites

* **Docker** and **Docker Compose** (or Python 3.11+ with PostgreSQL 16/17 and the `pgvector` extension installed locally)
* A **Gemini API Key** (`GOOGLE_API_KEY`) for `gemini-2.5-flash` and `text-embedding-004`

---

## Step 1: Configure Environment Variables

Create `shop_agent/.env` (or export variables in your shell before running Docker Compose):

```env
GOOGLE_GENAI_USE_VERTEXAI=FALSE
GOOGLE_API_KEY=your_gemini_api_key_here
DATABASE_URL=postgresql://postgres:postgres@db:5432/ecom_rec
```

---

## Step 2: Launch PostgreSQL (`pgvector`) and the FastAPI Server

Start the database and API containers using Docker Compose:

```bash
export GOOGLE_API_KEY="your_gemini_api_key_here"
docker compose up -d --build
```

Verify both services are healthy:

```bash
docker compose ps
curl http://localhost:8000/health
```

* `db` runs `pgvector/pgvector:pg17` and automatically initializes `schema.sql` on first boot.
* `recommender_api` runs `server.py` with PostgreSQL-backed `DatabaseSessionService` so conversation states survive container restarts.

---

## Step 3: Initialize Database Schema & Baseline ML Ranker

If you need to reset or apply the schema manually:

```bash
docker compose exec -T db psql -U postgres -d ecom_rec < schema.sql
```

Generate synthetic interaction logs and train the initial `models/lgbm_ranker.txt` model:

```bash
docker compose exec recommender_api python seed_and_train.py
```

---

## Step 4: Ingest Your Product Catalog

Choose either **Option A (CSV File)** or **Option B (Live Store API Sync)** to populate the catalog with 768-dimensional embeddings and automatic 6-month warranty defaults.

### Option A: Import from a WooCommerce CSV Export
Place your CSV file in the project root and run:

```bash
docker compose exec recommender_api python import_woocommerce_csv.py catalog.csv
```

* Parses `SKU`, `Name`, `Regular price`, `Stock`, `Categories`, `Images`, and custom attributes (`Warranty`, `laptop model`, `compatible part number`).
* Defaults all items to `6M WARRANTY` and computes `margin_pct` automatically.

### Option B: Sync Directly from a WooCommerce Store API
Set `STORE_API_URL` inside `sync_woocommerce_store.py` to your store's `/wp-json/wc/store/v1/products` endpoint and run:

```bash
docker compose exec recommender_api python sync_woocommerce_store.py
```

* Paginates through all published products (batteries, adapters/chargers, and accessories), extracts attributes, and upserts embeddings into PostgreSQL.

---

## Step 5: Test the Agent Locally & Run Automated Evaluations

### Interactive Dev UI (`adk web`)
Open `http://localhost:8000` in your browser, select `shop_agent`, and test queries such as:
* *"I need a replacement battery for Latitude 5490"*
* *"Find a compatible adapter for ASUS TUF FX505DT under 3000"*
* *"Add the top recommendation to my cart"*

### Automated Guardrail Evaluation (`adk eval`)
Run the evaluation suite to verify tool trajectories, strict budget filtering, out-of-stock exclusion, and feedback logging:

```bash
docker compose exec recommender_api adk eval shop_agent eval/recommender.evalset.json --config_file_path=shop_agent/test_config.json --print_detailed_results
```

---

## Step 6: Production HTTPS Reverse Proxy Setup (Nginx + Let's Encrypt)

Because modern storefronts serve traffic over HTTPS, place an Nginx reverse proxy with SSL in front of port `8000` (required for `/run_sse` streaming and browser CORS security).

1. **Install Nginx and Certbot on your Linux host:**
   ```bash
   sudo apt update && sudo apt install -y nginx certbot python3-certbot-nginx
   ```

2. **Create `/etc/nginx/sites-available/recommender-api`:**
   ```nginx
   server {
       listen 80;
       server_name https://your-store-domain.com;

       location / {
           proxy_pass http://127.0.0.1:8000;
           proxy_http_version 1.1;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
           proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
           proxy_set_header X-Forwarded-Proto $scheme;

           # Required for Server-Sent Events (/run_sse) streaming
           proxy_set_header Connection "";
           proxy_buffering off;
           proxy_cache off;
           proxy_read_timeout 300s;
       }
   }
   ```

3. **Enable the site and issue an SSL certificate:**
   ```bash
   sudo ln -s /etc/nginx/sites-available/recommender-api /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   sudo certbot --nginx -d https://your-store-domain.com
   ```

4. **Restrict CORS in `server.py`:**
   Update `allow_origins` to accept requests exclusively from your storefront domain:
   ```python
   allow_origins=["https://your-store-domain.com"]
   ```

---

## Step 7: Embed the Storefront Chat Widget

1. Open `widget.html` and set `API_BASE` to `https://your-store-domain.com` and `STORE_URL` to `https://your-store-domain.com`.
2. Add the snippet to your storefront's site-wide footer (e.g., via a Custom HTML block or snippet manager).

---

## API Reference

### 1. Health Check
* **Endpoint:** `GET /health`
* **Response (`200 OK`):**
  ```json
  { "status": "ok" }
  ```

### 2. Initialize or Resume a Persistent Session
* **Endpoint:** `POST /apps/shop_agent/users/{user_id}/sessions/{session_id}`
* **Request Body:**
  ```json
  {
    "state": {
      "active_user_id": "user_1"
    }
  }
  ```
* **Response (`200 OK`):** Returns the persisted session object including `id`, `appName`, `userId`, and initial `state`.

### 3. Send Message (Synchronous JSON Response)
* **Endpoint:** `POST /run`
* **Request Body:**
  ```json
  {
    "app_name": "shop_agent",
    "user_id": "user_1",
    "session_id": "sess_101",
    "new_message": {
      "role": "user",
      "parts": [
        { "text": "Find a replacement battery for Dell Latitude 5490" }
      ]
    }
  }
  ```
Use code with caution.
• Response (200 OK): Returns an array of ADK event objects containing functionCall, functionResponse (structured product cards with sku, woo_id, price, warranty, final_rank_score), and the final assistant text reply.

4. Send Message (Server-Sent Events Streaming)

• Endpoint: POST /run_sse
• Request Body:
  json { "app_name": "shop_agent", "user_id": "user_1", "session_id": "sess_101", "streaming": true, "new_message": { "role": "user", "parts": [ { "text": "Find a 180W adapter for ASUS ROG" } ] } }   
• Response (200 OK, text/event-stream): Streams incremental data: {...} JSON events as tools execute and tokens generate.

5. Trigger LightGBM Retraining

• Endpoint: POST /admin/retrain
• Response (200 OK):
  json { "status": "retraining_started" }   

Step 8: Continuous Learning & Maintenance

Every user click, cart addition, and purchase logged via record_user_feedback is stored in the PostgreSQL interactions table and updates the customer's brand affinity and average spend.

Retrain LightGBM on Live Interactions

Trigger retraining on demand via HTTP POST or schedule it with a daily cron job:
bash curl -X POST https://your-store-domain.com 
shop_agent/ranker.py monitors the modification timestamp of models/lgbm_ranker.txt and hot-reloads the updated model automatically without downtime.

Recommended Cron Schedule (Linux Host)

```cron

Sync live catalog daily at 2:00 AM

0 2 * * * cd /path/to/adk-hybrid-recommender && docker compose exec -T recommender_api python sync_woocommerce_store.py

Retrain LightGBM ranker daily at 3:00 AM

0 3 * * * curl -s -X POST 127.0.0
```

## You can find the vibe coding starting tutorial from my (blog|https://dhirajpatra.blogspot.com/2026/12/how-to-start-vibe-coding-agentic.html ) 
