import os
import uvicorn
from fastapi import BackgroundTasks
from google.adk.cli.fast_api import get_fast_api_app
from retrain_from_postgres import retrain_ranker

AGENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Convert standard postgresql:// URL to postgresql+asyncpg:// for ADK DatabaseSessionService
raw_db_url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@db:5432/ecom_rec")
async_db_url = raw_db_url.replace("postgresql://", "postgresql+asyncpg://", 1)

app = get_fast_api_app(
    agents_dir=AGENT_DIR,
    session_service_uri=async_db_url,
    allow_origins=["*"],
    web=True,
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/admin/retrain")
def trigger_retrain(background_tasks: BackgroundTasks):
    background_tasks.add_task(retrain_ranker)
    return {"status": "retraining_started"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
