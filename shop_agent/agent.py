from google.adk.agents.llm_agent import Agent
from google.adk.tools.tool_context import ToolContext
from .db import hybrid_search, get_user_profile, log_interaction, get_related_upsells
from .ranker import rerank_candidates


def recommend_products(
    query: str,
    tool_context: ToolContext,
    user_id: str | None = None,
    category: str | None = None,
    max_price: float | None = None,
) -> dict:
    """
    Retrieves in-stock products via PostgreSQL + pgvector hybrid search (RRF),
    re-ranks them using LightGBM + profit margin optimization, and returns top matches.
    """
    active_user = user_id or tool_context.state.get("active_user_id", "user_1")
    active_budget = max_price if max_price is not None else tool_context.state.get("last_budget")
    active_category = category or tool_context.state.get("last_category")

    tool_context.state["active_user_id"] = active_user
    tool_context.state["last_query"] = query
    if max_price is not None:
        tool_context.state["last_budget"] = max_price
    if category is not None:
        tool_context.state["last_category"] = category

    user_profile = get_user_profile(active_user)
    candidates = hybrid_search(
        query_text=query,
        category=active_category,
        max_price=active_budget,
        limit=30,
    )

    if not candidates:
        return {
            "status": "empty",
            "message": "No in-stock products matched those exact filters.",
            "recommendations": [],
        }

    top_items = rerank_candidates(user_profile, candidates, top_k=3)
    tool_context.state["last_rrf_map"] = {
        item["sku"]: item["hybrid_rrf_score"] for item in top_items
    }

    return {
        "status": "success",
        "user_profile": user_profile,
        "recommendations": top_items,
    }


def upsell_related_products(sku: str, max_items: int = 2) -> dict:
    """
    Retrieves high-margin complementary accessories or bundle upgrades for a given product SKU.
    Call this for the #1 recommended product or right after a user adds an item to cart/purchases.
    """
    upsells = get_related_upsells(sku=sku, max_items=max_items)
    return {
        "base_sku": sku,
        "upsell_items": upsells,
    }


def record_user_feedback(
    sku: str,
    event_type: str,
    tool_context: ToolContext,
) -> dict:
    """Logs 'click', 'cart', or 'purchase' into PostgreSQL to update user affinity."""
    active_user = tool_context.state.get("active_user_id", "user_1")
    last_query = tool_context.state.get("last_query", "direct_selection")
    rrf_score = float(tool_context.state.get("last_rrf_map", {}).get(sku, 0.02))

    return log_interaction(
        user_id=active_user,
        sku=sku,
        query_text=last_query,
        event_type=event_type,
        hybrid_rrf_score=rrf_score,
    )


def reset_search_filters(tool_context: ToolContext) -> dict:
    """Clears remembered category and budget constraints when switching product types."""
    tool_context.state["last_budget"] = None
    tool_context.state["last_category"] = None
    return {"status": "cleared"}


root_agent = Agent(
    model="gemini-2.5-flash",
    name="ecom_recommender_agent",
    description="AI shopping assistant with margin-aware LightGBM ranking and complementary product upselling.",
    instruction="""
You are an expert laptop parts & accessories shopping assistant.

Rules:
1. Never invent SKUs, part numbers, voltages, capacities, or prices. Only recommend products returned by `recommend_products`.
2. Always check `compatible_part_numbers` and `laptop_models` in the tool response to confirm the battery matches the user's exact laptop model or OEM part number before recommending it.
3. If a customer asks for a laptop battery without stating their laptop model or part number (e.g., "I need a Dell battery"), ask for their laptop model number or existing battery part number first.
4. Never mention internal metrics like "margin", "RRF score", or "ML rank score" to the user.
5. Call `upsell_related_products` on the #1 matched SKU to suggest compatible spares or higher-capacity alternatives when relevant, and call `record_user_feedback` whenever a user clicks, adds to cart, or buys an item.
6. Always state that the product includes a **6-Month Warranty** along with the price in ₹, stock availability, and verified compatible laptop models/part numbers.
""",
    tools=[
        recommend_products,
        upsell_related_products,
        record_user_feedback,
        reset_search_filters,
    ],
)
