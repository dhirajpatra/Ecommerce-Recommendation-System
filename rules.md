# This is a eCommerce recommendation system by Agentic AI

## Goal

Build a conversational shopping assistant that recommends products based on budget, style, and use case.

## Framework

Google Agent Development Kit (google-adk) in Python 3.11+.

## Database

PostgreSQL with pgvector and full-text search (tsvector) for single-database hybrid retrieval (or Postgres + Qdrant if separating vector storage).

## ML Layer

A standalone ranker.py module using lightgbm (or a cross-encoder model) that takes retrieved candidates + user context and returns ranked top-K items.

## Guardrails

Never let the LLM invent products or prices. All recommendations must come directly from the ML-ranked tool output.

## Input from user

- Category eg. battery or adapter or charger
- Company
- Laptop Model

## Output from agent

- List of products that match the user's constraints
- Explanation of why the products match the user's constraints