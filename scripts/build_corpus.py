#!/usr/bin/env python3
"""Build the synthetic corpus and golden query set.

The corpus is intentionally small and synthetic. Its purpose is to exercise
the retrieval architecture and the evaluation harness, not to benchmark a
language model. Run from the repository root:

    python3 scripts/build_corpus.py
"""

from __future__ import annotations

import json
from pathlib import Path

TOPICS: dict[str, dict[str, object]] = {
    "python-async": {
        "terms": [
            "asyncio",
            "event loop",
            "coroutine",
            "TaskGroup",
            "cancellation",
            "timeout",
            "queue",
            "lock",
            "semaphore",
            "debugging",
        ],
        "docs": [
            (
                "Asyncio event loop fundamentals",
                "how the event loop schedules coroutines and callbacks",
            ),
            (
                "Coroutines, tasks and futures",
                "the difference between coroutines, tasks and awaitables",
            ),
            (
                "TaskGroup and structured concurrency",
                "running related tasks with structured cancellation",
            ),
            ("Cancellation and timeouts", "propagating cancellation and enforcing deadlines"),
            ("Asyncio queues for backpressure", "bounded queues that slow down producers"),
            ("Locks and semaphores", "coordinating concurrent access to shared resources"),
            ("Debugging asyncio applications", "reading task stacks and event-loop diagnostics"),
            ("Async context managers", "managing resources with async with"),
            ("Threads and executors", "offloading blocking work without stalling the loop"),
            ("Testing asyncio code", "pytest-asyncio and deterministic event-loop tests"),
        ],
    },
    "fastapi": {
        "terms": [
            "FastAPI",
            "routing",
            "dependency injection",
            "Pydantic",
            "validation",
            "OpenAPI",
            "middleware",
            "background task",
            "error handling",
            "async endpoint",
        ],
        "docs": [
            ("FastAPI routing basics", "path operations, routers and response models"),
            ("Dependency injection in FastAPI", "shared dependencies and request-scoped resources"),
            ("Pydantic request validation", "schemas, constraints and custom validators"),
            ("OpenAPI documentation", "generating and customising the schema"),
            ("Middleware and request context", "cross-cutting concerns around each request"),
            ("Background tasks", "small jobs that should not block the response"),
            ("Error handling and status codes", "exception handlers and consistent error bodies"),
            ("Async endpoints and blocking calls", "keeping the event loop responsive"),
            ("Testing FastAPI applications", "httpx transport and dependency overrides"),
            ("Versioning and API contracts", "evolving endpoints without breaking clients"),
        ],
    },
    "sqlalchemy": {
        "terms": [
            "SQLAlchemy",
            "async engine",
            "session",
            "transaction",
            "rollback",
            "relationship",
            "Alembic",
            "connection pool",
            "ORM",
            "migration",
        ],
        "docs": [
            ("SQLAlchemy async engine setup", "creating an async engine and session factory"),
            ("Sessions and unit of work", "when to commit and when to roll back"),
            ("Transactions and isolation", "grouping statements into one atomic unit"),
            ("Relationships and loading", "selectin loading and avoiding N+1 queries"),
            ("Alembic migrations", "versioned schema changes from a clean database"),
            ("Connection pool tuning", "pool size, overflow and pre-ping"),
            ("ORM versus Core queries", "choosing the right abstraction"),
            ("Typing SQLAlchemy models", "mapped columns and narrow types"),
            ("Testing database code", "fixtures, transactions and cleanup"),
            ("Async session pitfalls", "lazy loading and missing awaits"),
        ],
    },
    "postgres": {
        "terms": [
            "PostgreSQL",
            "index",
            "EXPLAIN",
            "MVCC",
            "transaction",
            "JSONB",
            "full-text search",
            "partitioning",
            "vacuum",
            "constraint",
        ],
        "docs": [
            ("PostgreSQL index fundamentals", "B-tree, GIN and GiST indexes"),
            ("Reading EXPLAIN plans", "spotting sequential scans and bad estimates"),
            ("MVCC and visibility", "how readers and writers avoid blocking each other"),
            ("Transactions and savepoints", "atomic changes and partial rollbacks"),
            ("JSONB storage and queries", "flexible documents beside relational columns"),
            ("Full-text search with tsvector", "websearch queries and ranking"),
            ("Partitioning large tables", "range and hash partitions"),
            ("Vacuum and bloat", "autovacuum tuning and dead tuples"),
            ("Constraints that protect data", "unique, check and foreign keys"),
            ("Connection management", "pooling, timeouts and server limits"),
        ],
    },
    "pgvector": {
        "terms": [
            "pgvector",
            "vector column",
            "cosine distance",
            "HNSW",
            "IVFFlat",
            "embedding",
            "nearest neighbour",
            "index",
            "dimension",
            "similarity",
        ],
        "docs": [
            ("pgvector vector columns", "storing fixed-dimension embeddings in PostgreSQL"),
            ("Cosine distance queries", "using the <=> operator for similarity search"),
            ("HNSW index trade-offs", "fast approximate search at the cost of memory"),
            ("IVFFlat index trade-offs", "building lists and tuning probes"),
            ("Choosing embedding dimensions", "storage, speed and model compatibility"),
            ("Filtering vector results", "combining metadata filters with nearest neighbours"),
            ("Bulk loading embeddings", "COPY, batching and index maintenance"),
            ("Evaluating vector recall", "measuring approximate index quality"),
            ("pgvector index maintenance", "rebuilds, vacuum and query plans"),
            ("Hybrid search with pgvector", "combining vector candidates with lexical results"),
        ],
    },
    "retrieval": {
        "terms": [
            "BM25",
            "lexical search",
            "vector search",
            "hybrid search",
            "reciprocal rank fusion",
            "RRF",
            "reranking",
            "recall",
            "MRR",
            "nDCG",
        ],
        "docs": [
            (
                "BM25 scoring basics",
                "term frequency, inverse document frequency and length normalisation",
            ),
            ("Lexical search with PostgreSQL", "websearch queries and rank functions"),
            ("Vector search basics", "embeddings and cosine similarity"),
            ("Hybrid retrieval", "combining lexical and vector candidates"),
            ("Reciprocal Rank Fusion", "merging ranked lists without score calibration"),
            ("Reranking candidates", "a second model over the first-stage results"),
            ("Recall@k and MRR", "two complementary retrieval metrics"),
            ("nDCG for graded relevance", "discounting results lower in the list"),
            ("Golden query sets", "building a small, stable evaluation corpus"),
            ("Snippets and result presentation", "showing the matching passage"),
        ],
    },
    "testing": {
        "terms": [
            "pytest",
            "fixture",
            "parametrization",
            "Testcontainers",
            "integration test",
            "CI",
            "coverage",
            "assertion",
            "factory",
            "flaky test",
        ],
        "docs": [
            ("Pytest fixtures", "setup, teardown and dependency injection"),
            ("Parametrized tests", "one test body across many inputs"),
            ("Integration tests with Testcontainers", "ephemeral databases and brokers"),
            ("Testing database migrations", "upgrade, downgrade and schema assertions"),
            ("CI test matrices", "running unit and integration suites separately"),
            ("Coverage without vanity", "measuring behaviour, not line count"),
            ("Flaky tests and timing", "deterministic waits and bounded retries"),
            ("Assertions with useful messages", "making failures easy to diagnose"),
            ("Test factories", "building valid objects with minimal noise"),
            ("Contract tests for APIs", "checking request and response shapes"),
        ],
    },
    "docker": {
        "terms": [
            "Docker",
            "image",
            "layer",
            "compose",
            "healthcheck",
            "volume",
            "network",
            "multi-stage build",
            "entrypoint",
            "environment variable",
        ],
        "docs": [
            ("Docker image layers", "caching, ordering and image size"),
            ("Multi-stage builds", "separating build tools from the runtime image"),
            ("Docker Compose services", "local dependencies with healthchecks"),
            ("Container healthchecks", "distinguishing started from ready"),
            ("Volumes and persistence", "keeping database data across restarts"),
            ("Container networks", "service discovery and port publishing"),
            ("Environment variables and secrets", "configuration without baking credentials"),
            ("Entrypoints and signals", "graceful shutdown in containers"),
            ("Docker security basics", "non-root users and minimal images"),
            ("Debugging containers", "logs, exec and inspect"),
        ],
    },
    "linux": {
        "terms": [
            "Linux",
            "systemd",
            "permissions",
            "logs",
            "networking",
            "process",
            "cron",
            "SSH",
            "disk",
            "package manager",
        ],
        "docs": [
            ("Systemd service units", "dependencies, restarts and journals"),
            ("Linux file permissions", "users, groups and least privilege"),
            ("Reading logs with journalctl", "filtering by unit and time"),
            ("Linux networking basics", "interfaces, routes and DNS"),
            ("Processes and signals", "foreground, background and graceful stops"),
            ("Cron and timers", "scheduling recurring work"),
            ("SSH keys and access", "hardening remote administration"),
            ("Disk usage troubleshooting", "finding large files and inode pressure"),
            ("Package management", "installing, pinning and upgrading safely"),
            ("Linux performance triage", "CPU, memory and I/O first checks"),
        ],
    },
    "observability": {
        "terms": [
            "observability",
            "Prometheus",
            "Grafana",
            "metric",
            "log",
            "trace",
            "OpenTelemetry",
            "alert",
            "dashboard",
            "SLO",
        ],
        "docs": [
            ("Prometheus metrics", "counters, gauges and histograms"),
            ("Grafana dashboards", "panels that answer operational questions"),
            ("Structured logs", "fields, levels and correlation ids"),
            ("Distributed traces", "spans across service boundaries"),
            ("OpenTelemetry instrumentation", "traces, metrics and logs in one SDK"),
            ("Alert design", "actionable alerts with clear ownership"),
            ("SLOs and error budgets", "measuring reliability from the user perspective"),
            ("Cardinality control", "keeping label sets bounded"),
            ("Infrastructure monitoring", "CPU, memory, disk and network"),
            ("Post-incident review", "turning an outage into follow-up work"),
        ],
    },
    "queues": {
        "terms": [
            "RabbitMQ",
            "exchange",
            "queue",
            "retry",
            "dead letter queue",
            "DLQ",
            "idempotency",
            "at-least-once",
            "prefetch",
            "acknowledgement",
        ],
        "docs": [
            ("RabbitMQ exchanges and queues", "direct, topic and fanout routing"),
            ("Retry queues with TTL", "delaying redelivery without blocking the head"),
            ("Dead letter queues", "isolating messages that keep failing"),
            ("Idempotent consumers", "handling duplicate delivery safely"),
            ("At-least-once delivery", "why exactly-once is a different problem"),
            ("Prefetch and concurrency", "balancing throughput and fairness"),
            ("Acknowledgements and redelivery", "ack, nack and requeue semantics"),
            ("Backoff strategies", "fixed, linear and exponential delays"),
            ("Poison messages", "validating payloads before processing"),
            ("Operational queue checks", "depth, consumers and dead letters"),
        ],
    },
    "data-quality": {
        "terms": [
            "data quality",
            "normalisation",
            "deduplication",
            "record linkage",
            "fuzzy matching",
            "blocking",
            "precision",
            "recall",
            "OCR",
            "validation",
        ],
        "docs": [
            ("Text normalisation", "case folding, accents and whitespace"),
            ("Deduplication strategies", "exact keys versus fuzzy matching"),
            ("Record linkage", "matching entities across data sources"),
            ("Fuzzy string matching", "Jaro-Winkler and edit distance"),
            ("Blocking for scale", "reducing candidate pairs safely"),
            ("Precision and recall", "measuring match quality against ground truth"),
            ("OCR cleanup", "removing scan noise and repeated headers"),
            ("Data validation rules", "rejecting bad records early"),
            ("Human review queues", "escalating ambiguous matches"),
            ("Entity clustering", "union-find over pairwise matches"),
        ],
    },
}

TEMPLATES = [
    "A practical note on {focus}. It covers {a}, {b}, and {c}, with examples and trade-offs.",
    (
        "This document explains {focus}. The main topics are {a}, {b}, and {c}, "
        "plus common failure modes."
    ),
    (
        "Reference notes about {focus} for backend engineers. "
        "It compares {a}, {b}, and {c} in realistic scenarios."
    ),
]

DISTRACTORS = [
    "kubernetes",
    "terraform",
    "graphql",
    "kafka",
    "react",
    "typescript",
    "elixir",
    "rust",
    "salesforce",
    "sap",
    "mainframe",
    "cobol",
]

SECOND_QUERIES = {
    "python-async": "TaskGroup coroutine cancellation",
    "fastapi": "FastAPI response model OpenAPI",
    "sqlalchemy": "SQLAlchemy connection pool Alembic migration",
    "postgres": "PostgreSQL EXPLAIN MVCC transaction",
    "pgvector": "pgvector IVFFlat vector column index",
    "retrieval": "BM25 lexical vector search recall",
    "testing": "pytest parametrization assertions coverage",
    "docker": "Docker image layers volumes networks",
    "linux": "Linux networking processes disk troubleshooting",
    "observability": "observability alerts dashboards SLO cardinality",
    "queues": "RabbitMQ exchanges prefetch acknowledgement backoff",
    "data-quality": "data normalization deduplication blocking",
}

FIRST_QUERIES = {
    "python-async": "asyncio event loop cancellation timeout",
    "fastapi": "FastAPI dependency injection Pydantic validation",
    "sqlalchemy": "SQLAlchemy async session transaction rollback",
    "postgres": "PostgreSQL full text search GIN index",
    "pgvector": "pgvector HNSW cosine distance embeddings",
    "retrieval": "hybrid retrieval reciprocal rank fusion BM25",
    "testing": "pytest fixtures integration tests Testcontainers",
    "docker": "Docker compose healthcheck multi-stage build",
    "linux": "Linux systemd logs permissions",
    "observability": "Prometheus Grafana metrics OpenTelemetry traces",
    "queues": "RabbitMQ retries dead letter queue idempotency",
    "data-quality": "record linkage fuzzy matching precision recall",
}


def build() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    corpus: list[dict[str, object]] = []
    golden: list[dict[str, object]] = []

    for topic_index, (topic, config) in enumerate(TOPICS.items()):
        terms = list(config["terms"])  # type: ignore[arg-type]
        docs = list(config["docs"])  # type: ignore[arg-type]
        slugs: list[str] = []

        for doc_index, (title, focus) in enumerate(docs, start=1):
            slug = f"{topic}-{doc_index:02d}"
            slugs.append(slug)
            rotated = [terms[(doc_index + offset) % len(terms)] for offset in range(3)]
            body = f"{title}. " + TEMPLATES[doc_index % len(TEMPLATES)].format(
                focus=focus,
                a=rotated[0],
                b=rotated[1],
                c=rotated[2],
            )
            corpus.append(
                {
                    "slug": slug,
                    "title": title,
                    "body": body,
                    "metadata": {"topic": topic, "source": "synthetic"},
                }
            )

        golden.append(
            {
                "query": f"{FIRST_QUERIES[topic]} {DISTRACTORS[topic_index]}",
                "relevant": slugs[:3],
            }
        )
        golden.append(
            {
                "query": SECOND_QUERIES[topic],
                "relevant": slugs[:3],
            }
        )

    return corpus, golden


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    corpus, golden = build()
    (root / "data").mkdir(exist_ok=True)
    with (root / "data/corpus.jsonl").open("w", encoding="utf-8") as handle:
        for record in corpus:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (root / "data/golden.jsonl").open("w", encoding="utf-8") as handle:
        for record in golden:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(corpus)} documents and {len(golden)} golden queries")


if __name__ == "__main__":
    main()
