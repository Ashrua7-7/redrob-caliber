"""
jd.py — Job description decomposed into atomic, weighted requirements.

Decomposed directly from the actual job_description.docx content for this challenge.
tier: 'must' = near-disqualifier if absent | 'nice' = bonus
weight: relative importance (must-haves sum > nice-to-haves)
"""

JD_REQUIREMENTS = [
    # ── MUST-HAVE (top 3 are hard gates) ─────────────────────────────────────
    {
        "id": "prod_embeddings_retrieval",
        "tier": "must",
        "weight": 2.5,
        "query": (
            "production embedding pipeline retrieval system semantic search "
            "vector embeddings deployed at scale millions of queries"
        ),
        "keywords": [
            "embedding", "retrieval", "semantic search", "vector search",
            "dense retrieval", "faiss", "annoy", "pinecone", "weaviate",
            "production", "deployed", "at scale"
        ]
    },
    {
        "id": "vector_db_hybrid_search",
        "tier": "must",
        "weight": 2.2,
        "query": (
            "vector database hybrid search BM25 dense sparse retrieval "
            "elasticsearch opensearch pgvector qdrant chromadb"
        ),
        "keywords": [
            "vector db", "vector database", "hybrid search", "bm25",
            "elasticsearch", "opensearch", "pgvector", "qdrant",
            "chromadb", "pinecone", "weaviate", "milvus"
        ]
    },
    {
        "id": "ml_engineering_production",
        "tier": "must",
        "weight": 2.0,
        "query": (
            "machine learning engineering production system model serving "
            "mlops inference pipeline CI/CD kubernetes docker"
        ),
        "keywords": [
            "ml engineer", "machine learning", "model serving", "inference",
            "mlops", "model deployment", "kubernetes", "docker", "airflow",
            "feature store", "production ml"
        ]
    },
    {
        "id": "llm_rag_experience",
        "tier": "must",
        "weight": 1.8,
        "query": (
            "large language model LLM RAG retrieval augmented generation "
            "prompt engineering fine-tuning GPT BERT transformer"
        ),
        "keywords": [
            "llm", "large language model", "rag", "retrieval augmented",
            "gpt", "bert", "transformer", "prompt engineering",
            "fine-tuning", "fine-tune", "lora", "qlora"
        ]
    },
    {
        "id": "recommendation_ranking_systems",
        "tier": "must",
        "weight": 1.7,
        "query": (
            "recommendation system ranking system collaborative filtering "
            "two-tower model learning to rank NDCG candidate generation"
        ),
        "keywords": [
            "recommendation", "ranking", "collaborative filtering",
            "two-tower", "learning to rank", "ltr", "ndcg", "map@k",
            "candidate generation", "retrieval ranking"
        ]
    },
    # ── NICE-TO-HAVE ─────────────────────────────────────────────────────────
    {
        "id": "python_deep_learning_frameworks",
        "tier": "nice",
        "weight": 1.2,
        "query": (
            "Python PyTorch TensorFlow JAX deep learning framework "
            "neural network training GPU cluster"
        ),
        "keywords": [
            "python", "pytorch", "tensorflow", "jax", "keras",
            "hugging face", "transformers library", "deep learning"
        ]
    },
    {
        "id": "data_engineering_scale",
        "tier": "nice",
        "weight": 1.0,
        "query": (
            "data engineering Spark Kafka data pipeline distributed computing "
            "ETL large scale data processing"
        ),
        "keywords": [
            "spark", "kafka", "data pipeline", "etl", "data engineering",
            "distributed", "flink", "databricks", "dbt"
        ]
    },
    {
        "id": "experimentation_ab_testing",
        "tier": "nice",
        "weight": 0.9,
        "query": (
            "A/B testing experimentation statistical significance online experiments "
            "causal inference conversion rate"
        ),
        "keywords": [
            "a/b test", "ab test", "experimentation", "statistical significance",
            "causal inference", "experiment platform"
        ]
    },
    {
        "id": "team_leadership_mentoring",
        "tier": "nice",
        "weight": 0.8,
        "query": "technical lead team management mentoring engineers senior staff principal",
        "keywords": [
            "tech lead", "team lead", "engineering manager", "mentoring",
            "staff engineer", "principal engineer", "lead", "managed a team"
        ]
    },
    {
        "id": "nlp_text_processing",
        "tier": "nice",
        "weight": 0.9,
        "query": (
            "natural language processing NLP text classification named entity "
            "tokenization sentence embeddings information extraction"
        ),
        "keywords": [
            "nlp", "natural language", "text classification", "named entity",
            "tokenization", "sentence transformer", "spacy", "nltk"
        ]
    },
    {
        "id": "years_experience_senior",
        "tier": "must",
        "weight": 1.5,
        "query": "5+ years senior AI ML engineer experience professional",
        "keywords": []   # handled by structured features, not text matching
    },
]

MUST_HAVE_IDS = [r["id"] for r in JD_REQUIREMENTS if r["tier"] == "must"]
TOP3_MUST_HAVE = MUST_HAVE_IDS[:3]   # hardest gates


def get_xenc_requirements(requirements=None):
    """Must-have requirements with real text keywords — used for cross-encoder
    scoring (the structure-only 'years_experience_senior' requirement is excluded
    since it has no keywords to match against evidence text). Accepts an
    explicit requirements list so it also works on a JD_REQUIREMENTS restored
    from a pickled artifact, not just the module-level constant."""
    reqs = requirements if requirements is not None else JD_REQUIREMENTS
    return [r for r in reqs if r["tier"] == "must" and r["keywords"]]
