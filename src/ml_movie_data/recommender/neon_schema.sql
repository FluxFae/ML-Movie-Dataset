-- Neon PostgreSQL + pgvector schema for the MovieLens Recommender module.
-- Supports both 0-user item-to-item recommendations and real-time user fold-in.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS movie_latent_vectors (
    tmdb_id BIGINT PRIMARY KEY,
    movielens_id BIGINT NOT NULL UNIQUE,
    train_positive_count INTEGER NOT NULL,
    embedding VECTOR(64) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_movie_latent_vectors_hnsw
    ON movie_latent_vectors
    USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS movie_item_recommendations (
    source_tmdb_id BIGINT NOT NULL,
    recommended_tmdb_id BIGINT NOT NULL,
    rank SMALLINT NOT NULL,
    similarity_score REAL NOT NULL,
    model_version TEXT NOT NULL,
    PRIMARY KEY (source_tmdb_id, rank)
);

CREATE INDEX IF NOT EXISTS idx_movie_item_recs_recommended
    ON movie_item_recommendations (recommended_tmdb_id);

CREATE TABLE IF NOT EXISTS recommender_metrics_snapshots (
    run_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    metrics_json JSONB NOT NULL,
    gates_passed BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
