-- Neon PostgreSQL + pgvector schema for the Plot RAG pipeline (S5).
--
-- Generations are written under a fresh name and promoted by alias, so a
-- re-index never leaves the site pointing at a half-written vector table.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_index_generation (
    generation TEXT PRIMARY KEY,
    embedder_name TEXT NOT NULL,
    embedder_dim INTEGER NOT NULL,
    document_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    origin_counts JSONB NOT NULL,
    distance_metric TEXT NOT NULL DEFAULT 'cosine',
    schema_version TEXT NOT NULL,
    chunk_target_chars INTEGER NOT NULL DEFAULT 0,
    chunk_overlap_chars INTEGER NOT NULL DEFAULT 0,
    top_n INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS rag_chunk_vector (
    generation TEXT NOT NULL REFERENCES rag_index_generation (generation) ON DELETE CASCADE,
    tmdb_id BIGINT NOT NULL,
    chunk_ordinal INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    origin TEXT NOT NULL,
    title TEXT,
    year INTEGER,
    plot_source TEXT,
    plot_license TEXT,
    text TEXT NOT NULL,
    embedding VECTOR(768) NOT NULL,
    PRIMARY KEY (generation, tmdb_id, chunk_ordinal)
);

CREATE INDEX IF NOT EXISTS idx_rag_chunk_vector_generation
    ON rag_chunk_vector (generation);

CREATE INDEX IF NOT EXISTS idx_rag_chunk_vector_embedding_hnsw
    ON rag_chunk_vector
    USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS rag_index_alias (
    alias TEXT PRIMARY KEY,
    generation TEXT NOT NULL REFERENCES rag_index_generation (generation) ON DELETE CASCADE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
