-- Serving schema for the MovieLens Recommender module.
--
-- Only the precomputed item-to-item table is loaded. The published artifact is the two
-- Parquet exports, and a movie page needs one indexed lookup to answer "more like this",
-- so the table below is the whole serving surface.
--
-- The pgvector variant (item latent factors plus an HNSW cosine index) is documented in
-- the dataset card for anyone who wants to compose a query vector, and is deliberately
-- not created here: an empty table in a serving database is a bug waiting to be read as
-- "no data" instead of "not served".

CREATE TABLE IF NOT EXISTS movie_item_recommendations (
    source_tmdb_id BIGINT NOT NULL,
    recommended_tmdb_id BIGINT NOT NULL,
    rank SMALLINT NOT NULL,
    similarity_score REAL NOT NULL,
    model_version TEXT NOT NULL,
    PRIMARY KEY (source_tmdb_id, rank)
);

-- The site reads by source_tmdb_id, which the primary key already covers; this index
-- answers the reverse question ("which movies point at this one") during audits.
CREATE INDEX IF NOT EXISTS idx_movie_item_recs_recommended
    ON movie_item_recommendations (recommended_tmdb_id);
