CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
SET search_path TO public, extensions;
CREATE TABLE IF NOT EXISTS public.document_chunks (
    scope text NOT NULL,
    source text NOT NULL,
    source_hash text NOT NULL,
    part integer NOT NULL,
    from_line integer NOT NULL,
    to_line integer NOT NULL,
    content text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding extensions.vector(768) NOT NULL,
    PRIMARY KEY (scope, source, part),
    CHECK (from_line > 0 AND to_line >= from_line)
);
ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;
CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx ON public.document_chunks
    USING hnsw (embedding extensions.vector_cosine_ops);
CREATE INDEX IF NOT EXISTS document_chunks_content_idx ON public.document_chunks
    USING gin (to_tsvector('spanish', content));
CREATE OR REPLACE FUNCTION public.match_documents(
    p_scope text, p_embedding extensions.vector(768), p_count integer DEFAULT 4,
    p_min_similarity double precision DEFAULT 0
)
RETURNS TABLE (source text, source_hash text, part integer, from_line integer, to_line integer,
               content text, similarity double precision)
LANGUAGE sql STABLE SECURITY INVOKER
SET search_path = public, extensions, pg_temp
AS $$
    SELECT d.source, d.source_hash, d.part, d.from_line, d.to_line, d.content,
           1 - (d.embedding <=> p_embedding) AS similarity
    FROM public.document_chunks d
    WHERE d.scope = p_scope AND 1 - (d.embedding <=> p_embedding) >= p_min_similarity
    ORDER BY d.embedding <=> p_embedding, d.source, d.part
    LIMIT least(greatest(p_count, 1), 12)
$$;
REVOKE EXECUTE ON FUNCTION public.match_documents(text, extensions.vector, integer, double precision) FROM PUBLIC;
