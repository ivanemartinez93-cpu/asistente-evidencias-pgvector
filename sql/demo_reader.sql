-- Optional role for the disposable synthetic demo only.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='rag_public_demo') THEN
        CREATE ROLE rag_public_demo LOGIN PASSWORD 'demo-synthetic-read-only';
    END IF;
END $$;
GRANT USAGE ON SCHEMA public, extensions TO rag_public_demo;
GRANT SELECT ON public.document_chunks TO rag_public_demo;
GRANT EXECUTE ON FUNCTION public.match_documents(text, extensions.vector, integer, double precision)
    TO rag_public_demo;
DROP POLICY IF EXISTS synthetic_only ON public.document_chunks;
CREATE POLICY synthetic_only ON public.document_chunks FOR SELECT TO rag_public_demo
    USING (scope='demo');
