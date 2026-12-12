-- Optional permissions for a synthetic Supabase project.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='service_role') THEN
        GRANT USAGE ON SCHEMA public, extensions TO service_role;
        GRANT SELECT ON public.document_chunks TO service_role;
        GRANT EXECUTE ON FUNCTION public.match_documents(text, extensions.vector, integer, double precision)
            TO service_role;
    END IF;
END $$;
