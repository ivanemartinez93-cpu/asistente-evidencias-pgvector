# Asistente de evidencias con pgvector

Chatbot de documentación técnica con FastAPI, PostgreSQL y pgvector. El proyecto incorpora el esquema, ingesta real de embeddings, recuperación por coseno, prompt y respuesta con cita verificable. El corpus público es ficticio.

## Endpoint HTTPS de la entrega

[POST /api/chat](https://pixels-outlined-picking-legendary.trycloudflare.com/api/chat) · [Swagger](https://pixels-outlined-picking-legendary.trycloudflare.com/docs)

La URL corresponde a una demostración temporal publicada con Cloudflare Quick Tunnel. El backend corrió en el equipo durante la evaluación. Coderhouse aprobó el proyecto final y luego se cerró el túnel. La captura y el recibo HTTPS conservan la prueba. La instancia pública tiene un rol SQL de solo lectura filtrado al corpus de ejemplo, acepta las preguntas de la lista sintética y admite una consulta en curso. Las rutas locales se pueden reproducir cuando termine el túnel.

## Comando curl usado durante la evaluación

```sh
curl --json '{"query":"¿Cuándo se confirma el ACK?"}'   https://pixels-outlined-picking-legendary.trycloudflare.com/api/chat
```

Para reproducir el comando con el mismo contrato, cambiá la URL a `http://127.0.0.1:18470/api/chat`. La respuesta incluye `answer` y la fuente con nombre, SHA-256, fragmento y rango de líneas. La lista pública también contiene preguntas sin evidencia para comprobar la abstención.

## Captura y resultados

- [Captura de curl y respuesta HTTP 200](evidencias/respuesta-http.jpg)
- [Transcripción del resultado HTTPS](evidencias/http-publico.json)
- [Evaluación de siete consultas](evidencias/evaluacion-demo.json)
- [Salida de embeddings de ejemplo](evidencias/vectores-demo.json)
- [Estado de conexiones y variables](setup_status.json)
- [Prompt y carga de solicitud de ejemplo](pipeline_rag.json)

El control obtuvo cinco citas de los documentos esperados y dos abstenciones. Las citas de la demostración fueron comprobadas contra el texto de origen. La comparación exploratoria, con un único documento relevante por consulta, dio el mismo resultado a la búsqueda léxica en español y a la vectorial para los cinco casos con respuesta conocida. Este corpus corto no permite estimar resultados para documentación arbitraria.

## Arquitectura y reproducción local

1. PostgreSQL 16 + pgvector 0.8.1. El script [schema.sql](sql/schema.sql) crea una tabla vector(768), un HNSW con métrica coseno y una función de recuperación con límite y umbral.
2. Ingesta Markdown en ventanas de hasta 120 palabras con 20 de solapamiento, nombres, rangos y huellas de fuente. Se vectoriza en lotes de hasta 10. La actualización transaccional evita filas duplicadas y estados parciales.
3. El servidor genera la representación de la consulta con EmbeddingGemma. Recupera el primer fragmento por coseno si supera el mínimo 0,28 de este piloto.
4. Qwen2.5:1.5b selecciona un extracto literal con un prompt acotado. El backend valida que el extracto aparezca en el fragmento y se abstiene si falta soporte. La coincidencia literal comprueba fidelidad a la fuente.

```sh
docker compose -p centaurus-rag-piloto up -d --wait
python -m pip install -r requirements.txt
OLLAMA_HOST=127.0.0.1:11447 OLLAMA_NO_CLOUD=1 ollama serve
# En otra terminal, con el mismo OLLAMA_HOST
OLLAMA_HOST=127.0.0.1:11447 ollama pull embeddinggemma
OLLAMA_HOST=127.0.0.1:11447 ollama pull qwen2.5:1.5b
python rag.py init
python rag.py ingest --evidence evidencias/vectores-demo.json corpus/*.md
python -m uvicorn app:app --host 127.0.0.1 --port 18470
python verify_rag.py --url http://127.0.0.1:18470 --output evidencias/evaluacion-demo.json
```

Para replicar el modo público de prueba, aplicar [demo_reader.sql](sql/demo_reader.sql) en la instancia local. Configurar `RAG_PUBLIC_DEMO=1`, un DSN con el rol restringido de ese script y un túnel solo al puerto 18470. El rol no puede leer el ámbito privado ni crear filas. Conservá el puente solo durante la prueba.

## Correcciones de las preentregas
- [DDL académico de 1536 dimensiones](schema_vectorial.sql) con la firma solicitada, respaldado por [una prueba SQL](evidencias/schema-1536-verificado.json).
- [Muestra de ingesta](ingestion_sample.json) con cinco fragmentos de 650 caracteres. Se usó [un manual ficticio de más de 1000 palabras](material-academico/manual-delta.md) y se cargaron 13 fragmentos de 1536 dimensiones en [PostgreSQL local](evidencias/carga-1536.json), con el [script reproducible](ingest_academic.py). El campo de respuesta de OpenRouter queda vacío y la respuesta real está identificada como Ollama local.

## Proveedores y configuración

`.env.example` enumera las variables y los valores de muestra. La prueba funciona con PostgreSQL y dos modelos locales de Ollama. Para una demo académica en Supabase y OpenRouter, se incluye un perfil opcional y su SQL. Aplicar [schema.sql](sql/schema.sql) y [supabase_rpc.sql](sql/supabase_rpc.sql), usar una conexión TLS al PostgreSQL de Supabase para la ingesta y definir `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `MODEL_API_BASE=https://openrouter.ai/api/v1`, `OPENROUTER_API_KEY`, `EMBED_MODEL=openai/text-embedding-3-small` y un `CHAT_MODEL` habilitado. El adaptador pasa `dimensions=768` a OpenRouter y usa `/rest/v1/rpc/match_documents` de Supabase para las consultas. Reindexar al cambiar el modelo. Ese perfil remoto queda sin ejecutar. Las credenciales se definen en el entorno del servicio y el archivo .env real se excluye de Git.

[pgvector](https://github.com/pgvector/pgvector) · [Embeddings de OpenRouter](https://openrouter.ai/docs/api_reference/embeddings) · [Ollama y API compatible](https://docs.ollama.com/api/openai-compatibility)
