"""Produce the exact academic preview shape without claiming remote calls."""
from hashlib import sha256
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from rag import Corpus, Settings, batches

SOURCE = Path("material-academico/manual-delta.md")
OUTPUT = Path("ingestion_sample.json")
WIDTH = 650
OVERLAP = 100
DIMENSIONS = 1536
MODEL = "qwen3-embedding:4b"


def segments(text):
    step = WIDTH - OVERLAP
    for start in range(0, len(text), step):
        end = min(start + WIDTH, len(text))
        if end - start < 500:
            start = end - WIDTH
        yield start, end, text[start:end]
        if end == len(text):
            break


def post_batch(batch):
    url = "http://127.0.0.1:11447/api/embed"
    payload = {"model": MODEL, "input": [item[2] for item in batch],
               "dimensions": DIMENSIONS, "truncate": False, "keep_alive":"1m",
               "options": {"num_gpu": 0}}
    with urlopen(Request(url, json.dumps(payload).encode(),
                         {"Content-Type":"application/json"}), timeout=145) as response:
        result = json.load(response)
    assert len(result["embeddings"]) == len(batch)
    assert all(len(vec) == DIMENSIONS for vec in result["embeddings"])
    return result


def main():
    original = SOURCE.read_bytes()
    text = " ".join(original.decode("utf-8").split())
    digest = sha256(original).hexdigest()
    rows = list(segments(text))
    assert len(text.split()) > 1000 and len(rows) >= 5
    assert all(500 <= len(row[2]) <= 800 for row in rows)
    assert all(rows[i][1] - rows[i+1][0] == OVERLAP for i in range(len(rows)-2))
    assert "SUPABASE_URL" not in os.environ and "OPENROUTER_API_KEY" not in os.environ
    all_entries = []
    for batch in batches(rows, 5):
        result = post_batch(batch)
        for (start, end, content), vec in zip(batch, result["embeddings"], strict=True):
            metadata = {"source":SOURCE.name, "chunk_index":len(all_entries), "start_char":start,
                        "end_char":end, "source_sha256":digest, "provider":"ollama-local"}
            all_entries.append({
                "content":content,"metadata":metadata,"openrouter_raw_response":None,
                "local_raw_response":{"model":result["model"],"embedding":vec,
                                      "batch_size":len(batch),
                                      "batch_prompt_eval_count":result.get("prompt_eval_count")}})
    c = Corpus(Settings.load())
    with c.connection() as db:
        db.execute(Path("schema_vectorial.sql").read_text())
        db.execute("DELETE FROM ai_knowledge_base WHERE metadata->>'source'=%s", (SOURCE.name,))
        with db.cursor() as insert:
            insert.executemany(
                "INSERT INTO ai_knowledge_base(content,metadata,embedding) "
                "VALUES (%s,%s::jsonb,%s::extensions.vector)",
                [(e["content"],json.dumps(e["metadata"]),e["local_raw_response"]["embedding"])
                 for e in all_entries],
            )
        observed = db.execute(
            "SELECT count(*) AS loaded, min(extensions.vector_dims(embedding)) AS dimensions "
            "FROM ai_knowledge_base WHERE metadata->>'source'=%s",(SOURCE.name,)
        ).fetchone()
        assert observed == {"loaded":len(rows),"dimensions":1536}
    OUTPUT.write_text(json.dumps(all_entries[:5],ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf8")
    proof={"provider":"Ollama local","model":MODEL,"storage":"PostgreSQL local pgvector",
           "source":SOURCE.name,"words":len(text.split()),"window_characters":WIDTH,"overlap_characters":OVERLAP,
           "loaded":observed["loaded"],"dimensions":observed["dimensions"],"sample_rows":5,
           "supabase":"not executed","openrouter":"not executed"}
    Path("evidencias/carga-1536.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf8")
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
