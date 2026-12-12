import argparse
import json
from collections import Counter
from math import log2
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rag import Corpus, Settings


def call(base, route, body=None):
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urlopen(Request(base + route, data, {"Content-Type": "application/json"}), timeout=100) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def summarize(rows, method):
    ranks = [row[method].index(row["expected"]) + 1 if row["expected"] in row[method] else None
             for row in rows if row["expected"]]
    n = len(ranks)
    return {"queries": n, "hit_at_1": sum(rank == 1 for rank in ranks) / n,
            "recall_at_3": sum(rank is not None and rank <= 3 for rank in ranks) / n,
            "ndcg_at_3": sum(1 / log2(rank + 1) for rank in ranks if rank and rank <= 3) / n}


def doc_names(rows):
    return list(dict.fromkeys(row["source"] for row in rows))[:3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default="demo", choices=("demo", "local-evidence"))
    parser.add_argument("--url")
    parser.add_argument("--questions", type=Path, default=Path("corpus/consultas.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    corpus = Corpus(Settings.load(args.scope))
    with corpus.connection() as conn:
        counts = conn.execute(
            "SELECT count(*) AS chunks, count(DISTINCT source) AS files, "
            "min(extensions.vector_dims(embedding)) AS dimensions FROM public.document_chunks "
            "WHERE scope=%s", (args.scope,)
        ).fetchone()
        version = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
        index = conn.execute("SELECT indexdef FROM pg_indexes WHERE indexname='document_chunks_embedding_idx'").fetchone()
    assert counts["dimensions"] == 768 and "hnsw" in index["indexdef"]
    if args.url:
        assert call(args.url, "/health")[0] == 200
        assert call(args.url, "/api/chat", {"query":" "})[0] == 422
    outputs = []
    for question, expected in json.loads(args.questions.read_text(encoding="utf-8-sig")):
        started = perf_counter()
        vector_rows = corpus.retrieve(question, limit=8, minimum=0)
        lexical_rows = corpus.retrieve(question, limit=8, method="lexical")
        if args.url:
            http, response = call(args.url, "/api/chat", {"query": question})
            assert http == 200, (http, response)
        else:
            response = corpus.chat(question)
        source = response["source"]
        if source:
            row = next(item for item in vector_rows if all(
                item[key] == source[key] for key in ("source_hash","source","part","from_line","to_line")
            ))
            assert response["answer"] in " ".join(row["content"].split())
        correct = source["source"] == expected if source else expected is None
        outputs.append({"question": question, "expected": expected, "lexical": doc_names(lexical_rows),
                        "vector": doc_names(vector_rows), "citation_matches_expected": correct,
                        "response": response, "elapsed_ms": round(1000*(perf_counter()-started))})
    matches = Counter("supported" if row["expected"] and row["citation_matches_expected"] else
                      "abstained" if not row["expected"] and row["citation_matches_expected"] else
                      "review" for row in outputs)
    result = {"scope": args.scope, **counts, "pgvector": version["extversion"], "hnsw": True,
              "http_tested": bool(args.url), "threshold": corpus.settings.min_similarity,
              "lexical": summarize(outputs,"lexical"), "vector": summarize(outputs,"vector"),
              "chat_checks": dict(matches), "cases": outputs}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert json.loads(args.output.read_text(encoding="utf-8")) == result
    print(json.dumps({k:v for k,v in result.items() if k!="cases"}),flush=True)


if __name__ == "__main__":
    main()
