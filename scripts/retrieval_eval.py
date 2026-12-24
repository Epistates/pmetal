# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2"]
# ///
"""Evaluate local PMetal endpoints on the BEIR SciFact test split.

Download https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
and serve an encoder and optionally a reranker on separate ports. Run
uv run scripts/retrieval_eval.py scifact.zip --encoder MODEL --reranker MODEL
with the model IDs exposed by the two servers. Uses no external inference API.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


def post(port, route, **payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/{route}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def encode(texts, args, prompt):
    rows = []
    # Batch similar lengths together to reduce right padding.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), args.batch):
        batch = [texts[i] for i in order[start : start + args.batch]]
        data = post(
            args.port,
            "embeddings",
            model=args.encoder,
            input=batch,
            truncate=True,
            prompt_name=prompt,
        )["data"]
        data.sort(key=lambda row: row["index"])
        if [row["index"] for row in data] != list(range(len(batch))):
            raise ValueError("missing or duplicate embedding")
        rows.extend(row["embedding"] for row in data)
    matrix = np.asarray(rows, dtype=np.float64)[np.argsort(order)]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or not (norms > 0).all():
        raise ValueError("invalid embedding")
    return matrix / norms


def metrics(rankings, truth):
    scores = []
    for ranking, relevant in zip(rankings, truth, strict=True):
        hits = [rank for rank, doc in enumerate(ranking[:10], 1) if doc in relevant]
        ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
        scores.append(
            [
                sum(1 / math.log2(i + 1) for i in hits) / ideal,
                1 / hits[0] if hits else 0,
                len(hits) / len(relevant),
            ]
        )
    return dict(
        zip(("ndcg@10", "mrr@10", "recall@10"), np.mean(scores, axis=0).tolist())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--query-prompt", help="checkpoint prompt name for queries")
    parser.add_argument(
        "--document-prompt", help="checkpoint prompt name for documents"
    )
    parser.add_argument("--reranker")
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--label-name", dest="positive_label")
    labels.add_argument("--label-index", type=int, dest="positive_label")
    parser.add_argument("--rerank-port", type=int, default=8081)
    parser.add_argument("--candidates", type=int, default=20)
    args = parser.parse_args()
    if args.batch < 1 or args.candidates < 10:
        parser.error("batch must be positive and candidates must be at least 10")
    if args.positive_label is not None and not args.reranker:
        parser.error("label selection requires a reranker")
    with zipfile.ZipFile(args.archive) as archive:

        def read(name):
            with archive.open(f"scifact/{name}.jsonl") as stream:
                return {
                    row["_id"]: (row.get("title", "") + " " + row["text"]).strip()
                    for row in map(json.loads, stream)
                }

        docs, queries = read("corpus"), read("queries")
        qrels = {}
        with archive.open("scifact/qrels/test.tsv") as stream:
            reader = csv.reader(
                io.TextIOWrapper(stream, encoding="utf-8"), delimiter="\t"
            )
            next(reader)
            for qid, did, score in reader:
                if int(score) == 1:
                    qrels.setdefault(qid, set()).add(did)
                elif int(score) != 0:
                    raise ValueError("expected binary judgments")
    if (
        len(docs) != 5183
        or len(qrels) != 300
        or not all(ids <= docs.keys() for ids in qrels.values())
    ):
        raise ValueError("expected the complete SciFact corpus and test split")
    texts = [queries[q] for q in qrels]
    corpus = encode(list(docs.values()), args, args.document_prompt)
    scores = encode(texts, args, args.query_prompt) @ corpus.T
    order = np.argsort(-scores, axis=1, stable=True)[:, : args.candidates]
    rankings = np.array(list(docs))[order].tolist()
    result = {
        "encoder": args.encoder,
        "query_prompt": args.query_prompt,
        "document_prompt": args.document_prompt,
        "documents": len(docs),
        "queries": len(texts),
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "dense": metrics(rankings, qrels.values()),
    }
    if args.reranker:
        reranked = []
        for query, candidates in zip(texts, rankings, strict=True):
            data = post(
                args.rerank_port,
                "rerank",
                model=args.reranker,
                query=query,
                positive_label=args.positive_label,
                documents=[docs[d] for d in candidates],
            )["results"]
            indices = [item["index"] for item in data]
            if sorted(indices) != list(range(len(candidates))):
                raise ValueError("missing or duplicate reranked candidate")
            reranked.append([candidates[i] for i in indices])
        result.update(
            reranker=args.reranker,
            positive_label=args.positive_label,
            candidates=len(rankings[0]),
            reranked=metrics(reranked, qrels.values()),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
