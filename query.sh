#!/usr/bin/env bash
# Initial pipeline: Thierry Delamare and ChatGPT, 2026-12-27.
set -euo pipefail

parquet=${1:-ceseda-latest.parquet}
model=bge-m3-q8_0.gguf

txt=$(cat)
[[ -n $txt ]] || { echo 'Empty query' >&2; exit 1; }
[[ $txt != *'<#SEP#>'* ]] || { echo 'Query contains the embedding separator' >&2; exit 1; }

f () {
    llama-embedding -m "$model" --pooling cls --embd-output-format array --embd-separator '<#SEP#>' -lv 1 -p "$txt"
}

g () {
    cat <<'SQL'
WITH scored AS (
    SELECT doc_id,
           number,
           subtitles AS path,
           chunk_index,
           text,
           list_cosine_similarity(
               "embeddings_bge-m3"::FLOAT[],
               (SELECT json_extract(content, '$[0]')::FLOAT[]
                FROM read_text('/dev/stdin'))
           ) AS score
    FROM read_parquet(getenv('CESEDA_PARQUET'))
    WHERE status = 'VIGUEUR'
)
SELECT *
FROM scored
QUALIFY row_number() OVER (
    PARTITION BY doc_id ORDER BY score DESC, chunk_index
) = 1
ORDER BY score DESC, doc_id
LIMIT 10;
SQL
}

f | CESEDA_PARQUET="$parquet" duckdb -batch -bail -init /dev/null -json -c "$(g)" | jq .
