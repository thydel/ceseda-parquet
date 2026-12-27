# CESEDA: local semantic search

Journal of the successful experiment on 2026-12-27, with the installation steps
needed to reproduce it on a Debian 12/13-based machine. Initial code and experiments:
Thierry Delamare and ChatGPT.

The CESEDA (French code on the entry and residence of foreigners and the right of
asylum) is provided by AgentPublic as Parquet data with precomputed BGE-M3 embeddings.
The local pipeline is:

```text
question on stdin -> llama-embedding -> JSON vector -> DuckDB -> JSON results
```

Only three working files are needed: `query.sh`, `ceseda-latest.parquet` and
`bge-m3-q8_0.gguf`. No Python inference environment, server, vector database or
intermediate embedding file is required. Internet access is needed for installation
and downloads, not for the search itself.

## Openness and independence

The search pipeline requires no proprietary software or online service at runtime.
BGE-M3 model weights, llama.cpp and DuckDB are MIT-licensed. The Hugging Face CLI
is Apache-2.0-licensed, and the AgentPublic dataset uses the Etalab Open Licence 2.0.

BGE-M3 also provides training code, fine-tuning data and intermediate checkpoints.
Although some synthetic training data was originally generated using GPT-3.5,
new model weights can be produced by fine-tuning the published checkpoints using
the publicly available data, without relying on any proprietary service.
Exact reproduction of the original model is not guaranteed.

Once the files have been downloaded, the entire search runs locally and offline.

## 1. Install the prerequisites

```bash
sudo apt update
sudo apt install git build-essential cmake libcurl4-openssl-dev libssl-dev ca-certificates curl pipx jq
```

### Hugging Face CLI

```bash
pipx install huggingface_hub==2.8.0
pipx ensurepath
export PATH="$HOME/.local/bin:$PATH"
hf --version
```

`pipx` installs the CLI in its own Python virtual environment, separate from Debian's
system Python and from the project. It exposes the `hf` executable on the PATH.
Version 2.8.0 was used in the experiment. No Hugging Face account or token is needed
for these public files.

### DuckDB CLI

DuckDB was already installed on the experimental machine (version 1.5.3). On a new
machine, use its official user-local installer. Download and inspect the installer
before executing it:

```bash
installer=$(mktemp)
curl -fsSL https://install.duckdb.org -o "$installer"
cat "$installer"
DUCKDB_VERSION=1.5.3 bash "$installer"
rm -- "$installer"
export PATH="$HOME/.duckdb/cli/latest:$PATH"
duckdb --version
```

`DUCKDB_VERSION` selects the version used in the experiment. The installer does not
require root. Add the PATH export to `~/.bashrc` for later sessions.

Official documentation: <https://duckdb.org/docs/stable/operations_manual/installing_duckdb/install_script>.

### llama.cpp

A CPU build is sufficient. The following is the standard fresh-build equivalent of
updating and rebuilding the existing checkout used in the experiment:

```bash
mkdir -p "$HOME/usr/extern"
git clone https://github.com/ggml-org/llama.cpp.git "$HOME/usr/extern/llama.cpp"
cd "$HOME/usr/extern/llama.cpp"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
export PATH="$HOME/usr/extern/llama.cpp/build/bin:$PATH"
llama-embedding --help
```

- `-S . -B build`: keep generated build files separate from the sources.
- `-DCMAKE_BUILD_TYPE=Release`: enable the optimized build with the usual Linux
  single-configuration CMake generator. `--config Release` at build time is not a
  substitute for this setting with that generator.
- `-j 8`: build with eight parallel jobs; adapt to the machine's RAM and CPU count.
- Add `build/bin` to PATH rather than copying executables or installing globally.
  An existing checkout can be updated with `git pull` and rebuilt with CMake.

Add the PATH export to `~/.bashrc` for later sessions. The exact llama.cpp commit
used in the experiment was not recorded; the build must provide `llama-embedding`
with the options used below.

Official build documentation: <https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md>.

## 2. Get the working script and latest CESEDA Parquet

```bash
git clone https://github.com/thydel/ceseda-parquet.git
cd ceseda-parquet
code=legi_code_de_l_entree_et_du_sejour_des_etrangers_et_du_droit_d_asile
uri="hf://datasets/AgentPublic/legi@main/data/legi-latest/$code/${code}_part_0.parquet"
p=$(hf download "$uri" --quiet) && cp -L -- "$p" ceseda-latest.parquet
```

- `@main` follows the repository's main branch instead of a fixed commit.
- `legi-latest` is AgentPublic's rolling directory; the older dated snapshots are
  intentionally not downloaded. Only the CESEDA file is requested.
- `--quiet` is an option of the `download` subcommand, not of `hf` itself. It emits
  just the downloaded path on stdout, suitable for command substitution.
- The cache stores content in `blobs/`, and snapshot paths are symlinks to the
  blobs. `cp -L` dereferences the symlink, leaving a self-contained working file.
  `&&` prevents the copy if the download fails.

Repeat the download and copy command to update the working Parquet. HF checks the
remote revision and reuses an existing cache blob if its content has not changed.
For reproducibility, record the returned snapshot path (which includes a commit
hash) or the checksum of the working file. The data are a snapshot of the source,
not a live guarantee of the law in force.

```bash
sha256sum ceseda-latest.parquet
```

Dataset: <https://huggingface.co/datasets/AgentPublic/legi>.

## 3. Get the local embedding model

```bash
hf download ggml-org/bge-m3-Q8_0-GGUF bge-m3-q8_0.gguf --local-dir .
```

This selects one GGUF file (about 635 MB), the Q8_0 quantized representation of the
BAAI/bge-m3 model used by AgentPublic. GGUF contains the weights, tokenizer and
model configuration in a format llama.cpp can load directly. `--local-dir .`
places the file in the working directory (and may create `.cache/huggingface/`
metadata). The file is sufficient for local inference; Python model weights and
PyTorch are not needed.

Model: <https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF>.

## 4. Search the code

Run from the working directory containing the model and Parquet file:

```bash
./query.sh ceseda-latest.parquet <<< 'Conditions du regroupement familial'
printf '%s\n' 'Je souhaite faire venir ma femme et mes enfants en France. Quel revenu dois-je avoir ?' | ./query.sh
```

The first argument selects the Parquet file and defaults to `ceseda-latest.parquet`.
The question comes from stdin and may span several lines. Results are a JSON array
of up to ten documents. The query requires no network access.

For concise output with the full hierarchical path but without article text:

```bash
./query.sh <<< 'Conditions du regroupement familial' | jq 'map(del(.text))'
```

The first reference question returned L434-7 first, followed by other related
articles. In the initial experiment the standalone embedding plus DuckDB search
ran in about three seconds on an older CPU-only workstation; speed and rank are
not guaranteed on other systems or later dataset revisions.

## 5. Why the less obvious options matter

### llama-embedding

The script invokes this command, with the complete question in `$txt`:

```bash
llama-embedding -m bge-m3-q8_0.gguf --pooling cls --embd-output-format array --embd-separator '<#SEP#>' -lv 1 -p "$txt"
```

- `-m`: use the specified local GGUF file directly, without Hub resolution.
- `--pooling cls`: use the representation of the CLS token to obtain the dense
  embedding expected for BGE-M3. The output contains 1,024 floating-point values,
  with L2 normalization by default.
- `--embd-output-format array`: produce a JSON array of vectors (`[[...]]`), one
  vector per input text, rather than a stream of human-oriented float values.
- `--embd-separator '<#SEP#>'`: treat the complete question as one input, including
  embedded newlines. Without this option, newline is the default separator and a
  multiline query silently produces several independent vectors. The chosen
  separator must not occur in the input; the script rejects that case.
- `-lv 1`: retain normal output and errors, but suppress informational messages
  and warnings. `--log-disable` suppressed the vector itself in the tested build;
  redirecting all of stderr to `/dev/null` would hide useful errors.
- `-p "$txt"`: pass the entire question as one shell argument; quoting preserves
  spaces and internal newlines. Command substitution removes trailing newlines,
  which is acceptable for these search queries.

A control experiment embedded the exact `chunk_text` of L434-7 and compared it with
AgentPublic's stored vector. With the explicit separator the cosine similarity was
0.9992717. Without it, the input produced three separate vectors and comparing the
first gave only 0.5439044. This verifies compatibility for the tested article, not
bit-for-bit identity or all possible inputs.

### Shell and DuckDB

- `set -euo pipefail`: stop on command failures, unset variables, and failures of
  any component of the pipeline, not just the final `jq`.
- `-c "$(g)"`: pass SQL as a command argument, leaving stdin free for the embedding
  JSON. The SQL heredoc delimiter is quoted (`<<'SQL'`), otherwise Bash expands
  `$[0]` as arithmetic before DuckDB sees the JSON path.
- `CESEDA_PARQUET` is passed to DuckDB via the environment and read with `getenv()`;
  the filename is not interpolated into SQL. Shell arguments with spaces remain
  intact.
- `-batch -bail -init /dev/null -json`: run non-interactively, stop on SQL errors,
  ignore any per-user DuckDB CLI initialization, and output JSON.
- `read_text('/dev/stdin')`: consume the embedding JSON from the pipe. Extract
  its first (and only) vector with JSONPath `$[0]` (JSON arrays are zero-based).
- `::FLOAT[]`: convert the JSON vectors and the dataset's string-encoded
  `embeddings_bge-m3` arrays to the same numerical list type.
- `list_cosine_similarity`: score each candidate chunk by the angle between its
  vector and the query vector. Scores are similarity values, not probabilities.
- `WHERE status = 'VIGUEUR'`: exclude historical versions and, for now, retain
  only items marked in force in this snapshot. Deferred statuses such as
  `ABROGE_DIFF` need separate date-aware handling for a complete legal search.
- `row_number() OVER (PARTITION BY doc_id ORDER BY score DESC, chunk_index)`:
  keep only the highest-scoring chunk of each document; otherwise a long annex
  can occupy almost all top results. `chunk_index` breaks ties within a document.
  The returned text is that chunk, not necessarily the complete article.
- `subtitles AS path`: expose the original hierarchical context (part, book,
  title, chapter and section as available). AgentPublic included simplified
  hierarchy information in `chunk_text` before computing the stored embedding.
- `jq .`: pretty-print and validate the JSON results; it does not rank or filter
  the data.

The search is a deliberately small, exhaustive cosine-similarity baseline. It
retains annexes and does not apply additional ranking heuristics.
