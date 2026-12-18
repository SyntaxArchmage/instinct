#!/usr/bin/env bash
# Download the AgentX Weka trace corpus (semianalysisai/cc-traces-weka-062126,
# Apache-2.0, public) into this directory and verify each file's sha256.
#
# Use this when the corpus was not checked out through git-lfs, or to refresh
# it. The default endpoint is the HuggingFace mirror; huggingface.co itself
# may be unreachable from some networks. Override with HF_ENDPOINT.
#
#   benchmark/data/agentx/fetch.sh            # download (resumes partial files)
#   benchmark/data/agentx/fetch.sh --verify   # only check existing files
set -euo pipefail

HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
REPO="semianalysisai/cc-traces-weka-062126"
BASE="${HF_ENDPOINT}/datasets/${REPO}/resolve/main"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# remote-name local-name sha256
# The dataset's README is saved as DATASET_README.md so it does not collide
# with this directory's own README.md.
FILES=(
  "traces.jsonl traces.jsonl 29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"
  "stats.txt stats.txt c939ba2930d56525331b331cf9419e0ccd4ced9481d3856ef191e92a1b8945a9"
  "README.md DATASET_README.md c5358865e47321e50b89e7c04168cb3e7601307c48541149462bc217853e9fcf"
)

verify_only=0
if [[ "${1:-}" == "--verify" ]]; then
  verify_only=1
fi

check() {
  local name="$1" want="$2" got
  got="$(sha256sum "${DIR}/${name}" | cut -d' ' -f1)"
  if [[ "${got}" != "${want}" ]]; then
    echo "FAIL ${name}: sha256 ${got} != ${want}" >&2
    return 1
  fi
  echo "ok   ${name}"
}

status=0
for entry in "${FILES[@]}"; do
  read -r remote local_name want <<<"${entry}"
  if [[ "${verify_only}" -eq 0 ]]; then
    echo "get  ${local_name} from ${BASE}/${remote}"
    curl -fsSL --retry 3 -C - -o "${DIR}/${local_name}.part" "${BASE}/${remote}"
    mv "${DIR}/${local_name}.part" "${DIR}/${local_name}"
  fi
  if [[ -f "${DIR}/${local_name}" ]]; then
    check "${local_name}" "${want}" || status=1
  else
    echo "miss ${local_name}" >&2
    status=1
  fi
done
exit "${status}"
