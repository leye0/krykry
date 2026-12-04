#!/usr/bin/env bash
# Persist each disjoint source shard on its own branch, never download other years.
set -euo pipefail
kind="${1:?kind}"; year="${2:?year}"; action="${3:?action}"
[[ "$kind" == market || "$kind" == news ]]
[[ "$year" =~ ^202[012]$ ]]
root="data/history/$kind/$year"
ref="refs/heads/source-$kind-$year"
parent=""
if git ls-remote --exit-code origin "$ref" >/dev/null; then
  git fetch --no-tags --depth=1 origin "$ref"
  parent=$(git rev-parse FETCH_HEAD)
else
  rc=$?
  if [[ "$rc" != 2 ]]; then exit "$rc"; fi
fi
case "$action" in
  restore)
    if [[ -n "$parent" ]]; then
      # Merge checkpoint without overwriting already cached files.
      tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
      git archive "$parent" "$root" | tar -xf - -C "$tmp"
      mkdir -p "$root"
      cp -an "$tmp/$root/." "$root/"
      echo "Recovered persisted $kind $year"
    else
      echo "No source branch yet for $kind $year"
    fi
    ;;
  save)
    [[ -d "$root" ]]
    idx=$(mktemp -d); trap 'rm -rf "$idx"' EXIT
    export GIT_INDEX_FILE="$idx/index"
    export GIT_AUTHOR_NAME=krykry-source GIT_COMMITTER_NAME=krykry-source
    export GIT_AUTHOR_EMAIL=41898282+github-actions[bot]@users.noreply.github.com
    export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
    if [[ -n "$parent" ]]; then git read-tree "$parent"; else git read-tree --empty; fi
    git add -f -- "$root"
    tree=$(git write-tree)
    if [[ -n "$parent" && "$tree" == "$(git rev-parse "$parent^{tree}")" ]]; then
      echo "Identical source checkpoint; zero push"; exit 0
    fi
    parents=(); if [[ -n "$parent" ]]; then parents=(-p "$parent"); fi
    commit=$(git commit-tree "$tree" "${parents[@]}" -m "Source checkpoint $kind $year, run ${GITHUB_RUN_ID:-local}")
    git push origin "$commit:$ref"
    echo "SOURCE STORED $kind $year $commit"
    ;;
  *) exit 2;;
esac
