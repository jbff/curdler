#!/usr/bin/env bash
# Add words to wordles.txt, commit and push. With --analyze, also rerun the
# starting-word analysis and commit starting_words.json.
#
# Usage: ./add_word.sh [--analyze] [WORD...]
#   ./add_word.sh plumb            add PLUMB, commit, push (no analysis)
#   ./add_word.sh plumb crane      add both in one commit
#   ./add_word.sh --analyze        just rerun the analysis for words added so far
#   ./add_word.sh --analyze plumb  add PLUMB and rerun the analysis
set -euo pipefail

usage() {
    echo "usage: $0 [--analyze] [WORD...]" >&2
    exit 1
}

analyze=false
words=()
for arg in "$@"; do
    case $arg in
        --analyze) analyze=true ;;
        -*) usage ;;
        *) words+=("$(tr '[:lower:]' '[:upper:]' <<<"$arg")") ;;
    esac
done
[[ ${#words[@]} -eq 0 && $analyze == false ]] && usage

# The analyzer reads wordles.txt relative to the current directory.
cd "$(dirname "$(readlink -f "$0")")"

list=wordles.txt
cache=starting_words.json

for word in "${words[@]}"; do
    if [[ ! $word =~ ^[A-Z]{5}$ ]]; then
        echo "error: '$word' is not a five-letter word" >&2
        exit 1
    fi
    if grep -qx "$word" "$list"; then
        echo "error: $word is already in $list" >&2
        exit 1
    fi
done

if ! git diff --quiet HEAD -- "$list" "$cache"; then
    echo "error: $list or $cache has uncommitted changes; commit or discard them first" >&2
    exit 1
fi

if [[ ${#words[@]} -gt 0 ]]; then
    # Insert and keep the list sorted (byte order: all entries are A-Z only).
    tmp=$(mktemp)
    { cat "$list"; printf '%s\n' "${words[@]}"; } | LC_ALL=C sort -u >"$tmp"
    cat "$tmp" >"$list"   # write in place to keep the file's permissions
    rm -f "$tmp"
    echo "Added ${words[*]} to $list ($(wc -l <"$list") words)"
fi

if $analyze; then
    # If the analysis fails, put both files back so nothing half-done is left.
    if ! python3 analyze_starting_words.py; then
        echo "error: analysis failed; restoring $list and $cache" >&2
        git checkout -- "$list" "$cache"
        exit 1
    fi
fi

if [[ ${#words[@]} -gt 0 ]]; then
    msg="added ${words[*]}"
    $analyze && msg+="; reran word analysis"
else
    msg="reran word analysis"
fi

git add "$list" "$cache"
if git diff --cached --quiet -- "$list" "$cache"; then
    echo "Nothing changed; no commit made."
    exit 0
fi
git commit -m "$msg"
git push
