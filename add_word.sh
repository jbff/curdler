#!/usr/bin/env bash
# Add a word to wordles.txt, rerun the starting-word analysis, then commit and
# push the updated list and starting_words.json.
#
# Usage: ./add_word.sh WORD
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 WORD" >&2
    exit 1
fi

word=$(tr '[:lower:]' '[:upper:]' <<<"$1")
if [[ ! $word =~ ^[A-Z]{5}$ ]]; then
    echo "error: '$1' is not a five-letter word" >&2
    exit 1
fi

# The analyzer reads wordles.txt relative to the current directory.
cd "$(dirname "$(readlink -f "$0")")"

list=wordles.txt
cache=starting_words.json

if grep -qx "$word" "$list"; then
    echo "error: $word is already in $list" >&2
    exit 1
fi

if ! git diff --quiet HEAD -- "$list" "$cache"; then
    echo "error: $list or $cache has uncommitted changes; commit or discard them first" >&2
    exit 1
fi

# Insert and keep the list sorted (byte order: all entries are A-Z only).
tmp=$(mktemp)
{ cat "$list"; echo "$word"; } | LC_ALL=C sort -u >"$tmp"
cat "$tmp" >"$list"   # write in place to keep the file's permissions
rm -f "$tmp"
echo "Added $word to $list ($(wc -l <"$list") words)"

# If the analysis fails, put the list back so it never disagrees with the cache.
if ! python3 analyze_starting_words.py; then
    echo "error: analysis failed; restoring $list" >&2
    git checkout -- "$list" "$cache"
    exit 1
fi

git add "$list" "$cache"
git commit -m "added $word; reran word analysis"
git push
