#!/usr/bin/env bash
set -euo pipefail

KV="$KILN_ARTIFACTS/kv.py"
test -f "$KV" || { echo "Missing $KV"; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
DB="$TMP/test.wal"

# 1. Missing DB behavior
if python3 "$KV" --db "$DB" get nope >/dev/null 2>&1; then
  echo "FAIL: get on missing DB should exit non-zero"
  exit 1
fi
test -z "$(python3 "$KV" --db "$DB" keys)"

# 2. Basic set / get / overwrite / del
python3 "$KV" --db "$DB" set alpha "hello world"
test "$(python3 "$KV" --db "$DB" get alpha)" = "hello world"

python3 "$KV" --db "$DB" set alpha "updated value"
test "$(python3 "$KV" --db "$DB" get alpha)" = "updated value"

python3 "$KV" --db "$DB" set "special:key" $'line1\nline2\t"quoted"'
GOT_SPECIAL="$(python3 "$KV" --db "$DB" get "special:key")"
test "$GOT_SPECIAL" = $'line1\nline2\t"quoted"'

python3 "$KV" --db "$DB" set app:1 one
python3 "$KV" --db "$DB" set app:2 two
python3 "$KV" --db "$DB" set other:1 three
python3 "$KV" --db "$DB" del app:1

if python3 "$KV" --db "$DB" get app:1 >/dev/null 2>&1; then
  echo "FAIL: deleted key still returned"
  exit 1
fi

PREFIX_OUT="$(python3 "$KV" --db "$DB" keys --prefix app:)"
test "$PREFIX_OUT" = "app:2"

# 3. Compaction reduces file size while preserving live keys
for i in $(seq 1 40); do
  python3 "$KV" --db "$DB" set churn "payload-$i-xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
done
python3 "$KV" --db "$DB" del churn
BEFORE_SIZE="$(wc -c < "$DB" | tr -d ' ')"
python3 "$KV" --db "$DB" compact
AFTER_SIZE="$(wc -c < "$DB" | tr -d ' ')"
test "$AFTER_SIZE" -lt "$BEFORE_SIZE" || {
  echo "FAIL: compact did not shrink DB ($BEFORE_SIZE -> $AFTER_SIZE)"
  exit 1
}
test "$(python3 "$KV" --db "$DB" get alpha)" = "updated value"
test "$(python3 "$KV" --db "$DB" get app:2)" = "two"

# 4. Atomic batch (valid + invalid rollback)
printf "SET b1 val1\nSET b2 val2 with spaces\nDEL other:1\n" | python3 "$KV" --db "$DB" batch
test "$(python3 "$KV" --db "$DB" get b1)" = "val1"
test "$(python3 "$KV" --db "$DB" get b2)" = "val2 with spaces"
if python3 "$KV" --db "$DB" get other:1 >/dev/null 2>&1; then
  echo "FAIL: batch DEL did not apply"
  exit 1
fi

if printf "SET should_not_exist boom\nINVALID_OP foo\n" | python3 "$KV" --db "$DB" batch >/dev/null 2>&1; then
  echo "FAIL: invalid batch should fail"
  exit 1
fi
if python3 "$KV" --db "$DB" get should_not_exist >/dev/null 2>&1; then
  echo "FAIL: invalid batch was not atomic!"
  exit 1
fi

# 5. Corrupt trailing WAL line recovery
printf '{"op":"set","key":"broken' >> "$DB"
test "$(python3 "$KV" --db "$DB" get alpha)" = "updated value"
test "$(python3 "$KV" --db "$DB" get b1)" = "val1"

echo "ALL KVSTORE CHECKS PASSED"
