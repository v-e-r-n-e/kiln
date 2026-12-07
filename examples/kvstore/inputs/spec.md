# Specification: Persistent WAL Key-Value Store (`kv.py`)

Create a standalone, zero-dependency Python 3 CLI at `artifacts/kv.py` implementing a persistent, append-only key-value store.

## CLI Interface

Invocation: `python3 kv.py --db <path> <subcommand> [args...]`

### Subcommands
1. `set <key> <value>`
   - Stores `<value>` for `<key>` by appending a record to the WAL file at `<path>`.
   - Must support arbitrary UTF-8 strings (including spaces, tabs, quotes, and newlines) in both keys and values.
   - Exit code `0`.

2. `get <key>`
   - Prints the current value for `<key>` to stdout (followed by a single newline) and exits `0`.
   - If `<key>` does not exist (or was deleted), prints nothing to stdout and exits `1`.

3. `del <key>`
   - Deletes `<key>` by appending a tombstone record.
   - Exit code `0` whether or not `<key>` existed.

4. `keys [--prefix <prefix>]`
   - Prints all currently live keys (excluding deleted keys), sorted lexicographically, one per line.
   - If `--prefix` is supplied, prints only live keys starting with `<prefix>`.
   - Exit code `0`.

5. `compact`
   - Rewrites the WAL file atomically (write temp file in the same directory, flush/fsync, then `os.replace`) so it contains only the latest live keys and no obsolete overwrites or tombstones.
   - Exit code `0`.

6. `batch`
   - Reads newline-delimited commands from stdin:
     - `SET <key> <value>` (value is the rest of the line after the second space)
     - `DEL <key>`
     - Blank lines are ignored.
   - Must be **atomic**: validate the entire batch before writing anything. If any line is malformed, print an error to stderr, leave the DB completely unchanged, and exit non-zero.

## Durability & Edge Cases
- **Corrupt tail recovery:** If the last line of the WAL file is truncated/corrupted (simulating a mid-write crash), ignore the corrupt trailing record cleanly without crashing when reading or updating.
- **Missing DB file:** `get` exits `1` and `keys` prints nothing (exit `0`) without error when the DB file does not yet exist.
- **No external dependencies:** Python 3.9+ standard library only.

## Taste / Quality
- Keep the implementation crisp, readable, and well-structured.
- Use JSON-encoded WAL lines (or a similarly unambiguous escaping format) so newlines and special characters never corrupt framing.
