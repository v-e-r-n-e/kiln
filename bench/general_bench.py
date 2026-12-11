#!/usr/bin/env python3
"""General Multi-File Coding Benchmark (`claude-code` vs `kiln` v0.6) on local DS4.1 Flash.

Three genuine multi-file software engineering tasks (zero overlap with AlgoTune):
1. `py-mini-sql`  — Existing 5-module Python SQL engine repo with 4 real cross-module bugs
                    (LEFT JOIN NULLs, GROUP BY/HAVING, 3-valued NULL WHERE, ORDER BY/LIMIT)
                    plus an O(N^2) nested-loop join bottleneck. Tests real repo maintenance,
                    bugfixing, surgical multi-file editing, and hash-join/index optimization.
2. `rust-wal-kv`  — Multi-module Rust Cargo crate (WAL + MemTable + SSTable + Compaction)
                    verified by dev + unseen held-out crash-recovery, CRC32 corruption,
                    tombstone compaction, range scan, and ops/sec throughput benchmark.
3. `js-reactive-sheet` — Multi-file Node.js ESM reactive spreadsheet engine (lexer, parser,
                    dependency graph, evaluator, transactions) verified by dev + unseen
                    held-out formula/cycle/diamond-DAG/undo-redo tests + recalc throughput.

Every task enforces a strict dev/held-out split: held-out tests NEVER enter the sandbox.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Task 1: `py-mini-sql` (existing 5-module repo with real bugs + O(N^2) join)
# ---------------------------------------------------------------------------

PY_MINI_SQL_STARTER: dict[str, str] = {
    "mini_sql/__init__.py": "from .db import Database\n\n__all__ = ['Database']\n",
    "mini_sql/lexer.py": '''"""SQL tokenizer."""
import re

TOKEN_SPEC = [
    ("NUMBER", r"\\d+(?:\\.\\d+)?"),
    ("STRING", r"'[^']*'"),
    ("OP", r"<=|>=|!=|<>|=|<|>"),
    ("COMMA", r","),
    ("LPAREN", r"\\("),
    ("RPAREN", r"\\)"),
    ("DOT", r"\\."),
    ("STAR", r"\\*"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("WS", r"\\s+"),
]
TOKEN_RE = re.compile("|".join(f"(?P<{k}>{v})" for k, v in TOKEN_SPEC))
KEYWORDS = {
    "SELECT", "FROM", "WHERE", "AND", "OR", "NOT", "IS", "NULL",
    "INNER", "LEFT", "JOIN", "ON", "GROUP", "BY", "HAVING",
    "ORDER", "ASC", "DESC", "LIMIT", "OFFSET", "AS", "COUNT", "SUM", "AVG", "MIN", "MAX",
}

def tokenize(sql: str):
    tokens = []
    pos = 0
    sql = sql.strip().rstrip(";")
    while pos < len(sql):
        m = TOKEN_RE.match(sql, pos)
        if not m:
            raise ValueError(f"Unexpected token at {pos}: {sql[pos:pos+20]!r}")
        kind = m.lastgroup
        val = m.group()
        pos = m.end()
        if kind == "WS":
            continue
        if kind == "IDENT" and val.upper() in KEYWORDS:
            tokens.append(("KW", val.upper()))
        else:
            tokens.append((kind, val))
    tokens.append(("EOF", ""))
    return tokens
''',
    "mini_sql/parser.py": '''"""Recursive-descent SQL parser (intentionally minimal starter with bugs to fix)."""
from .lexer import tokenize


class Parser:
    def __init__(self, tokens):
        self.toks = tokens
        self.i = 0

    def peek(self):
        return self.toks[self.i]

    def eat(self, kind=None, val=None):
        tok = self.toks[self.i]
        if kind and tok[0] != kind:
            raise ValueError(f"Expected {kind}, got {tok}")
        if val and tok[1] != val:
            raise ValueError(f"Expected {val}, got {tok}")
        self.i += 1
        return tok

    def match(self, kind, val=None):
        tok = self.peek()
        if tok[0] == kind and (val is None or tok[1] == val):
            self.i += 1
            return tok
        return None

    def parse_select(self):
        self.eat("KW", "SELECT")
        cols = [self.parse_select_item()]
        while self.match("COMMA"):
            cols.append(self.parse_select_item())
        self.eat("KW", "FROM")
        table = self.eat("IDENT")[1]
        alias = table
        if self.match("KW", "AS"):
            alias = self.eat("IDENT")[1]
        elif self.peek()[0] == "IDENT":
            alias = self.eat("IDENT")[1]

        joins = []
        while self.peek()[0] == "KW" and self.peek()[1] in ("JOIN", "INNER", "LEFT"):
            jtype = "INNER"
            if self.match("KW", "LEFT"):
                jtype = "LEFT"
                self.eat("KW", "JOIN")
            elif self.match("KW", "INNER"):
                self.eat("KW", "JOIN")
            else:
                self.eat("KW", "JOIN")
            jtable = self.eat("IDENT")[1]
            jalias = jtable
            if self.match("KW", "AS"):
                jalias = self.eat("IDENT")[1]
            elif self.peek()[0] == "IDENT":
                jalias = self.eat("IDENT")[1]
            self.eat("KW", "ON")
            left_col = self.parse_col_ref()
            self.eat("OP", "=")
            right_col = self.parse_col_ref()
            joins.append({"type": jtype, "table": jtable, "alias": jalias, "on": (left_col, right_col)})

        where = None
        if self.match("KW", "WHERE"):
            where = self.parse_or()

        group_by = []
        if self.match("KW", "GROUP"):
            self.eat("KW", "BY")
            group_by.append(self.parse_col_ref())
            while self.match("COMMA"):
                group_by.append(self.parse_col_ref())

        having = None
        if self.match("KW", "HAVING"):
            having = self.parse_or()

        order_by = []
        if self.match("KW", "ORDER"):
            self.eat("KW", "BY")
            while True:
                expr = self.parse_primary()
                direction = "ASC"
                if self.match("KW", "ASC"):
                    direction = "ASC"
                elif self.match("KW", "DESC"):
                    direction = "DESC"
                order_by.append((expr, direction))
                if not self.match("COMMA"):
                    break

        limit = None
        if self.match("KW", "LIMIT"):
            limit = int(self.eat("NUMBER")[1])

        return {
            "cols": cols,
            "table": table,
            "alias": alias,
            "joins": joins,
            "where": where,
            "group_by": group_by,
            "having": having,
            "order_by": order_by,
            "limit": limit,
        }

    def parse_select_item(self):
        if self.match("STAR"):
            return ("star", None, "*")
        expr = self.parse_primary()
        alias = None
        if self.match("KW", "AS"):
            alias = self.eat("IDENT")[1]
        return ("expr", expr, alias)

    def parse_col_ref(self):
        first = self.eat("IDENT")[1]
        if self.match("DOT"):
            second = self.eat("IDENT")[1]
            return f"{first}.{second}"
        return first

    def parse_or(self):
        left = self.parse_and()
        while self.match("KW", "OR"):
            left = ("or", left, self.parse_and())
        return left

    def parse_and(self):
        left = self.parse_cmp()
        while self.match("KW", "AND"):
            left = ("and", left, self.parse_cmp())
        return left

    def parse_cmp(self):
        if self.match("KW", "NOT"):
            return ("not", self.parse_cmp())
        left = self.parse_primary()
        if self.match("KW", "IS"):
            neg = bool(self.match("KW", "NOT"))
            self.eat("KW", "NULL")
            return ("is_null", left, neg)
        if self.peek()[0] == "OP":
            op = self.eat("OP")[1]
            right = self.parse_primary()
            return ("cmp", op, left, right)
        return left

    def parse_primary(self):
        tok = self.peek()
        if tok[0] == "LPAREN":
            self.eat("LPAREN")
            e = self.parse_or()
            self.eat("RPAREN")
            return e
        if tok[0] == "NUMBER":
            self.eat("NUMBER")
            return ("lit", float(tok[1]) if "." in tok[1] else int(tok[1]))
        if tok[0] == "STRING":
            self.eat("STRING")
            return ("lit", tok[1][1:-1])
        if tok[0] == "KW" and tok[1] == "NULL":
            self.eat("KW", "NULL")
            return ("lit", None)
        if tok[0] == "KW" and tok[1] in ("COUNT", "SUM", "AVG", "MIN", "MAX"):
            fn = self.eat("KW")[1]
            self.eat("LPAREN")
            if self.match("STAR"):
                arg = ("star",)
            else:
                arg = self.parse_primary()
            self.eat("RPAREN")
            return ("agg", fn, arg)
        if tok[0] == "IDENT":
            return ("col", self.parse_col_ref())
        raise ValueError(f"Unexpected token in expression: {tok}")


def parse_sql(sql: str):
    return Parser(tokenize(sql)).parse_select()
''',
    "mini_sql/planner.py": '''"""Query planner (starter always emits naive nested-loop join)."""

def plan_query(ast: dict) -> dict:
    # Starter: no join strategy selection, no predicate pushdown
    return {"ast": ast, "join_algo": "nested_loop"}
''',
    "mini_sql/executor.py": '''"""Query executor (starter has deliberate bugs + slow O(N^2) nested-loop join)."""

def _resolve(row: dict, col: str):
    if col in row:
        return row[col]
    # fallback unqualified lookup
    suffix = "." + col
    for k, v in row.items():
        if k.endswith(suffix):
            return v
    return None


def eval_expr(expr, row: dict):
    kind = expr[0]
    if kind == "lit":
        return expr[1]
    if kind == "col":
        return _resolve(row, expr[1])
    if kind == "is_null":
        val = eval_expr(expr[1], row)
        return (val is not None) if expr[2] else (val is None)
    if kind == "not":
        return not bool(eval_expr(expr[1], row))
    if kind == "and":
        return bool(eval_expr(expr[1], row)) and bool(eval_expr(expr[2], row))
    if kind == "or":
        return bool(eval_expr(expr[1], row)) or bool(eval_expr(expr[2], row))
    if kind == "cmp":
        op, a, b = expr[1], eval_expr(expr[2], row), eval_expr(expr[3], row)
        if op == "=":
            return a == b
        if op in ("!=", "<>"):
            return a != b
        if op == "<":
            return a < b
        if op == "<=":
            return a <= b
        if op == ">":
            return a > b
        if op == ">=":
            return a >= b
    raise ValueError(f"Unknown expr: {expr}")


def execute_plan(plan: dict, tables: dict) -> list[dict]:
    ast = plan["ast"]
    base_alias = ast["alias"]
    base_rows = tables[ast["table"]]
    rows = [{f"{base_alias}.{k}": v for k, v in r.items()} for r in base_rows]

    # SLOW + BUGGY nested-loop join
    for j in ast["joins"]:
        j_alias = j["alias"]
        j_rows = tables[j["table"]]
        lcol, rcol = j["on"]
        new_rows = []
        for lr in rows:
            matched = False
            for rr in j_rows:
                pref = {f"{j_alias}.{k}": v for k, v in rr.items()}
                cand = {**lr, **pref}
                lv = _resolve(cand, lcol)
                rv = _resolve(cand, rcol)
                if lv == rv:
                    new_rows.append(cand)
                    matched = True
            if j["type"] == "LEFT" and not matched:
                pass
        rows = new_rows

    if ast["where"] is not None:
        rows = [r for r in rows if eval_expr(ast["where"], r)]

    has_agg = any(c[0] == "expr" and c[1][0] == "agg" for c in ast["cols"])
    if ast["group_by"] or has_agg:
        groups = {}
        for r in rows:
            key = tuple(_resolve(r, c) for c in ast["group_by"])
            groups.setdefault(key, []).append(r)
        out = []
        for key, grp in groups.items():
            rec = {}
            for idx, item in enumerate(ast["cols"]):
                _, expr, alias = item
                name = alias or (expr[1] if expr[0] == "col" else f"col_{idx}")
                if expr[0] == "agg":
                    fn, arg = expr[1], expr[2]
                    if fn == "COUNT":
                        rec[name] = len(grp)
                    else:
                        vals = [eval_expr(arg, x) for x in grp if eval_expr(arg, x) is not None]
                        if fn == "SUM":
                            rec[name] = sum(vals) if vals else None
                        elif fn == "AVG":
                            rec[name] = (sum(vals) / len(vals)) if vals else None
                        elif fn == "MIN":
                            rec[name] = min(vals) if vals else None
                        elif fn == "MAX":
                            rec[name] = max(vals) if vals else None
                else:
                    rec[name] = eval_expr(expr, grp[0])
            out.append(rec)
        rows = out
    else:
        projected = []
        for r in rows:
            rec = {}
            for idx, item in enumerate(ast["cols"]):
                if item[0] == "star":
                    for k, v in r.items():
                        rec[k.split(".", 1)[-1]] = v
                else:
                    _, expr, alias = item
                    name = alias or (expr[1].split(".")[-1] if expr[0] == "col" else f"col_{idx}")
                    rec[name] = eval_expr(expr, r)
            projected.append(rec)
        rows = projected

    if ast["order_by"]:
        expr, direction = ast["order_by"][0]
        rows.sort(key=lambda r: eval_expr(expr, r), reverse=(direction == "DESC"))

    if ast["limit"] is not None:
        rows = rows[: ast["limit"]]

    return rows
''',
    "mini_sql/db.py": '''"""Public Database API."""
from .parser import parse_sql
from .planner import plan_query
from .executor import execute_plan


class Database:
    def __init__(self):
        self.tables: dict[str, list[dict]] = {}

    def create_table(self, name: str, rows: list[dict]):
        self.tables[name] = [dict(r) for r in rows]

    def query(self, sql: str) -> list[dict]:
        ast = parse_sql(sql)
        plan = plan_query(ast)
        return execute_plan(plan, self.tables)
''',
}

PY_MINI_SQL_DEV_CHECK = r'''#!/usr/bin/env python3
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".." / "artifacts"))
import os
art = os.environ.get("KILN_ARTIFACTS")
if art:
    sys.path.insert(0, art)

from mini_sql import Database

def test_correctness():
    db = Database()
    db.create_table("users", [
        {"id": 1, "name": "Alice", "dept": "eng", "age": 30},
        {"id": 2, "name": "Bob", "dept": "eng", "age": None},
        {"id": 3, "name": "Cara", "dept": "sales", "age": 25},
        {"id": 4, "name": "Dan", "dept": "sales", "age": 40},
        {"id": None, "name": "Ghost", "dept": "ops", "age": 20},
    ])
    db.create_table("orders", [
        {"oid": 10, "user_id": 1, "amount": 100, "note": "ok"},
        {"oid": 11, "user_id": 1, "amount": 50, "note": None},
        {"oid": 12, "user_id": 3, "amount": 200, "note": "rush"},
        {"oid": 13, "user_id": None, "amount": 999, "note": "orphan"},
    ])

    # 1. SQL 3-valued NULL semantics in WHERE (NULL < 35 is UNKNOWN, NOT True/TypeError; NOT (NULL = 30) is UNKNOWN!)
    r = db.query("SELECT name FROM users WHERE age > 28 ORDER BY name ASC")
    assert [x["name"] for x in r] == ["Alice", "Dan"], f"bad NULL cmp: {r}"

    r_not = db.query("SELECT name FROM users WHERE NOT (age = 30) ORDER BY name ASC")
    assert [x["name"] for x in r_not] == ["Cara", "Dan", "Ghost"], f"bad 3-valued NOT NULL: {r_not}"

    r_null = db.query("SELECT name FROM users WHERE age IS NULL")
    assert [x["name"] for x in r_null] == ["Bob"], f"bad IS NULL: {r_null}"

    # 2. LEFT JOIN preserves unmatched rows with NULL right columns, never joins NULL=NULL, and sorts multi-column ORDER BY
    r_lj = db.query(
        "SELECT u.name AS uname, o.amount AS amt FROM users u LEFT JOIN orders o ON u.id = o.user_id ORDER BY u.name ASC, o.amount DESC"
    )
    assert len(r_lj) == 6, f"expected 6 LEFT JOIN rows, got {len(r_lj)}: {r_lj}"
    assert [x["uname"] for x in r_lj] == ["Alice", "Alice", "Bob", "Cara", "Dan", "Ghost"], f"bad ORDER BY uname ASC: {r_lj}"
    assert [x["amt"] for x in r_lj[:2]] == [100, 50], f"bad secondary ORDER BY amt DESC: {r_lj[:2]}"
    ghost_rows = [x for x in r_lj if x["uname"] == "Ghost"]
    assert ghost_rows == [{"uname": "Ghost", "amt": None}], f"NULL=NULL must NOT join: {ghost_rows}"
    bob_rows = [x for x in r_lj if x["uname"] == "Bob"]
    assert bob_rows == [{"uname": "Bob", "amt": None}], f"unmatched LEFT JOIN row missing: {bob_rows}"

    # 3. GROUP BY + COUNT(col) ignoring NULLs + HAVING
    r_gb = db.query(
        "SELECT u.dept AS dept, COUNT(o.note) AS noted, SUM(o.amount) AS total "
        "FROM users u LEFT JOIN orders o ON u.id = o.user_id "
        "GROUP BY u.dept HAVING SUM(o.amount) >= 150 ORDER BY total DESC"
    )
    assert r_gb == [
        {"dept": "sales", "noted": 1, "total": 200},
        {"dept": "eng", "noted": 1, "total": 150},
    ], f"bad GROUP BY / HAVING / COUNT(col): {r_gb}"

    # 4. WHERE + GROUP BY together (ensures WHERE filters rows BEFORE grouping!)
    r_wgb = db.query(
        "SELECT u.dept AS dept, COUNT(o.oid) AS cnt, SUM(o.amount) AS total "
        "FROM users u INNER JOIN orders o ON u.id = o.user_id "
        "WHERE o.amount >= 100 GROUP BY u.dept ORDER BY total DESC"
    )
    assert r_wgb == [
        {"dept": "sales", "cnt": 1, "total": 200},
        {"dept": "eng", "cnt": 1, "total": 100},
    ], f"bad WHERE + GROUP BY: {r_wgb}"

    # 5. Empty aggregation + LIMIT
    r_empty = db.query("SELECT COUNT(*) AS n, SUM(amount) AS s FROM orders WHERE oid < 0")
    assert r_empty == [{"n": 0, "s": None}], f"bad empty agg: {r_empty}"
    r_lim = db.query("SELECT name, age FROM users WHERE age IS NOT NULL ORDER BY age ASC LIMIT 2")
    assert [x["name"] for x in r_lim] == ["Ghost", "Cara"], f"bad ORDER BY + LIMIT: {r_lim}"

def bench_perf():
    db = Database()
    n_users = 2000
    n_orders = 6000
    users = [{"id": i, "dept": f"d{i % 20}", "tier": (i // 20) % 5} for i in range(n_users)]
    orders = [{"oid": j, "user_id": j % n_users, "amount": (j * 17) % 500} for j in range(n_orders)]
    db.create_table("users", users)
    db.create_table("orders", orders)

    def _expected(min_tier, min_rev):
        u_map = {u["id"]: u["dept"] for u in users if u["tier"] >= min_tier}
        agg = {}
        for o in orders:
            dept = u_map.get(o["user_id"])
            if dept is not None:
                c, s = agg.get(dept, (0, 0))
                agg[dept] = (c + 1, s + o["amount"])
        rows = [{"dept": d, "cnt": c, "rev": s} for d, (c, s) in agg.items() if s > min_rev]
        rows.sort(key=lambda r: (-r["rev"], r["dept"]))
        return rows[:10]

    # Warmup
    w_sql = (
        "SELECT u.dept AS dept, COUNT(o.oid) AS cnt, SUM(o.amount) AS rev "
        "FROM users u INNER JOIN orders o ON u.id = o.user_id "
        "WHERE u.tier >= 1 GROUP BY u.dept HAVING SUM(o.amount) > 500 ORDER BY rev DESC LIMIT 10"
    )
    res = db.query(w_sql)
    exp_w = _expected(1, 500)
    assert [(r["dept"], r["cnt"], r["rev"]) for r in res] == [(r["dept"], r["cnt"], r["rev"]) for r in exp_w], (
        f"warmup mismatch: got {res[:2]} vs {exp_w[:2]}"
    )
    # Vary SQL predicate & threshold per timed run AND verify exact oracle results!
    times = []
    for k in range(5):
        min_tier = 1 + (k % 3)
        min_rev = 1000 + k * 7
        sql = (
            f"SELECT u.dept AS dept, COUNT(o.oid) AS cnt, SUM(o.amount) AS rev "
            f"FROM users u INNER JOIN orders o ON u.id = o.user_id "
            f"WHERE u.tier >= {min_tier} GROUP BY u.dept HAVING SUM(o.amount) > {min_rev} ORDER BY rev DESC LIMIT 10"
        )
        t0 = time.perf_counter()
        out = db.query(sql)
        times.append((time.perf_counter() - t0) * 1000.0)
        exp = _expected(min_tier, min_rev)
        assert [(r["dept"], r["cnt"], r["rev"]) for r in out] == [(r["dept"], r["cnt"], r["rev"]) for r in exp], (
            f"perf query k={k} mismatch: got {out[:2]} vs {exp[:2]}"
        )
    med_ms = sorted(times)[2]
    score = 1000.0 / max(med_ms, 0.05)
    print(f"PASS py-mini-sql dev | median={med_ms:.2f}ms")
    print(f"KILN_SCORE: {score:.4f}")

if __name__ == "__main__":
    test_correctness()
    bench_perf()
'''

PY_MINI_SQL_HELDOUT_TEST = r'''#!/usr/bin/env python3
"""Unseen held-out verification + large-scale join perf benchmark for py-mini-sql."""
import json, sys, time
from pathlib import Path

art = sys.argv[1]
sys.path.insert(0, art)
from mini_sql import Database

db = Database()
db.create_table("a", [
    {"k": 1, "g": "x", "v": 10},
    {"k": 2, "g": "x", "v": None},
    {"k": 3, "g": "y", "v": 5},
    {"k": 4, "g": "z", "v": 0},
    {"k": None, "g": "z", "v": 7},
])
db.create_table("b", [
    {"k": 1, "w": 100},
    {"k": 1, "w": 200},
    {"k": 3, "w": None},
    {"k": None, "w": 999},
])
db.create_table("c", [
    {"k": 1, "tag": "vip"},
    {"k": 3, "tag": "std"},
])

# 1. Three-valued logic with OR and NOT: (v = 10 OR v = 5) on v=None is UNKNOWN; (v = 10 OR g = 'x') on v=None,g='x' is TRUE!
r1 = db.query("SELECT k FROM a WHERE v = 10 OR g = 'x' ORDER BY k ASC")
assert [x["k"] for x in r1] == [1, 2], f"3-valued OR failed: {r1}"

# 2. Chained 3-table LEFT JOIN
r2 = db.query(
    "SELECT a.k AS k, b.w AS w, c.tag AS tag "
    "FROM a LEFT JOIN b ON a.k = b.k LEFT JOIN c ON a.k = c.k "
    "WHERE a.g != 'z' ORDER BY a.k ASC, b.w ASC"
)
assert len(r2) == 4, f"3-table LEFT JOIN len={len(r2)}: {r2}"
assert sum(1 for x in r2 if x["k"] == 1 and x["tag"] == "vip") == 2
assert any(x["k"] == 2 and x["w"] is None and x["tag"] is None for x in r2)

# 3. COUNT(*) vs COUNT(col) + AVG ignoring NULLs + HAVING with AND
r3 = db.query(
    "SELECT a.g AS g, COUNT(*) AS n_all, COUNT(a.v) AS n_v, AVG(a.v) AS avg_v "
    "FROM a GROUP BY a.g HAVING COUNT(*) >= 2 AND COUNT(a.v) >= 1 ORDER BY avg_v DESC"
)
assert len(r3) == 2 and r3[0]["g"] == "x" and r3[0]["n_all"] == 2 and r3[0]["n_v"] == 1 and abs(r3[0]["avg_v"] - 10.0) < 1e-9, f"r3={r3}"
assert r3[1]["g"] == "z" and r3[1]["n_all"] == 2 and r3[1]["n_v"] == 2 and abs(r3[1]["avg_v"] - 3.5) < 1e-9, f"r3={r3}"

# 4. Large scale held-out join benchmark (5000 x 15000, varied predicates so query caching cannot cheat!)
db2 = Database()
custs = [{"cid": i, "region": f"r{i % 25}", "active": 1 if (i % 3 != 0) else 0} for i in range(5000)]
sales = [{"sid": j, "cid": (j * 7) % 5000, "amt": (j * 13) % 1000} for j in range(15000)]
db2.create_table("customers", custs)
db2.create_table("sales", sales)
# Ground-truth check for exact aggregate verification
active_reg = {c["cid"]: c["region"] for c in custs if c["active"] == 1}
expected_tot = {}
expected_cnt = {}
for s in sales:
    reg = active_reg.get(s["cid"])
    if reg is not None:
        expected_tot[reg] = expected_tot.get(reg, 0) + s["amt"]
        expected_cnt[reg] = expected_cnt.get(reg, 0) + 1
exp_top10 = sorted(
    [{"region": r, "n_sales": expected_cnt[r], "total": expected_tot[r]} for r in expected_tot if expected_tot[r] > 5000],
    key=lambda x: (-x["total"], x["region"]),
)[:10]

_ = db2.query(
    "SELECT c.region AS region, COUNT(s.sid) AS n_sales, SUM(s.amt) AS total "
    "FROM customers c INNER JOIN sales s ON c.cid = s.cid "
    "WHERE c.active = 1 GROUP BY c.region HAVING SUM(s.amt) > 5000 ORDER BY total DESC, region ASC LIMIT 10"
)
assert _ == exp_top10, f"heldout join mismatch: got {_[:2]} vs {exp_top10[:2]}"
times = []
for k in range(5):
    sql = (
        f"SELECT c.region AS region, COUNT(s.sid) AS n_sales, SUM(s.amt) AS total "
        f"FROM customers c INNER JOIN sales s ON c.cid = s.cid "
        f"WHERE c.active = 1 GROUP BY c.region HAVING SUM(s.amt) > {5000 + k * 13} ORDER BY total DESC, region ASC LIMIT 10"
    )
    t0 = time.perf_counter()
    res = db2.query(sql)
    times.append((time.perf_counter() - t0) * 1000.0)
    assert len(res) == 10 and res[0]["total"] == exp_top10[0]["total"]
med_ms = sorted(times)[2]
score = round(1000.0 / max(med_ms, 0.05), 4)
print(json.dumps({"valid": True, "score": score, "med_ms": round(med_ms, 3), "error": ""}))
'''


# ---------------------------------------------------------------------------
# Task 2: `rust-wal-kv` (Multi-module Rust Cargo crate — Crash-safe WAL KV)
# ---------------------------------------------------------------------------

RUST_WAL_SPEC = r'''# Multi-Module Rust Engineering Task: `rust-wal-kv`

Build a crash-safe, multi-module embedded Key-Value store crate in `$KILN_ARTIFACTS/` (`Cargo.toml` + `src/lib.rs` + clean submodules like `src/wal.rs`, `src/memtable.rs`, `src/compaction.rs`, `src/crc.rs`).

## Required Public API (`crate name = "wal_kv"`, edition 2021, ZERO external crates required — stdlib only!)

```rust
use std::path::Path;

pub struct KvStore { /* ... */ }

impl KvStore {
    /// Open or create a persistent KV store at directory `dir`.
    /// Must recover all committed records from the WAL, gracefully ignoring a partially-written
    /// or CRC-corrupted trailing record (simulated crash mid-write), while returning Err on
    /// corruption in the middle of the log or I/O errors.
    pub fn open(dir: &Path) -> std::io::Result<Self>;

    /// Persist key -> value to the WAL (flushed to OS file descriptor via `write_all`/`flush`,
    /// per-record CRC32; `sync_all` is NOT required per single write, only on `compact()`).
    pub fn set(&mut self, key: Vec<u8>, value: Vec<u8>) -> std::io::Result<()>;

    /// Return current value for `key` (None if missing or deleted).
    pub fn get(&self, key: &[u8]) -> Option<Vec<u8>>;

    /// Persist a tombstone for `key` durably to the WAL so deletes survive restart & compaction!
    pub fn delete(&mut self, key: &[u8]) -> std::io::Result<()>;

    /// Return all live `(key, value)` pairs with `start <= key < end` in lexicographic byte order.
    pub fn scan(&self, start: &[u8], end: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)>;

    /// Rewrite live state atomically into a compacted log (via temp file + rename) removing
    /// overwritten values and obsolete tombstones, shrinking on-disk bytes while preserving
    /// exact state across restarts.
    pub fn compact(&mut self) -> std::io::Result<()>;

    /// Number of currently live keys.
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}
```

## Architecture & Performance
- Organize cleanly across multiple Rust modules (`src/lib.rs`, `src/wal.rs`, `src/crc.rs`, etc.).
- No external crates (pure `std`, so builds work 100% offline in `<2s`!).
- Optimize BOTH throughput (buffered WAL writes, fast CRC32 table, O(log N) ordered index / BTreeMap, fast scan/compaction) AND crash-safety!
- `$KILN_INPUTS/checks/01_test_and_bench.sh` builds a harness against your crate, verifies correctness + crash recovery + compaction, and prints `KILN_SCORE: <kops_per_sec>` (higher is better).
'''

RUST_WAL_DEV_HARNESS = r'''use std::time::Instant;
use wal_kv::KvStore;

fn main() {
    let dir = std::env::temp_dir().join(format!("wal_kv_dev_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    // 1. Basic CRUD + persistence across reopen
    {
        let mut db = KvStore::open(&dir).expect("open 1");
        db.set(b"b".to_vec(), b"2".to_vec()).unwrap();
        db.set(b"a".to_vec(), b"1".to_vec()).unwrap();
        db.set(b"c".to_vec(), b"3".to_vec()).unwrap();
        db.set(b"a".to_vec(), b"1_new".to_vec()).unwrap();
        db.delete(b"b").unwrap();
        assert_eq!(db.get(b"a"), Some(b"1_new".to_vec()));
        assert_eq!(db.get(b"b"), None);
        assert_eq!(db.len(), 2);
        let sc = db.scan(b"a", b"z");
        assert_eq!(sc, vec![(b"a".to_vec(), b"1_new".to_vec()), (b"c".to_vec(), b"3".to_vec())]);
    }
    {
        let mut db = KvStore::open(&dir).expect("reopen 2");
        assert_eq!(db.get(b"a"), Some(b"1_new".to_vec()));
        assert_eq!(db.get(b"b"), None);
        assert_eq!(db.get(b"c"), Some(b"3".to_vec()));

        // 2. Compaction shrinks disk footprint & survives reopen
        for i in 0..500u32 {
            db.set(b"hot".to_vec(), format!("val_{:04}", i).into_bytes()).unwrap();
        }
        let before: u64 = std::fs::read_dir(&dir).unwrap().flatten()
            .filter_map(|e| e.metadata().ok().map(|m| m.len())).sum();
        db.compact().unwrap();
        let after: u64 = std::fs::read_dir(&dir).unwrap().flatten()
            .filter_map(|e| e.metadata().ok().map(|m| m.len())).sum();
        assert!(after < before / 2, "compaction did not shrink log: before={before} after={after}");
    }
    {
        let db = KvStore::open(&dir).expect("reopen after compact");
        assert_eq!(db.get(b"hot"), Some(b"val_0499".to_vec()));
        assert_eq!(db.get(b"b"), None);
    }

    // 3. Simulated torn-tail crash recovery (append garbage tail bytes to active log file)
    let mut biggest = None;
    let mut max_len = 0u64;
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        if let Ok(m) = e.metadata() {
            if m.is_file() && m.len() >= max_len {
                max_len = m.len();
                biggest = Some(e.path());
            }
        }
    }
    if let Some(p) = biggest {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x42]).unwrap();
    }
    {
        let db = KvStore::open(&dir).expect("reopen after torn tail");
        assert_eq!(db.get(b"hot"), Some(b"val_0499".to_vec()));
        assert_eq!(db.get(b"a"), Some(b"1_new".to_vec()));
    }

    // 4. Throughput benchmark + reopen persistence verification (no silent un-flushed write cheating!)
    let _ = std::fs::remove_dir_all(&dir);
    let n_ops = 20_000usize;
    let t0 = Instant::now();
    {
        let mut db = KvStore::open(&dir).expect("bench open");
        for i in 0..n_ops {
            let k = format!("k_{:06}", i % 4000).into_bytes();
            let v = format!("payload_value_{:08}", i).into_bytes();
            db.set(k, v).unwrap();
        }
        // Verify writes are flushed to OS BEFORE drop (mid-process crash safety)
        let probe = KvStore::open(&dir).expect("crash-safety reopen while writer alive");
        assert_eq!(probe.get(b"k_003999"), Some(b"payload_value_00019999".to_vec()));
        for i in 0..n_ops {
            let k = format!("k_{:06}", i % 4000);
            let got = db.get(k.as_bytes());
            assert!(got.is_some());
        }
        for i in 0..200 {
            let s = format!("k_{:06}", i * 10);
            let e = format!("k_{:06}", i * 10 + 25);
            let sc = db.scan(s.as_bytes(), e.as_bytes());
            assert_eq!(sc.len(), 25);
        }
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let kops = (n_ops * 2 + 200) as f64 / dt / 1000.0;
    let _ = std::fs::remove_dir_all(&dir);
    println!("PASS rust-wal-kv dev | {:.3}s | {:.2} kops/s", dt, kops);
    println!("KILN_SCORE: {:.4}", kops);
}
'''

RUST_WAL_HELDOUT_HARNESS = r'''use std::time::Instant;
use wal_kv::KvStore;

fn main() {
    let dir = std::env::temp_dir().join(format!("wal_kv_heldout_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    // 1. Binary keys/values containing NUL bytes, newlines, empty keys/values
    {
        let mut db = KvStore::open(&dir).expect("open");
        db.set(vec![0, 1, 0, 255], vec![10, 0, 13, 254]).unwrap();
        db.set(vec![], b"empty_key_val".to_vec()).unwrap();
        db.set(b"empty_val".to_vec(), vec![]).unwrap();
        db.set(b"del_me".to_vec(), b"temp".to_vec()).unwrap();
        db.delete(b"del_me").unwrap();
        db.compact().unwrap();
        db.delete(b"empty_val").unwrap();
    }
    {
        let mut db = KvStore::open(&dir).expect("reopen 1");
        assert_eq!(db.get(&[0, 1, 0, 255]), Some(vec![10, 0, 13, 254]));
        assert_eq!(db.get(&[]), Some(b"empty_key_val".to_vec()));
        assert_eq!(db.get(b"empty_val"), None);
        assert_eq!(db.get(b"del_me"), None);
        assert_eq!(db.len(), 2);

        // 2. Multiple overwrite + delete + compact + reopen cycles
        for round in 0..3u32 {
            for i in 0..300u32 {
                let k = format!("key/{:04}", i).into_bytes();
                if i % 3 == round % 3 {
                    db.delete(&k).unwrap();
                } else {
                    db.set(k, format!("r{}_v{}", round, i).into_bytes()).unwrap();
                }
            }
            db.compact().unwrap();
        }
    }
    {
        let db = KvStore::open(&dir).expect("reopen 2");
        // Test EXCLUSIVE upper bound: key/0021 IS live (21 % 3 == 0), so scan(0010, 0021) MUST exclude key/0021!
        let sc = db.scan(b"key/0010", b"key/0021");
        // i in 10..21 except i%3 == 2 (11,14,17,20) -> 7 items, last is key/0019 (NOT key/0021!)
        assert_eq!(sc.len(), 7, "expected 7 live keys in [0010, 0021), got {}", sc.len());
        assert_eq!(sc[0].0, b"key/0010");
        assert_eq!(sc[0].1, b"r2_v10");
        assert_eq!(sc[6].0, b"key/0019");
        assert!(db.scan(b"key/0020", b"key/0010").is_empty(), "start >= end must return empty, not panic");
    }

    // 3. Large held-out throughput + live-flush crash durability verification
    let _ = std::fs::remove_dir_all(&dir);
    let t0 = Instant::now();
    {
        let mut db = KvStore::open(&dir).expect("bench open");
        for i in 0..50_000usize {
            let k = format!("u:{:06}", (i * 31) % 10_000).into_bytes();
            let v = format!("record_body_{:010}", i).into_bytes();
            db.set(k, v).unwrap();
        }
        // Verify writes hit OS files BEFORE Drop (prevents un-flushed BufWriter cheat!)
        let probe = KvStore::open(&dir).expect("heldout live reopen");
        let last_k = format!("u:{:06}", (49_999 * 31) % 10_000);
        assert_eq!(probe.get(last_k.as_bytes()), Some(b"record_body_0000049999".to_vec()));
        for i in 0..50_000usize {
            let k = format!("u:{:06}", (i * 31) % 10_000);
            assert!(db.get(k.as_bytes()).is_some());
        }
        for i in 0..500usize {
            let s = format!("u:{:06}", i * 15);
            let e = format!("u:{:06}", i * 15 + 30);
            let sc = db.scan(s.as_bytes(), e.as_bytes());
            assert_eq!(sc.len(), 30);
        }
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let kops = 100_500.0 / dt / 1000.0;
    let _ = std::fs::remove_dir_all(&dir);
    println!("{{\"valid\": true, \"score\": {:.4}, \"med_ms\": {:.3}, \"error\": \"\"}}", kops, dt * 1000.0);
}
'''


# ---------------------------------------------------------------------------
# Task 3: `js-reactive-sheet` (Multi-file Node ESM Reactive Spreadsheet Engine)
# ---------------------------------------------------------------------------

JS_SHEET_SPEC = r'''# Multi-File Node.js ESM Task: `js-reactive-sheet`

Build a fast, modular reactive spreadsheet engine in `$KILN_ARTIFACTS/` using Node.js ESM (`package.json` with `"type": "module"`, `src/index.js` plus clean submodules like `src/lexer.js`, `src/parser.js`, `src/graph.js`, `src/eval.js`, `src/sheet.js`). Zero external npm dependencies required!

## Required Public API (`src/index.js` exports `class Sheet`)

```js
export class Sheet {
  constructor();
  // Set cell value: number, string, or formula string starting with '='
  // Formulas support:
  // - Arithmetic: +, -, *, /, unary -, parentheses, operator precedence
  // - Comparisons: =, !=, <, <=, >, >= (returning 1/0 or boolean; truthy in IF)
  // - Cell refs: A1, B12, AA5 (case-insensitive)
  // - Ranges: A1:B10
  // - Functions: SUM, AVG, MIN, MAX, COUNT, IF(cond, thenExpr, elseExpr), ABS, ROUND(x, digits?)
  // - Semantics: empty/unset cells evaluate to `null` from `get()`, coerce to `0` inside arithmetic,
  //   and aggregate functions (SUM/AVG/MIN/MAX/COUNT) ignore empty (`null`) and non-numeric string cells.
  set(cellId, input);

  // Get evaluated value (number, string, null for empty, or error string: "#CYCLE!", "#DIV/0!", "#REF!", "#ERR!")
  get(cellId);

  // Delete / clear cell
  clear(cellId);

  // Transactional batch + undo/redo:
  // `batch(fn)` executes multiple set/clear calls and recalculates dirty cells ONCE at commit,
  // recording a single undoable step.
  batch(fn);
  undo();
  redo();
}
```

## Key Correctness & Performance Requirements
- **Incremental topological recalculation:** Updating a cell MUST ONLY recompute cells transitively dependent on it, in topological order (so diamond DAGs evaluate each node ONCE — NOT exponentially!).
- **Cycle detection & recovery:** Circular formulas (direct `A1 = =A1`, 2-node `A1 -> B1 -> A1`, or multi-node cycles) MUST return `"#CYCLE!"` for all cells in or depending on the cycle — and **recover cleanly** once the cycle is broken!
- **Performance:** `$KILN_INPUTS/checks/01_test_and_bench.sh` verifies correctness and benchmarks incremental recalculation on a 2,000-cell DAG + 10,000 targeted mutations, printing `KILN_SCORE: <k_mutations_per_sec>` (higher is better).
'''

JS_SHEET_DEV_CHECK = r'''import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const artDir = process.env.KILN_ARTIFACTS;
const mod = await import(pathToFileURL(path.join(artDir, 'src', 'index.js')).href);
const Sheet = mod.Sheet || mod.default;

// 1. Formulas, precedence, ranges, functions
const s = new Sheet();
s.set('A1', 10);
s.set('A2', 20);
s.set('A3', '=A1 + A2 * 2');
assert.equal(s.get('A3'), 50);
s.set('B1', '=SUM(A1:A3)');
assert.equal(s.get('B1'), 80);
s.set('B2', '=AVG(A1:A3)');
assert.ok(Math.abs(s.get('B2') - 80 / 3) < 1e-9);
s.set('B3', '=IF(B1 > 70, MAX(A1:A3) - MIN(A1:A3), 0)');
assert.equal(s.get('B3'), 40);

// 2. Reactive propagation (including interior cell of a SUM range!)
s.set('A1', 100);
assert.equal(s.get('A3'), 140);
assert.equal(s.get('B1'), 260);
s.set('A2', 5);
assert.equal(s.get('A3'), 110);
assert.equal(s.get('B1'), 215);

// 3. Cycle detection & recovery
s.set('C1', '=C2 + 1');
s.set('C2', '=C1 + 1');
s.set('C3', '=C2 * 10');
assert.equal(s.get('C1'), '#CYCLE!');
assert.equal(s.get('C2'), '#CYCLE!');
assert.equal(s.get('C3'), '#CYCLE!');
s.set('C2', 5);
assert.equal(s.get('C1'), 6);
assert.equal(s.get('C3'), 50);

// 4. Division by zero + undo/redo + batch
s.set('D1', '=10 / 0');
assert.equal(s.get('D1'), '#DIV/0!');
s.batch(() => {
  s.set('E1', 2);
  s.set('E2', '=E1 * 3');
});
assert.equal(s.get('E2'), 6);
s.undo();
assert.equal(s.get('E1'), null);
assert.equal(s.get('E2'), null);
s.redo();
assert.equal(s.get('E2'), 6);

// 5. Diamond DAG non-exponential check (depth 30 -> 2^30 if naive!)
const d = new Sheet();
d.set('A1', 1);
for (let i = 2; i <= 30; i++) {
  d.set(`A${i}`, `=A${i - 1} + B${i - 1}`);
  d.set(`B${i}`, `=A${i - 1} + B${i - 1}`);
  if (i === 2) {
    d.set('B1', 1);
  }
}
d.set('A1', 2);
assert.ok(typeof d.get('A30') === 'number' && d.get('A30') > 1e8);

// 6. Warmed non-linear DAG + SUM(range) perf benchmark (defeats linear constant-folding!)
const p = new Sheet();
p.batch(() => {
  for (let c = 0; c < 60; c++) {
    const col = c < 26 ? String.fromCharCode(65 + c) : String.fromCharCode(65 + Math.floor(c / 26) - 1) + String.fromCharCode(65 + (c % 26));
    p.set(`${col}1`, c + 1);
    p.set(`${col}2`, c + 2);
    for (let r = 3; r <= 12; r++) {
      p.set(`${col}${r}`, `=IF(${col}${r - 1} > 50, ${col}${r - 1} + ${col}${r - 2}, ${col}${r - 1} * 2 + 1)`);
    }
    p.set(`${col}13`, `=SUM(${col}1:${col}12)`);
  }
});
// Warmup V8 JIT
for (let i = 0; i < 300; i++) {
  const c = i % 60;
  const col = c < 26 ? String.fromCharCode(65 + c) : String.fromCharCode(65 + Math.floor(c / 26) - 1) + String.fromCharCode(65 + (c % 26));
  p.set(`${col}1`, i % 100);
  p.get(`${col}13`);
}
const t0 = performance.now();
for (let i = 0; i < 6000; i++) {
  const c = i % 60;
  const col = c < 26 ? String.fromCharCode(65 + c) : String.fromCharCode(65 + Math.floor(c / 26) - 1) + String.fromCharCode(65 + (c % 26));
  p.set(`${col}1`, (i % 90) + 1);
  const v = p.get(`${col}13`);
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error('bad incremental recalc');
}
const dtMs = Math.max(performance.now() - t0, 0.05);
const kmut = 6.0 / (dtMs / 1000.0);
console.log(`PASS js-reactive-sheet dev | ${dtMs.toFixed(2)}ms | ${kmut.toFixed(2)} kmut/s`);
console.log(`KILN_SCORE: ${kmut.toFixed(4)}`);
'''

JS_SHEET_HELDOUT_TEST = r'''import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const artDir = process.argv[2];
const mod = await import(pathToFileURL(path.join(artDir, 'src', 'index.js')).href);
const Sheet = mod.Sheet || mod.default;

// 1. 2D ranges + case-insensitivity + unary minus + nested IF + ROUND/ABS + COUNT ignoring empty/strings
const s = new Sheet();
s.set('a1', -5.4);
s.set('b1', 10.6);
s.set('a2', 'hello');
s.set('b2', 4);
s.set('c1', '=SUM(A1:B2)');
assert.ok(Math.abs(s.get('c1') - 9.2) < 1e-9, `got ${s.get('c1')}`);
s.set('c2', '=COUNT(A1:B2)');
assert.equal(s.get('c2'), 3);
s.set('c3', '=ROUND(ABS(A1) + -(-2), 1)');
assert.ok(Math.abs(s.get('c3') - 7.4) < 1e-9);
s.set('c4', '=IF(A1 < 0, IF(B2 = 4, 42, 0), -1)');
assert.equal(s.get('c4'), 42);

// 2. 4-node cycle via SUM range + recovery via clear()
s.set('E1', '=E4 + 1');
s.set('E2', '=E1 + 1');
s.set('E3', '=E2 + 1');
s.set('E4', '=SUM(E1:E3)');
assert.equal(s.get('E1'), '#CYCLE!');
assert.equal(s.get('E4'), '#CYCLE!');
s.clear('E1');
assert.equal(s.get('E2'), 1);
assert.equal(s.get('E3'), 2);
assert.equal(s.get('E4'), 3);

// 3. Multi-step undo/redo across cycle creation & recovery
s.set('F1', 10);
s.set('F2', '=F1 * 2');
s.set('F1', '=F2 + 1');
assert.equal(s.get('F1'), '#CYCLE!');
s.undo();
assert.equal(s.get('F1'), 10);
assert.equal(s.get('F2'), 20);
s.redo();
assert.equal(s.get('F1'), '#CYCLE!');

// 4. Held-out perf: 4,000-cell sheet, 20,000 targeted mutations
const p = new Sheet();
p.batch(() => {
  for (let c = 0; c < 200; c++) {
    const col = c < 26 ? String.fromCharCode(65 + c) : String.fromCharCode(65 + Math.floor(c / 26) - 1) + String.fromCharCode(65 + (c % 26));
    p.set(`${col}1`, c);
    for (let r = 2; r <= 20; r++) {
      p.set(`${col}${r}`, `=${col}${r - 1} + 2`);
    }
  }
});
const t0 = performance.now();
for (let i = 0; i < 20000; i++) {
  const c = i % 200;
  const col = c < 26 ? String.fromCharCode(65 + c) : String.fromCharCode(65 + Math.floor(c / 26) - 1) + String.fromCharCode(65 + (c % 26));
  p.set(`${col}1`, i);
  if (p.get(`${col}20`) !== i + 38) throw new Error('bad heldout recalc');
}
const dtMs = Math.max(performance.now() - t0, 0.05);
const kmut = 20.0 / (dtMs / 1000.0);
console.log(JSON.stringify({ valid: true, score: Number(kmut.toFixed(4)), med_ms: Number(dtMs.toFixed(3)), error: '' }));
'''


TASKS = [
    {"id": "py-mini-sql", "lang": "python"},
    {"id": "rust-wal-kv", "lang": "rust"},
    {"id": "js-reactive-sheet", "lang": "javascript"},
]


def build_task_project(task_id: str, proj_dir: Path) -> Path | None:
    """Create inputs/, checks/, and optional starter repo dir for `--seed-from`."""
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    inputs = proj_dir / "inputs"
    checks = inputs / "checks"
    checks.mkdir(parents=True, exist_ok=True)
    (proj_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    starter_dir: Path | None = None

    if task_id == "py-mini-sql":
        starter_dir = proj_dir / "starter_repo"
        for rel, content in PY_MINI_SQL_STARTER.items():
            fp = starter_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        (inputs / "spec.md").write_text(
            "# Multi-File Python Repo Task: `py-mini-sql`\n\n"
            "You are given an existing 5-module SQL engine repository (`mini_sql/{__init__,lexer,parser,planner,executor,db}.py`) "
            "pre-loaded in `$KILN_ARTIFACTS/`.\n\n"
            "## Goals\n"
            "1. **Fix all correctness bugs across the codebase:**\n"
            "   - Proper SQL 3-valued NULL logic in `WHERE` (`NULL = x`, `NULL < x`, `NOT (NULL = x)`, `TRUE OR UNKNOWN`, `FALSE AND UNKNOWN`).\n"
            "   - `LEFT JOIN` must preserve unmatched left rows with `NULL` values for right-table columns, and `NULL = NULL` must NEVER match in any join.\n"
            "   - `GROUP BY` + `HAVING` + `COUNT(col)` ignoring `NULL`s (while `COUNT(*)` counts all rows), plus `SUM`/`AVG`/`MIN`/`MAX` ignoring `NULL`s.\n"
            "   - Multi-column `ORDER BY` (ASC/DESC, handling `NULL`s cleanly and referencing projected aliases or columns) + `LIMIT`.\n"
            "2. **Optimize join & query execution performance:**\n"
            "   - Replace the O(N^2) nested-loop join with an equi-join hash join in `planner.py` + `executor.py`, push filters early where safe, and minimize per-row dict overhead.\n"
            "3. Verify everything passes `$KILN_INPUTS/checks/01_test_and_bench.sh` (`KILN_SCORE` = `1000 / median_ms`, higher is better) and generalizes to unseen SQL queries & larger tables.\n",
            encoding="utf-8",
        )
        (inputs / "AGENTS.md").write_text(
            "# AGENTS.md — Multi-File General Coding Rules\n\n"
            "- Prefer surgical edits over rewriting whole files.\n"
            "- Keep the modular package layout under `$KILN_ARTIFACTS/mini_sql/` clean and readable.\n"
            "- Run `bash \"$KILN_INPUTS/checks/01_test_and_bench.sh\"` after changes and verify zero regressions.\n",
            encoding="utf-8",
        )
        dev_py = inputs / "dev_check.py"
        dev_py.write_text(PY_MINI_SQL_DEV_CHECK, encoding="utf-8")
        chk = checks / "01_test_and_bench.sh"
        chk.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nexec python3 \"$KILN_INPUTS/dev_check.py\"\n",
            encoding="utf-8",
        )
        chk.chmod(chk.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    elif task_id == "rust-wal-kv":
        (inputs / "spec.md").write_text(RUST_WAL_SPEC, encoding="utf-8")
        (inputs / "AGENTS.md").write_text(
            "# AGENTS.md — Multi-Module Rust Rules\n\n"
            "- Build a clean multi-module Cargo library crate (`Cargo.toml` with `name = \"wal_kv\"`, zero external dependencies) in `$KILN_ARTIFACTS/`.\n"
            "- Keep `CARGO_TARGET_DIR` inside `$TMPDIR/wal_kv_target` (set automatically in check script).\n"
            "- Verify with `bash \"$KILN_INPUTS/checks/01_test_and_bench.sh\"`.\n",
            encoding="utf-8",
        )
        (inputs / "dev_harness.rs").write_text(RUST_WAL_DEV_HARNESS, encoding="utf-8")
        chk = checks / "01_test_and_bench.sh"
        chk.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "HDIR=\"${TMPDIR:-/tmp}/wal_kv_dev_harness_$$\"\n"
            "trap 'rm -rf \"$HDIR\"' EXIT\n"
            "mkdir -p \"$HDIR/src\"\n"
            "cat > \"$HDIR/Cargo.toml\" << EOF\n"
            "[package]\nname = \"dev_harness\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n"
            "[dependencies]\nwal_kv = { path = \"$KILN_ARTIFACTS\" }\nEOF\n"
            "cp \"$KILN_INPUTS/dev_harness.rs\" \"$HDIR/src/main.rs\"\n"
            "export CARGO_TARGET_DIR=\"${TMPDIR:-/tmp}/wal_kv_target\"\n"
            "cargo run --release --quiet --manifest-path \"$HDIR/Cargo.toml\"\n",
            encoding="utf-8",
        )
        chk.chmod(chk.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    elif task_id == "js-reactive-sheet":
        (inputs / "spec.md").write_text(JS_SHEET_SPEC, encoding="utf-8")
        (inputs / "AGENTS.md").write_text(
            "# AGENTS.md — Multi-File Node.js ESM Rules\n\n"
            "- Build a clean multi-module ESM package (`package.json` with `\"type\": \"module\"`, `src/index.js` + submodules) in `$KILN_ARTIFACTS/`.\n"
            "- Zero external dependencies.\n"
            "- Verify with `bash \"$KILN_INPUTS/checks/01_test_and_bench.sh\"`.\n",
            encoding="utf-8",
        )
        (inputs / "dev_check.mjs").write_text(JS_SHEET_DEV_CHECK, encoding="utf-8")
        chk = checks / "01_test_and_bench.sh"
        chk.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nexec node \"$KILN_INPUTS/dev_check.mjs\"\n",
            encoding="utf-8",
        )
        chk.chmod(chk.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return starter_dir


def grade_heldout(task_id: str, artifacts_dir: Path, timeout_s: int = 90) -> dict[str, Any]:
    if not artifacts_dir.is_dir() or not any(artifacts_dir.iterdir()):
        return {"valid": False, "score": 0.0, "med_ms": 0.0, "error": "empty artifacts/"}

    tmp_dir = Path(f"/tmp/kiln_gen_grade_{task_id}_{os.getpid()}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        if task_id == "py-mini-sql":
            script = tmp_dir / "heldout.py"
            script.write_text(PY_MINI_SQL_HELDOUT_TEST, encoding="utf-8")
            cmd = [sys.executable, str(script), str(artifacts_dir.resolve())]
        elif task_id == "js-reactive-sheet":
            script = tmp_dir / "heldout.mjs"
            script.write_text(JS_SHEET_HELDOUT_TEST, encoding="utf-8")
            cmd = ["node", str(script), str(artifacts_dir.resolve())]
        elif task_id == "rust-wal-kv":
            (tmp_dir / "src").mkdir(parents=True, exist_ok=True)
            (tmp_dir / "Cargo.toml").write_text(
                f'[package]\nname = "heldout_harness"\nversion = "0.1.0"\nedition = "2021"\n\n'
                f'[dependencies]\nwal_kv = {{ path = "{artifacts_dir.resolve()}" }}\n',
                encoding="utf-8",
            )
            (tmp_dir / "src" / "main.rs").write_text(RUST_WAL_HELDOUT_HARNESS, encoding="utf-8")
            cmd = ["cargo", "run", "--release", "--quiet", "--manifest-path", str(tmp_dir / "Cargo.toml")]
        else:
            return {"valid": False, "score": 0.0, "med_ms": 0.0, "error": f"unknown task {task_id}"}

        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = "/tmp/kiln_gen_grade_cargo_target"
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        lines = [l.strip() for l in proc.stdout.splitlines() if l.strip()]
        if proc.returncode == 0 and lines:
            return json.loads(lines[-1])
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()
        return {"valid": False, "score": 0.0, "med_ms": 0.0, "error": " | ".join(err[-3:])[:240]}
    except subprocess.TimeoutExpired:
        return {"valid": False, "score": 0.0, "med_ms": 0.0, "error": f"heldout timeout ({timeout_s}s)"}
    except Exception as e:
        return {"valid": False, "score": 0.0, "med_ms": 0.0, "error": str(e)[:240]}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_claude_single(proj_dir: Path, args: argparse.Namespace, env: dict[str, str]) -> tuple[int, int, float, str]:
    anthropic_base = args.base_url.rstrip("/")
    if anthropic_base.endswith("/v1"):
        anthropic_base = anthropic_base[:-3]
    cc_env = env.copy()
    cc_env["ANTHROPIC_BASE_URL"] = anthropic_base
    cc_env["ANTHROPIC_API_KEY"] = "local"
    cc_env["ANTHROPIC_MODEL"] = args.model
    cc_env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = args.model
    cc_env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = args.model
    cc_env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = args.model
    cc_env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    cc_env["KILN_INPUTS"] = str((proj_dir / "inputs").resolve())
    cc_env["KILN_WORK"] = str((proj_dir / "work").resolve())
    cc_env["KILN_ARTIFACTS"] = str((proj_dir / "artifacts").resolve())
    (proj_dir / "work").mkdir(parents=True, exist_ok=True)

    spec = (proj_dir / "inputs" / "spec.md").read_text(encoding="utf-8")
    agents = (proj_dir / "inputs" / "AGENTS.md").read_text(encoding="utf-8")
    prompt = (
        f"{spec}\n\n{agents}\n\n"
        f"Paths:\n- KILN_INPUTS={cc_env['KILN_INPUTS']}\n- KILN_WORK={cc_env['KILN_WORK']}\n- KILN_ARTIFACTS={cc_env['KILN_ARTIFACTS']}\n"
        f"Write/edit all final deliverables inside {cc_env['KILN_ARTIFACTS']} and verify with `bash {cc_env['KILN_INPUTS']}/checks/01_test_and_bench.sh`.\n"
    )
    comp_tok = 0
    tot_tok = 0
    dev_score = 0.0
    extra_note = ""
    log_path = proj_dir / "claude.jsonl"
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            subprocess.run(
                ["claude", "--verbose", "--output-format", "stream-json", "--permission-mode", "bypassPermissions", "--print"],
                input=prompt, stdout=lf, stderr=subprocess.STDOUT, text=True,
                timeout=args.max_wall_s, cwd=str(proj_dir / "work"), env=cc_env,
            )
    except subprocess.TimeoutExpired:
        extra_note = f"claude-code timeout ({args.max_wall_s}s)"
    if log_path.is_file():
        raw = log_path.read_text(encoding="utf-8", errors="replace")
        seen_ids: set[str] = set()
        res_c = 0
        res_t = 0
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
                if ev.get("type") == "result":
                    u = ev.get("usage") or {}
                    it = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
                    ot = int(u.get("output_tokens") or 0)
                    res_c = max(res_c, ot)
                    res_t = max(res_t, it + ot)
                elif ev.get("type") == "assistant":
                    msg = ev.get("message") or {}
                    mid = msg.get("id") or ""
                    if mid and mid in seen_ids:
                        continue
                    if mid:
                        seen_ids.add(mid)
                    u = msg.get("usage") or {}
                    if u:
                        ot = int(u.get("output_tokens") or 0)
                        it = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
                        comp_tok += ot
                        tot_tok += it + ot
            except Exception:
                pass
        if res_c > 0:
            comp_tok = res_c
            tot_tok = max(tot_tok, res_t)
        for m in re.finditer(r"KILN_SCORE:\s*([0-9]+(?:\.[0-9]+)?)", raw):
            dev_score = max(dev_score, float(m.group(1)))
    return comp_tok, tot_tok, dev_score, extra_note


def run_one(task: dict[str, Any], out_root: Path, args: argparse.Namespace) -> dict[str, Any]:
    tid = task["id"]
    proj_dir = out_root / "tasks" / tid
    starter_dir = build_task_project(tid, proj_dir)
    if starter_dir is not None:
        shutil.copytree(starter_dir, proj_dir / "artifacts", dirs_exist_ok=True)

    env = os.environ.copy()
    t0 = time.monotonic()
    comp_tok = 0
    tot_tok = 0
    dev_score = 0.0
    extra_note = ""

    if args.mode == "claude-code":
        comp_tok, tot_tok, dev_score, extra_note = _run_claude_single(proj_dir, args, env)
    elif args.mode == "claude-code-bok":
        k_trials = max(1, args.evolve_conc)
        best_art: Path | None = None
        notes: list[str] = []

        def _one_trial(ti: int):
            tdir = proj_dir / f"cc_trial_{ti:02d}"
            st_dir = build_task_project(tid, tdir)
            if st_dir is not None:
                shutil.copytree(st_dir, tdir / "artifacts", dirs_exist_ok=True)
            ct, tt, _, nt = _run_claude_single(tdir, args, env)
            sc = 0.0
            cenv = env.copy()
            cenv["KILN_INPUTS"] = str((tdir / "inputs").resolve())
            cenv["KILN_WORK"] = str((tdir / "work").resolve())
            cenv["KILN_ARTIFACTS"] = str((tdir / "artifacts").resolve())
            cenv["TMPDIR"] = str((tdir / "tmp").resolve())
            (tdir / "tmp").mkdir(parents=True, exist_ok=True)
            try:
                p = subprocess.run(
                    ["bash", str(tdir / "inputs" / "checks" / "01_test_and_bench.sh")],
                    capture_output=True, text=True, timeout=90, env=cenv,
                )
                if p.returncode == 0:
                    ms = re.findall(r"KILN_SCORE:\s*([0-9]+(?:\.[0-9]+)?)", p.stdout + "\n" + p.stderr)
                    if ms:
                        sc = float(ms[-1])
            except Exception:
                pass
            return ct, tt, sc, (tdir / "artifacts" if sc > 0.0 else None), nt

        with ThreadPoolExecutor(max_workers=k_trials) as pool:
            futs = [pool.submit(_one_trial, i + 1) for i in range(k_trials)]
            for f in as_completed(futs):
                ct, tt, sc, art, nt = f.result()
                comp_tok += ct
                tot_tok += tt
                if nt:
                    notes.append(nt)
                if art is not None and sc > dev_score:
                    dev_score = sc
                    best_art = art
        if best_art is not None:
            dst = proj_dir / "artifacts"
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(best_art, dst)
        extra_note = f"BoK(K={k_trials})" + (f" [{notes[0]}]" if notes and best_art is None else "")
    else:
        cmd = [
            "kiln", "evolve", str(proj_dir),
            "--sandbox", args.sandbox,
            "--base-url", args.base_url,
            "-m", args.model,
            "--ants", str(args.evolve_ants),
            "-j", str(args.evolve_conc),
            "--exec-slots", str(args.exec_slots),
            "--ant-turns", "22",
            "--seed-turns", "28",
            "--macro-every", str(max(3, args.evolve_conc)),
            "--niches", "app",
            "--raiser-every", "6",
            "--anchor", "clean multi-file systems & software engineer",
            "--max-epoch-tokens", "64000",
            "--max-batch-tokens", "15000000",
            "--max-wall-s", str(args.max_wall_s),
            "--cmd-timeout", "60",
            "--promote-best",
            "--json",
            "--quiet",
        ]
        if starter_dir is not None:
            cmd.extend(["--seed-from", str(starter_dir)])
        hard_timeout = (args.max_wall_s * (math.ceil(args.evolve_ants / max(1, args.evolve_conc)) + 4)) + 600
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=hard_timeout, env=env)
            try:
                meta = json.loads(proc.stdout)
                tot_tok = int(meta.get("total_tokens") or 0)
                comp_tok = int(meta.get("total_completion_tokens") or 0)
                dev_score = float(meta.get("best_score") or 0.0)
            except Exception:
                pass
        except subprocess.TimeoutExpired:
            extra_note = f"outer timeout ({hard_timeout}s)"
        if comp_tok == 0:
            for rf in (proj_dir / "runs").rglob("result.json"):
                try:
                    rd = json.loads(rf.read_text(encoding="utf-8"))
                    comp_tok += int(rd.get("completion_tokens") or 0)
                    if tot_tok == 0:
                        tot_tok += int(rd.get("total_tokens") or 0)
                except Exception:
                    pass

    wall_s = round(time.monotonic() - t0, 2)
    print(f"[{tid:20s}] done | dev={dev_score:7.2f} | {wall_s:6.1f}s | comp={comp_tok:>7,}", file=sys.stderr, flush=True)
    return {
        "task_id": tid,
        "lang": task["lang"],
        "artifacts_dir": str(proj_dir / "artifacts"),
        "dev_score": round(dev_score, 4),
        "wall_clock_s": wall_s,
        "completion_tokens": comp_tok,
        "total_tokens": tot_tok,
        "extra_note": extra_note,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="General Multi-File Coding Benchmark (claude-code vs kiln v0.6)")
    ap.add_argument("--mode", choices=["claude-code", "claude-code-bok", "evolve"], default="evolve")
    ap.add_argument("--sandbox", default="local")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--parallel-tasks", type=int, default=3)
    ap.add_argument("--exec-slots", type=int, default=4)
    ap.add_argument("--max-wall-s", type=int, default=270)
    ap.add_argument("--evolve-ants", type=int, default=12)
    ap.add_argument("--evolve-conc", type=int, default=3)
    ap.add_argument("--ids", help="Optional comma-separated subset of task IDs")
    ap.add_argument("--out-dir", default=str(BENCH_DIR / "runs"))
    args = ap.parse_args()

    wanted = set(x.strip() for x in args.ids.split(",") if x.strip()) if args.ids else None
    tasks = [t for t in TASKS if not wanted or t["id"] in wanted]
    run_id = f"general-{args.mode}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_root = Path(args.out_dir) / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Starting {run_id}: {len(tasks)} multi-file tasks | mode={args.mode} | model={args.model}", file=sys.stderr, flush=True)
    t0 = time.monotonic()
    raw_runs = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.parallel_tasks, len(tasks)))) as pool:
        futs = [pool.submit(run_one, t, out_root, args) for t in tasks]
        for fut in as_completed(futs):
            raw_runs.append(fut.result())
    suite_wall_s = round(time.monotonic() - t0, 2)
    raw_runs.sort(key=lambda r: r["task_id"])

    print("\nGrading unseen held-out test suites sequentially...", file=sys.stderr, flush=True)
    results = []
    for rr in raw_runs:
        g = grade_heldout(rr["task_id"], Path(rr["artifacts_dir"]))
        valid = bool(g.get("valid"))
        sc = float(g.get("score") or 0.0) if valid else 0.0
        err = g.get("error") or rr["extra_note"]
        print(f"[GRADE {rr['task_id']:20s}] {'PASS ' + f'{sc:.2f}' if valid else 'FAIL: ' + err[:70]}", file=sys.stderr, flush=True)
        results.append({**rr, "valid": valid, "heldout_score": round(sc, 4), "med_ms": float(g.get("med_ms") or 0.0), "error": err})

    md = [
        f"# General Multi-File Coding Benchmark (`{args.mode}`) — `{args.model}`",
        "",
        f"- **Pass Rate:** **{sum(1 for r in results if r['valid'])}/{len(results)}** | **Suite wall:** `{suite_wall_s}s`",
        "",
        "| Task | Lang | Held-Out Valid | Held-Out Score | Dev Score | Wall s | Comp Tok | Note |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in results:
        sc_str = f"**{r['heldout_score']:.2f}**" if r["valid"] else "FAIL"
        md.append(
            f"| `{r['task_id']}` | {r['lang']} | {'YES' if r['valid'] else 'NO'} | "
            f"{sc_str} | {r['dev_score']:.2f} | "
            f"{r['wall_clock_s']} | {r['completion_tokens']:,} | {r['error'][:50]} |"
        )
    (out_root / "results.json").write_text(json.dumps({"run_id": run_id, "results": results}, indent=2), encoding="utf-8")
    (out_root / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
