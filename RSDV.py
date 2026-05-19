#!/usr/bin/env python3
"""
LLM Relational Synthetic Data Validity Study (Constraint-Graph Families)

What this script gives you (end-to-end skeleton you can run today):
- Generates controlled schema families: depth-chain, fanout-star, composite-key stress
- Creates a fresh SQLite database per trial
- Executes DDL with PK/FK/UNIQUE/CHECK constraints enabled
- Runs generation methods M1/M2/M3/M4:
  - M1: one-shot prompt (stubbed)
  - M2: topological (dependency-ordered) generation (stubbed)
  - M3: ID-catalog/structured IDs (stubbed)
  - M4: generate → validate (INSERT) → repair loop (stubbed)
- Parses LLM output (expects SQL INSERT statements)
- Logs failure types and metrics to CSV

You must implement `call_llm(prompt: str) -> str` for your chosen provider/model.

Run examples:
  python llm_relational_study.py --family depth --max_depth 6 --rows 200 --runs 10
  python llm_relational_study.py --family fanout --fanouts 2,4,8,12 --rows 200 --runs 10
  python llm_relational_study.py --family composite --rows 500 --runs 10
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import random
import re
import sqlite3
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# ----------------------------
# Configuration + Utilities
# ----------------------------

INSERT_RE = re.compile(r"^\s*INSERT\s+INTO\s+", re.IGNORECASE)
SQL_STMT_SPLIT_RE = re.compile(r";\s*(?=(?:[^']*'[^']*')*[^']*$)")  # naive split on ; not inside single-quotes


def now_ms() -> int:
    return int(time.time() * 1000)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def sqlite_connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, isolation_level=None)  # autocommit
    con.execute("PRAGMA foreign_keys = ON;")
    con.execute("PRAGMA journal_mode = WAL;")
    con.execute("PRAGMA synchronous = NORMAL;")
    return con


# ----------------------------
# Schema Families
# ----------------------------

@dataclass(frozen=True)
class SchemaSpec:
    name: str
    ddl: str
    topo_order: List[str]  # tables in dependency order (parents first)
    tables: List[str]


def schema_family_depth(depth: int) -> SchemaSpec:
    """
    Depth chain: T1 -> T2 -> ... -> Td
    Each Ti has:
      id INTEGER PRIMARY KEY
      payload INTEGER CHECK(payload BETWEEN 1 AND 1000000)
      (for i>1) prev_id INTEGER NOT NULL REFERENCES T(i-1)(id)
    """
    assert depth >= 1
    ddls = []
    tables = [f"T{i}" for i in range(1, depth + 1)]
    for i, t in enumerate(tables, start=1):
        if i == 1:
            ddls.append(f"""
            CREATE TABLE {t}(
              id INTEGER PRIMARY KEY,
              payload INTEGER NOT NULL CHECK(payload BETWEEN 1 AND 1000000)
            );
            """)
        else:
            prev = tables[i - 2]
            ddls.append(f"""
            CREATE TABLE {t}(
              id INTEGER PRIMARY KEY,
              payload INTEGER NOT NULL CHECK(payload BETWEEN 1 AND 1000000),
              prev_id INTEGER NOT NULL,
              FOREIGN KEY(prev_id) REFERENCES {prev}(id)
            );
            """)
    return SchemaSpec(
        name=f"depth_{depth}",
        ddl="\n".join(ddls),
        topo_order=tables[:],
        tables=tables[:],
    )


def schema_family_fanout(fanout: int) -> SchemaSpec:
    """
    Star: T1 -> T2..Tk
    T1(id PK, payload CHECK)
    Each child Ti(id PK, payload CHECK, root_id FK -> T1)
    """
    assert fanout >= 2
    ddls = []
    root = "T1"
    children = [f"T{i}" for i in range(2, fanout + 2)]
    ddls.append(f"""
    CREATE TABLE {root}(
      id INTEGER PRIMARY KEY,
      payload INTEGER NOT NULL CHECK(payload BETWEEN 1 AND 1000000)
    );
    """)
    for c in children:
        ddls.append(f"""
        CREATE TABLE {c}(
          id INTEGER PRIMARY KEY,
          payload INTEGER NOT NULL CHECK(payload BETWEEN 1 AND 1000000),
          root_id INTEGER NOT NULL,
          FOREIGN KEY(root_id) REFERENCES {root}(id)
        );
        """)
    return SchemaSpec(
        name=f"fanout_{fanout}",
        ddl="\n".join(ddls),
        topo_order=[root] + children,
        tables=[root] + children,
    )


def schema_family_composite() -> SchemaSpec:
    """
    Composite-key stress (university-like):
      Students(student_id PK, email UNIQUE, age CHECK)
      Courses(course_id PK, code UNIQUE, credits CHECK)
      Enrollments(student_id FK, course_id FK, term TEXT, grade CHECK, PK(student_id, course_id, term))
    """
    ddl = """
    CREATE TABLE Students(
      student_id INTEGER PRIMARY KEY,
      email TEXT NOT NULL UNIQUE,
      age INTEGER NOT NULL CHECK(age BETWEEN 16 AND 120)
    );

    CREATE TABLE Courses(
      course_id INTEGER PRIMARY KEY,
      code TEXT NOT NULL UNIQUE,
      credits INTEGER NOT NULL CHECK(credits IN (1,2,3,4,5,6))
    );

    CREATE TABLE Enrollments(
      student_id INTEGER NOT NULL,
      course_id INTEGER NOT NULL,
      term TEXT NOT NULL,
      grade INTEGER NOT NULL CHECK(grade BETWEEN 0 AND 100),
      PRIMARY KEY(student_id, course_id, term),
      FOREIGN KEY(student_id) REFERENCES Students(student_id),
      FOREIGN KEY(course_id) REFERENCES Courses(course_id)
    );
    """
    return SchemaSpec(
        name="composite_university",
        ddl=ddl,
        topo_order=["Students", "Courses", "Enrollments"],
        tables=["Students", "Courses", "Enrollments"],
    )


# ----------------------------
# LLM Interaction (YOU implement)
# ----------------------------

def call_llm(prompt: str) -> str:
    """
    Replace this with your LLM call (OpenAI / Azure / local model).
    MUST return SQL INSERT statements only, ideally.

    For example, using OpenAI Responses API you might:
      - send prompt
      - return model output text

    This stub throws to force you to implement it.
    """
    raise NotImplementedError("Implement call_llm(prompt) with your provider/model.")


# ----------------------------
# Prompt Templates (M1-M4)
# ----------------------------

def prompt_one_shot(schema: SchemaSpec, rows_per_table: int, seed: int) -> str:
    return f"""
You are generating relational synthetic data that MUST satisfy all constraints.

Output ONLY SQL INSERT statements. No explanations. No markdown.

SQLite dialect.

Random seed: {seed}

SCHEMA DDL:
{schema.ddl}

TASK:
Generate data for ALL tables in the schema.
- For each table, insert exactly {rows_per_table} rows.
- Use integer IDs from 1..{rows_per_table} for every table's primary key column named 'id' or '*_id' where applicable.
- All FOREIGN KEY references must point to existing parent rows.
- All CHECK and UNIQUE constraints must be satisfied.
- If a table has a foreign key column, choose its value uniformly from valid parent IDs 1..{rows_per_table}.
- Ensure composite primary keys in Enrollments are unique.

Output SQL only.
""".strip()


def prompt_topo_for_table(schema: SchemaSpec, table: str, rows_per_table: int, seed: int, id_catalog: Optional[str]) -> str:
    extra = f"\nVALID ID CATALOG:\n{id_catalog}\n" if id_catalog else ""
    return f"""
You are generating data for ONE table. Output ONLY SQL INSERT statements for that table.

SQLite dialect. No commentary.

Random seed: {seed}

SCHEMA DDL:
{schema.ddl}

{extra}

TASK:
Generate exactly {rows_per_table} rows for table {table}.
- Respect all constraints (PK/UNIQUE/CHECK/FK).
- If PK is integer (id or *_id), use values 1..{rows_per_table} unless table uses a composite PK.
- For FK columns, choose only from VALID referenced IDs.

Output SQL only.
""".strip()


def prompt_repair(schema: SchemaSpec, failing_sql: str, db_error: str, seed: int) -> str:
    return f"""
You will repair SQL INSERT statements to satisfy constraints.

Output ONLY corrected SQL INSERT statements.
No explanations. No markdown.

Random seed: {seed}

SCHEMA DDL:
{schema.ddl}

FAILING SQL (may contain multiple INSERTs):
{failing_sql}

DATABASE ERROR:
{db_error}

TASK:
Provide corrected INSERT statements that fix the error while keeping the same row counts and target tables.
Only change the minimum necessary values to satisfy constraints.
Output SQL only.
""".strip()


# ----------------------------
# SQL Parsing + Execution
# ----------------------------

def extract_insert_statements(text: str) -> List[str]:
    """
    Extract SQL statements, keep only INSERTs.
    Assumes statements end with ';' (best) but tolerates last missing ';'.
    """
    # Remove code fences if model adds them
    text = re.sub(r"^```.*?\n", "", text.strip())
    text = re.sub(r"\n```$", "", text.strip())

    parts = [p.strip() for p in SQL_STMT_SPLIT_RE.split(text) if p.strip()]
    stmts = []
    for p in parts:
        stmt = p if p.endswith(";") else (p + ";")
        if INSERT_RE.match(stmt):
            stmts.append(stmt)
    return stmts


@dataclass
class ExecResult:
    ok: bool
    error: Optional[str]
    inserted_statements: int
    elapsed_ms: int


def exec_inserts(con: sqlite3.Connection, insert_stmts: List[str]) -> ExecResult:
    start = now_ms()
    try:
        cur = con.cursor()
        for s in insert_stmts:
            cur.execute(s)
        elapsed = now_ms() - start
        return ExecResult(ok=True, error=None, inserted_statements=len(insert_stmts), elapsed_ms=elapsed)
    except Exception as e:
        elapsed = now_ms() - start
        return ExecResult(ok=False, error=str(e), inserted_statements=0, elapsed_ms=elapsed)


def create_schema(con: sqlite3.Connection, schema: SchemaSpec) -> None:
    cur = con.cursor()
    # Ensure clean
    for t in reversed(schema.tables):
        cur.execute(f"DROP TABLE IF EXISTS {t};")
    cur.executescript(schema.ddl)


# ----------------------------
# Metrics + Error Classification
# ----------------------------

def classify_sqlite_error(err: str) -> str:
    e = err.lower()
    if "foreign key constraint failed" in e:
        return "FK"
    if "unique constraint failed" in e:
        return "UNIQUE_OR_PK"
    if "check constraint failed" in e:
        return "CHECK"
    if "not null constraint failed" in e:
        return "NOT_NULL"
    if "syntax error" in e:
        return "SYNTAX"
    return "OTHER"


@dataclass
class TrialMetrics:
    family: str
    schema_name: str
    method: str
    runs: int
    seed: int
    rows_per_table: int
    ok: bool
    error_type: Optional[str]
    error_msg: Optional[str]
    inserts_executed: int
    elapsed_ms: int
    repair_iters: int


# ----------------------------
# Generation Methods M1-M4
# ----------------------------

def method_m1_one_shot(con: sqlite3.Connection, schema: SchemaSpec, rows: int, seed: int) -> Tuple[bool, int, int, Optional[str]]:
    prompt = prompt_one_shot(schema, rows, seed)
    out = call_llm(prompt)
    stmts = extract_insert_statements(out)
    res = exec_inserts(con, stmts)
    return res.ok, res.inserted_statements, res.elapsed_ms, res.error


def build_id_catalog(con: sqlite3.Connection, schema: SchemaSpec, max_ids_preview: int = 30) -> str:
    """
    Compact "catalog" of valid IDs to help LLM avoid inventing IDs.
    For big tables, preview a prefix + describe the range.
    """
    lines = []
    cur = con.cursor()

    for t in schema.tables:
        # best-effort: find integer PK column
        pk_col = None
        info = cur.execute(f"PRAGMA table_info({t});").fetchall()
        # PRAGMA table_info: (cid,name,type,notnull,dflt_value,pk)
        pk_cols = [r[1] for r in info if r[5] > 0]
        if len(pk_cols) == 1:
            pk_col = pk_cols[0]

        if pk_col:
            rows = cur.execute(f"SELECT {pk_col} FROM {t} ORDER BY {pk_col} LIMIT {max_ids_preview};").fetchall()
            ids = [str(r[0]) for r in rows]
            total = cur.execute(f"SELECT COUNT(*) FROM {t};").fetchone()[0]
            if total > max_ids_preview:
                lines.append(f"{t}.{pk_col}: first {max_ids_preview} IDs = [{', '.join(ids)}], total={total} (likely range 1..{total})")
            else:
                lines.append(f"{t}.{pk_col}: IDs = [{', '.join(ids)}]")
        else:
            lines.append(f"{t}: composite/no single PK preview omitted")
    return "\n".join(lines)


def method_m2_topo(con: sqlite3.Connection, schema: SchemaSpec, rows: int, seed: int) -> Tuple[bool, int, int, Optional[str]]:
    """
    Generate per table in topological order. No repair loop.
    """
    total_inserts = 0
    total_ms = 0
    for t in schema.topo_order:
        prompt = prompt_topo_for_table(schema, t, rows, seed, id_catalog=None)
        out = call_llm(prompt)
        stmts = extract_insert_statements(out)
        res = exec_inserts(con, stmts)
        total_ms += res.elapsed_ms
        if not res.ok:
            return False, total_inserts, total_ms, res.error
        total_inserts += res.inserted_statements
    return True, total_inserts, total_ms, None


def method_m3_topo_with_id_catalog(con: sqlite3.Connection, schema: SchemaSpec, rows: int, seed: int) -> Tuple[bool, int, int, Optional[str]]:
    """
    Generate per table in topo order, and for each child table provide a compact ID catalog
    based on already-generated parents.
    """
    total_inserts = 0
    total_ms = 0
    for i, t in enumerate(schema.topo_order):
        catalog = None
        if i > 0:
            catalog = build_id_catalog(con, schema)
        prompt = prompt_topo_for_table(schema, t, rows, seed, id_catalog=catalog)
        out = call_llm(prompt)
        stmts = extract_insert_statements(out)
        res = exec_inserts(con, stmts)
        total_ms += res.elapsed_ms
        if not res.ok:
            return False, total_inserts, total_ms, res.error
        total_inserts += res.inserted_statements
    return True, total_inserts, total_ms, None


def method_m4_repair_loop(con: sqlite3.Connection, schema: SchemaSpec, rows: int, seed: int, max_iters: int = 3) -> Tuple[bool, int, int, Optional[str], int]:
    """
    One-shot generate all tables, attempt insert, then repair loop on failure.
    """
    prompt = prompt_one_shot(schema, rows, seed)
    out = call_llm(prompt)
    stmts = extract_insert_statements(out)

    total_inserts = 0
    total_ms = 0

    res = exec_inserts(con, stmts)
    total_ms += res.elapsed_ms
    if res.ok:
        return True, res.inserted_statements, total_ms, None, 0

    failing_sql = "\n".join(stmts)
    err = res.error or "unknown error"
    for it in range(1, max_iters + 1):
        rep_prompt = prompt_repair(schema, failing_sql, err, seed + it)
        rep_out = call_llm(rep_prompt)
        rep_stmts = extract_insert_statements(rep_out)

        # Reset DB each iteration to avoid partial inserts / inconsistent state
        create_schema(con, schema)
        rep_res = exec_inserts(con, rep_stmts)
        total_ms += rep_res.elapsed_ms
        if rep_res.ok:
            total_inserts = rep_res.inserted_statements
            return True, total_inserts, total_ms, None, it
        failing_sql = "\n".join(rep_stmts)
        err = rep_res.error or "unknown error"

    return False, 0, total_ms, err, max_iters


# ----------------------------
# Experiment Harness
# ----------------------------

def run_trial(
    out_dir: str,
    family: str,
    schema: SchemaSpec,
    method: str,
    rows: int,
    seed: int,
    run_idx: int,
) -> TrialMetrics:
    ensure_dir(out_dir)
    db_path = os.path.join(out_dir, f"{family}__{schema.name}__{method}__seed{seed}__run{run_idx}.sqlite")
    if os.path.exists(db_path):
        os.remove(db_path)

    con = sqlite_connect(db_path)
    create_schema(con, schema)

    ok = False
    inserts = 0
    elapsed = 0
    err = None
    repair_iters = 0

    try:
        if method == "M1":
            ok, inserts, elapsed, err = method_m1_one_shot(con, schema, rows, seed)
        elif method == "M2":
            ok, inserts, elapsed, err = method_m2_topo(con, schema, rows, seed)
        elif method == "M3":
            ok, inserts, elapsed, err = method_m3_topo_with_id_catalog(con, schema, rows, seed)
        elif method == "M4":
            ok, inserts, elapsed, err, repair_iters = method_m4_repair_loop(con, schema, rows, seed, max_iters=3)
        else:
            raise ValueError(f"Unknown method {method}")
    finally:
        con.close()

    error_type = classify_sqlite_error(err) if err else None
    return TrialMetrics(
        family=family,
        schema_name=schema.name,
        method=method,
        runs=1,
        seed=seed,
        rows_per_table=rows,
        ok=ok,
        error_type=error_type,
        error_msg=err,
        inserts_executed=inserts,
        elapsed_ms=elapsed,
        repair_iters=repair_iters,
    )


def write_metrics_csv(path: str, rows: List[TrialMetrics]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "family",
            "schema_name",
            "method",
            "seed",
            "rows_per_table",
            "ok",
            "error_type",
            "elapsed_ms",
            "inserts_executed",
            "repair_iters",
            "error_msg",
        ])
        for r in rows:
            w.writerow([
                r.family,
                r.schema_name,
                r.method,
                r.seed,
                r.rows_per_table,
                int(r.ok),
                r.error_type or "",
                r.elapsed_ms,
                r.inserts_executed,
                r.repair_iters,
                (r.error_msg or "").replace("\n", "\\n"),
            ])


# ----------------------------
# CLI
# ----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="runs_out", help="Output directory (dbs + metrics.csv)")
    p.add_argument("--family", type=str, required=True, choices=["depth", "fanout", "composite"])
    p.add_argument("--methods", type=str, default="M1,M2,M3,M4", help="Comma-separated: M1,M2,M3,M4")
    p.add_argument("--rows", type=int, default=200, help="Rows per table (or per base table)")
    p.add_argument("--runs", type=int, default=10, help="Number of trials per condition")
    p.add_argument("--seed", type=int, default=1234, help="Base random seed")

    # Depth family
    p.add_argument("--max_depth", type=int, default=6)

    # Fanout family
    p.add_argument("--fanouts", type=str, default="2,4,8,12")

    return p.parse_args()


def main() -> int:
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    out_dir = args.out_dir

    all_metrics: List[TrialMetrics] = []
    rng = random.Random(args.seed)

    if args.family == "depth":
        for d in range(1, args.max_depth + 1):
            schema = schema_family_depth(d)
            for method in methods:
                for run_idx in range(args.runs):
                    seed = rng.randint(1, 10_000_000)
                    print(f"[depth d={d}] {method} run {run_idx+1}/{args.runs} seed={seed}")
                    m = run_trial(out_dir, "depth", schema, method, args.rows, seed, run_idx)
                    all_metrics.append(m)

    elif args.family == "fanout":
        ks = [int(x.strip()) for x in args.fanouts.split(",") if x.strip()]
        for k in ks:
            schema = schema_family_fanout(k)
            for method in methods:
                for run_idx in range(args.runs):
                    seed = rng.randint(1, 10_000_000)
                    print(f"[fanout k={k}] {method} run {run_idx+1}/{args.runs} seed={seed}")
                    m = run_trial(out_dir, "fanout", schema, method, args.rows, seed, run_idx)
                    all_metrics.append(m)

    elif args.family == "composite":
        schema = schema_family_composite()
        for method in methods:
            for run_idx in range(args.runs):
                seed = rng.randint(1, 10_000_000)
                print(f"[composite] {method} run {run_idx+1}/{args.runs} seed={seed}")
                m = run_trial(out_dir, "composite", schema, method, args.rows, seed, run_idx)
                all_metrics.append(m)

    else:
        raise ValueError("Unknown family")

    metrics_path = os.path.join(out_dir, "metrics.csv")
    write_metrics_csv(metrics_path, all_metrics)
    print(f"\nWrote metrics: {metrics_path}")
    print("Note: implement call_llm(prompt) to actually run methods.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())