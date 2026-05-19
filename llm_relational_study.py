#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests


# ============================================================
# Utilities
# ============================================================

INSERT_RE = re.compile(r"^\s*INSERT\s+INTO\s+", re.IGNORECASE)
INSERT_FULL_RE = re.compile(
    r"^\s*INSERT\s+INTO\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*VALUES\s*\((.*)\)\s*;\s*$",
    re.IGNORECASE | re.DOTALL,
)

BANNED_TOKENS = [
    "DUAL",
    "RAND(",
    "ORDER BY",
    "SELECT",
    "WITH ",
    "PRAGMA",
    "--",
    "/*",
    "BEGIN",
    "COMMIT",
    "UPDATE ",
    "DELETE ",
    "CREATE ",
    "DROP ",
    "ALTER ",
]

def now_ms() -> int:
    return int(time.time() * 1000)

def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)

def sqlite_connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, isolation_level=None)
    con.execute("PRAGMA foreign_keys = ON;")
    con.execute("PRAGMA journal_mode = WAL;")
    con.execute("PRAGMA synchronous = NORMAL;")
    return con


# ============================================================
# Schema families
# ============================================================

@dataclass(frozen=True)
class SchemaSpec:
    name: str
    ddl: str
    topo_order: List[str]
    tables: List[str]

def schema_family_depth(depth: int) -> SchemaSpec:
    assert depth >= 1
    ddls: List[str] = []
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
    assert fanout >= 2
    root = "T1"
    children = [f"T{i}" for i in range(2, fanout + 2)]

    ddls = [f"""
    CREATE TABLE {root}(
      id INTEGER PRIMARY KEY,
      payload INTEGER NOT NULL CHECK(payload BETWEEN 1 AND 1000000)
    );
    """]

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


# ============================================================
# LLM
# ============================================================

class LLMError(RuntimeError):
    pass

def current_llm_backend() -> str:
    return os.getenv("LLM_BACKEND", "ollama").strip().lower()

def current_llm_model() -> str:
    backend = current_llm_backend()
    if backend == "ollama":
        return os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip()
    if backend == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    return "unknown"
def call_llm(prompt: str) -> str:
    backend = os.getenv("LLM_BACKEND", "ollama").strip().lower()

    if backend == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        temperature = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
        num_ctx = os.getenv("OLLAMA_NUM_CTX")
        num_predict = os.getenv("OLLAMA_NUM_PREDICT")
        timeout_s = int(os.getenv("OLLAMA_TIMEOUT_S", "900"))

        url = f"{base}/api/generate"
        options: Dict[str, object] = {"temperature": temperature}
        if num_ctx:
            options["num_ctx"] = int(num_ctx)
        if num_predict:
            options["num_predict"] = int(num_predict)

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": options,
        }

        chunks: List[str] = []
        with requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json=payload,
            stream=True,
            timeout=timeout_s,
        ) as r:
            if r.status_code >= 400:
                raise LLMError(f"Ollama HTTP {r.status_code}: {r.text[:2000]}")
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "response" in obj:
                    chunks.append(obj["response"])
                if obj.get("done") is True:
                    break

        text = "".join(chunks)
        if not text.strip():
            raise LLMError("Ollama returned empty response.")
        return text

    if backend == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        temperature = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
        max_out = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "4096"))

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_out,
            },
        }

        rr = requests.post(url, headers={"Content-Type": "application/json"}, json=payload, timeout=180)
        if rr.status_code >= 400:
            raise LLMError(f"Gemini HTTP {rr.status_code}: {rr.text[:2000]}")
        data = rr.json()

        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except Exception:
            raise LLMError(f"Unexpected Gemini response: {json.dumps(data)[:1500]}")

        if not text.strip():
            raise LLMError("Gemini returned empty response.")
        return text

    raise LLMError(f"Unknown LLM_BACKEND={backend!r}")


# ============================================================
# SQL parsing + sanity
# ============================================================
def split_sql_statements(text: str) -> List[str]:
    """
    Split SQL text into semicolon-terminated statements, respecting
    single-quoted SQLite string literals and doubled single quotes.
    """
    stmts: List[str] = []
    cur: List[str] = []
    in_q = False
    i = 0

    while i < len(text):
        ch = text[i]
        cur.append(ch)

        if ch == "'":
            if in_q:
                # SQLite escapes quote as doubled single quote: ''
                if i + 1 < len(text) and text[i + 1] == "'":
                    cur.append(text[i + 1])
                    i += 1
                else:
                    in_q = False
            else:
                in_q = True

        elif ch == ";" and not in_q:
            stmt = "".join(cur).strip()
            if stmt:
                stmts.append(stmt)
            cur = []

        i += 1

    tail = "".join(cur).strip()
    if tail:
        stmts.append(tail)

    return stmts
def split_csv_top_level(s: str) -> List[str]:
    """
    Split a comma-separated SQL VALUES list at top level, respecting
    single-quoted SQLite string literals and doubled single quotes.
    """
    out: List[str] = []
    cur: List[str] = []
    in_q = False
    i = 0

    while i < len(s):
        ch = s[i]

        if ch == "'":
            cur.append(ch)
            if in_q:
                if i + 1 < len(s) and s[i + 1] == "'":
                    cur.append(s[i + 1])
                    i += 1
                else:
                    in_q = False
            else:
                in_q = True

        elif ch == "," and not in_q:
            out.append("".join(cur).strip())
            cur = []

        else:
            cur.append(ch)

        i += 1

    final = "".join(cur).strip()
    if final:
        out.append(final)

    return out

def parse_insert(stmt: str) -> Optional[Tuple[str, List[str], List[str]]]:
    m = INSERT_FULL_RE.match(stmt.strip())
    if not m:
        return None
    table = m.group(1)
    cols = [c.strip() for c in m.group(2).split(",") if c.strip()]
    vals = split_csv_top_level(m.group(3).strip())
    return table, cols, vals

def extract_insert_statements(text: str) -> List[str]:
    """
    Extract INSERT statements from model output while tolerating fenced code
    blocks and quoted semicolons inside string literals.
    """
    text = text.strip()

    # Remove a single outer fenced block if present.
    if text.startswith("```"):
        first_nl = text.find("\n")
        if first_nl != -1:
            text = text[first_nl + 1 :]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    stmts: List[str] = []
    for stmt in split_sql_statements(text):
        s = stmt.strip()
        if not s:
            continue
        if INSERT_RE.match(s):
            if not s.endswith(";"):
                s += ";"
            stmts.append(s)

    if stmts:
        return stmts

    # Fallback: line-oriented recovery for cases where the model emits
    # one INSERT per line without semicolons.
    for line in text.splitlines():
        s = line.strip()
        if s and INSERT_RE.match(s):
            if not s.endswith(";"):
                s += ";"
            stmts.append(s)

    return stmts

def require_explicit_columns(stmts: List[str]) -> Optional[str]:
    for s in stmts:
        parsed = parse_insert(s)
        if parsed is None:
            return "MALFORMED_INSERT"
        _table, cols, vals = parsed
        if not cols:
            return "MISSING_COLUMN_LIST"
        if len(cols) != len(vals):
            return "ARITY_MISMATCH"
    return None

def sanity_check_sql(raw_text: str, allowed_tables: List[str]) -> Optional[str]:
    """
    Perform lightweight safety checks on non-literal SQL text.
    Ignores content inside single-quoted literals.
    """
    scrubbed: List[str] = []
    in_q = False
    i = 0

    while i < len(raw_text):
        ch = raw_text[i]
        if ch == "'":
            if in_q:
                if i + 1 < len(raw_text) and raw_text[i + 1] == "'":
                    i += 1
                else:
                    in_q = False
            else:
                in_q = True
            scrubbed.append(" ")
        else:
            scrubbed.append(" " if in_q else ch)
        i += 1

    scrubbed_text = "".join(scrubbed)
    upper = scrubbed_text.upper()

    for tok in BANNED_TOKENS:
        if tok in upper:
            return f"BANNED_TOKEN:{tok}"

    for m in re.finditer(
        r"INSERT\s+INTO\s+([A-Za-z_][A-Za-z0-9_]*)",
        scrubbed_text,
        flags=re.IGNORECASE,
    ):
        t = m.group(1)
        if t not in allowed_tables:
            return f"UNKNOWN_TABLE:{t}"

    return None
# ============================================================
# DB helpers
# ============================================================

@dataclass
class ExecResult:
    ok: bool
    error: Optional[str]
    inserted_statements: int
    elapsed_ms: int



def create_schema(con: sqlite3.Connection, schema: SchemaSpec) -> None:
    cur = con.cursor()
    for t in reversed(schema.tables):
        cur.execute(f"DROP TABLE IF EXISTS {t};")
    cur.executescript(schema.ddl)

def table_columns(con: sqlite3.Connection, table: str) -> List[str]:
    info = con.execute(f"PRAGMA table_info({table});").fetchall()
    return [r[1] for r in info]

def table_notnull_columns(con: sqlite3.Connection, table: str) -> List[str]:
    info = con.execute(f"PRAGMA table_info({table});").fetchall()
    return [r[1] for r in info if r[3] == 1]

def table_spec(con: sqlite3.Connection, table: str) -> str:
    cols = table_columns(con, table)
    notnull = table_notnull_columns(con, table)
    return (
        f"TABLE: {table}\n"
        f"COLUMNS: {', '.join(cols)}\n"
        f"NOT NULL: {', '.join(notnull) if notnull else '(none)'}\n"
        f"TEMPLATE: INSERT INTO {table}({', '.join(cols)}) VALUES (...);\n"
    )

def build_id_catalog(con: sqlite3.Connection, schema: SchemaSpec, max_ids_preview: int = 30) -> str:
    lines: List[str] = []
    cur = con.cursor()

    for t in schema.tables:
        info = cur.execute(f"PRAGMA table_info({t});").fetchall()
        pk_cols = [r[1] for r in info if r[5] > 0]
        if len(pk_cols) == 1:
            pk = pk_cols[0]
            rows = cur.execute(f"SELECT {pk} FROM {t} ORDER BY {pk} LIMIT {max_ids_preview};").fetchall()
            ids = [str(r[0]) for r in rows]
            total = cur.execute(f"SELECT COUNT(*) FROM {t};").fetchone()[0]
            if total > max_ids_preview:
                lines.append(f"{t}.{pk}: first {max_ids_preview} IDs [{', '.join(ids)}], total={total}")
            else:
                lines.append(f"{t}.{pk}: IDs [{', '.join(ids)}]")
        else:
            lines.append(f"{t}: composite/no single PK")

    return "\n".join(lines)


# ============================================================
# Canonicalizer
# ============================================================
def try_parse_insert_loose(stmt: str) -> Optional[Tuple[str, List[str], List[str]]]:
    """
    Looser parser than parse_insert():
    - tolerates missing trailing semicolon
    - tolerates extra whitespace
    - still requires explicit column list
    """
    s = stmt.strip()
    if not s.endswith(";"):
        s = s + ";"
    return parse_insert(s)


def infer_missing_columns_for_depth(table: str, cols: List[str]) -> List[str]:
    """
    For depth family tables:
      T1 => [id, payload]
      T2+ => [id, payload, prev_id]
    If the model omitted trailing columns, infer them.
    """
    if table == "T1":
        target = ["id", "payload"]
    else:
        target = ["id", "payload", "prev_id"]

    # Keep existing prefix if valid; append missing suffix columns.
    repaired = cols[:]
    for c in target:
        if c not in repaired:
            repaired.append(c)
    return repaired


def normalize_insert_prefix(stmt: str) -> str:
    """
    Very light cleanup for common formatting junk.
    """
    s = stmt.strip()
    s = re.sub(r"\s+", " ", s)
    if not s.endswith(";"):
        s += ";"
    return s


def try_autorepair_insert(stmt: str, schema: SchemaSpec, row_idx_hint: int) -> Optional[str]:
    """
    Attempts trivial repair for malformed depth-family INSERTs.

    Supported cases:
    - missing trailing semicolon
    - explicit columns present, but wrong number of VALUES
      e.g. INSERT INTO T2(id,payload,prev_id) VALUES (1,1);
    - missing trailing columns for depth tables
      e.g. INSERT INTO T2(id,payload) VALUES (1,1);
    - NULL / missing prev_id gets replaced deterministically
    - malformed VALUES count gets rebuilt from deterministic mapping

    Returns a repaired INSERT or None if unrecoverable.
    """
    if not schema.name.startswith("depth_"):
        return None

    s = normalize_insert_prefix(stmt)

    # First try the strict parser.
    parsed = try_parse_insert_loose(s)
    if parsed is not None:
        table, cols, vals = parsed
        if table not in schema.tables:
            return None

        cols = infer_missing_columns_for_depth(table, cols)

        # Rebuild deterministic values in exact column order.
        fixed_vals = []
        for c in cols:
            lc = c.lower()
            if lc == "id":
                fixed_vals.append(str(row_idx_hint))
            elif lc == "payload":
                fixed_vals.append(str(row_idx_hint))
            elif lc == "prev_id":
                fixed_vals.append(str(row_idx_hint))
            else:
                fixed_vals.append(str(row_idx_hint))

        return f"INSERT INTO {table}({', '.join(cols)}) VALUES ({', '.join(fixed_vals)});"

    # Loose fallback: regex for INSERT INTO table(cols) VALUES(vals)
    m = re.match(
        r"^\s*INSERT\s+INTO\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*VALUES\s*\((.*)\)\s*;?\s*$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return None

    table = m.group(1)
    if table not in schema.tables:
        return None

    raw_cols = [c.strip() for c in m.group(2).split(",") if c.strip()]
    cols = infer_missing_columns_for_depth(table, raw_cols)

    fixed_vals = []
    for c in cols:
        lc = c.lower()
        if lc == "id":
            fixed_vals.append(str(row_idx_hint))
        elif lc == "payload":
            fixed_vals.append(str(row_idx_hint))
        elif lc == "prev_id":
            fixed_vals.append(str(row_idx_hint))
        else:
            fixed_vals.append(str(row_idx_hint))

    return f"INSERT INTO {table}({', '.join(cols)}) VALUES ({', '.join(fixed_vals)});"
def canonicalize_depth_inserts(stmts: List[str], schema: SchemaSpec, rows: int) -> List[str]:
    """
    For depth_* schemas:
    - parse strict INSERTs when possible
    - if parse_insert fails, try trivial auto-repair
    - rebuild deterministic values:
        id=i, payload=i, prev_id=i
    """
    if not schema.name.startswith("depth_"):
        return stmts

    counters: Dict[str, int] = {t: 0 for t in schema.tables}
    out: List[str] = []

    for s in stmts:
        parsed = parse_insert(s)

        if parsed is None:
            # Try auto-repair trivial malformed cases.
            # Need a table guess to increment the right counter.
            m = re.search(r"INSERT\s+INTO\s+([A-Za-z_][A-Za-z0-9_]*)", s, flags=re.IGNORECASE)
            if not m:
                continue
            table_guess = m.group(1)
            if table_guess not in schema.tables:
                continue

            counters[table_guess] += 1
            i = counters[table_guess]
            if i > rows:
                continue

            repaired = try_autorepair_insert(s, schema, i)
            if repaired is None:
                continue

            reparsed = parse_insert(repaired)
            if reparsed is None:
                continue

            out.append(repaired)
            continue

        table, cols, _vals = parsed
        if table not in schema.tables:
            continue

        counters[table] += 1
        i = counters[table]
        if i > rows:
            continue

        cols = infer_missing_columns_for_depth(table, cols)

        fixed_vals: List[str] = []
        for c in cols:
            lc = c.lower()
            if lc == "id":
                fixed_vals.append(str(i))
            elif lc == "payload":
                fixed_vals.append(str(i))
            elif lc == "prev_id":
                fixed_vals.append(str(i))
            else:
                fixed_vals.append(str(i))

        out.append(f"INSERT INTO {table}({', '.join(cols)}) VALUES ({', '.join(fixed_vals)});")

    return out

def canonicalize_depth_inserts_with_stats(
    stmts: List[str], schema: SchemaSpec, rows: int
) -> Tuple[List[str], int, int]:
    """
    Returns:
      rewritten_stmts,
      parsed_count,
      autorepaired_count
    """
    if not schema.name.startswith("depth_"):
        parsed_count = sum(1 for s in stmts if parse_insert(s) is not None)
        return stmts, parsed_count, 0

    use_autorepair = os.getenv("USE_AUTOREPAIR", "1") == "1"

    counters: Dict[str, int] = {t: 0 for t in schema.tables}
    out: List[str] = []
    parsed_count = 0
    autorepaired_count = 0

    for s in stmts:
        parsed = parse_insert(s)

        if parsed is None:
            if not use_autorepair:
                continue

            m = re.search(r"INSERT\s+INTO\s+([A-Za-z_][A-Za-z0-9_]*)", s, flags=re.IGNORECASE)
            if not m:
                continue
            table_guess = m.group(1)
            if table_guess not in schema.tables:
                continue

            counters[table_guess] += 1
            i = counters[table_guess]
            if i > rows:
                continue

            repaired = try_autorepair_insert(s, schema, i)
            if repaired is None:
                continue

            reparsed = parse_insert(repaired)
            if reparsed is None:
                continue

            autorepaired_count += 1
            out.append(repaired)
            continue

        parsed_count += 1
        table, cols, _vals = parsed
        if table not in schema.tables:
            continue

        counters[table] += 1
        i = counters[table]
        if i > rows:
            continue

        cols = infer_missing_columns_for_depth(table, cols)

        fixed_vals = []
        for c in cols:
            lc = c.lower()
            if lc == "id":
                fixed_vals.append(str(i))
            elif lc == "payload":
                fixed_vals.append(str(i))
            elif lc == "prev_id":
                fixed_vals.append(str(i))
            else:
                fixed_vals.append(str(i))

        out.append(f"INSERT INTO {table}({', '.join(cols)}) VALUES ({', '.join(fixed_vals)});")

    return out, parsed_count, autorepaired_count

def maybe_debug_dump_rewritten(stmts: List[str], schema: SchemaSpec) -> None:
    if os.getenv("DEBUG_CANONICALIZER", "0") != "1":
        return
    print(f"\n[DEBUG] schema={schema.name} rewritten statements preview:")
    for s in stmts[:5]:
        print(s)
    print()


# ============================================================
# Prompting
# ============================================================

def strict_rules_block(schema: SchemaSpec) -> str:
    return f"""
STRICT OUTPUT RULES:
- Output ONLY SQLite INSERT statements.
- One row per INSERT statement.
- Every INSERT MUST specify explicit column names.
- End every statement with a semicolon.
- Use ONLY these tables: {", ".join(schema.tables)}.
- Do NOT output markdown, comments, code fences, explanations, SELECT, ORDER BY, WITH, PRAGMA, BEGIN, COMMIT, UPDATE, DELETE, DUAL, or RAND().
""".strip()

def deterministic_mapping_block(rows: int) -> str:
    return f"""
DETERMINISTIC VALUE RULES:
For each row index i from 1..{rows}:
- id = i
- payload = i
- prev_id = i
- root_id = i
Do not omit any column.
""".strip()

def prompt_topo_for_table(schema: SchemaSpec, table: str, spec: str, rows: int, seed: int, id_catalog: Optional[str]) -> str:
    catalog = f"\nVALID ID CATALOG:\n{id_catalog}\n" if id_catalog else ""
    return f"""
You generate data for ONE TABLE ONLY: {table}

Random seed: {seed}

{strict_rules_block(schema)}

SCHEMA:
{schema.ddl}

{catalog}

TABLE SPEC:
{spec}

{deterministic_mapping_block(rows)}

TASK:
Generate exactly {rows} INSERT statements for table {table} only.
Use the table template exactly.
""".strip()

def prompt_one_shot(schema: SchemaSpec, all_specs: str, rows: int, seed: int) -> str:
    return f"""
You generate relational data for all tables.

Random seed: {seed}

{strict_rules_block(schema)}

SCHEMA:
{schema.ddl}

TABLE SPECS:
{all_specs}

{deterministic_mapping_block(rows)}

TASK:
Generate exactly {rows} INSERT statements per table.
""".strip()

def prompt_repair(schema: SchemaSpec, all_specs: str, failing_sql: str, db_error: str, rows: int, seed: int) -> str:
    return f"""
Repair the SQL INSERT statements.

Random seed: {seed}

{strict_rules_block(schema)}

SCHEMA:
{schema.ddl}

TABLE SPECS:
{all_specs}

{deterministic_mapping_block(rows)}

DB ERROR:
{db_error}

FAILING SQL:
{failing_sql}

TASK:
Output corrected INSERT statements only.
Keep the same target tables and exactly {rows} rows per table.
""".strip()


# ============================================================
# Error classification
# ============================================================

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
    if "values for" in e and "columns" in e:
        return "ARITY_MISMATCH"
    if "arity_mismatch" in e:
        return "ARITY_MISMATCH"
    if "no such table" in e:
        return "NO_SUCH_TABLE"
    if "no such function" in e:
        return "NO_SUCH_FUNCTION"
    return "OTHER"


# ============================================================
# Metrics
# ============================================================
@dataclass
class TrialMetrics:
    llm_backend: str
    llm_model: str
    family: str
    mode: str
    schema_name: str
    method: str
    seed: int
    rows_per_table: int
    ok: bool
    error_type: Optional[str]
    elapsed_ms: int
    inserts_executed: int
    repair_iters: int
    error_msg: Optional[str]
    raw_stmt_count: int = 0
    parsed_stmt_count: int = 0
    autorepaired_stmt_count: int = 0


# ============================================================
# Methods
# ============================================================

def count_inserts_per_table(stmts: List[str], schema: SchemaSpec) -> Dict[str, int]:
    counts: Dict[str, int] = {t: 0 for t in schema.tables}
    for s in stmts:
        parsed = parse_insert(s)
        if parsed is None:
            continue
        table, _cols, _vals = parsed
        if table in counts:
            counts[table] += 1
    return counts


def preprocess_sql(
    raw_out: str,
    schema: SchemaSpec,
    rows: int,
) -> Tuple[Optional[str], List[str], int, int, int]:
    """
    Preprocess model output into executable INSERT statements.

    Returns:
      error_code_or_none,
      normalized_insert_statements,
      raw_stmt_count,
      parsed_stmt_count,
      autorepaired_stmt_count
    """
    bad = sanity_check_sql(raw_out, schema.tables)
    if bad:
        return bad, [], 0, 0, 0

    stmts = extract_insert_statements(raw_out)
    if not stmts:
        return "NO_INSERTS_FOUND", [], 0, 0, 0

    raw_stmt_count = len(stmts)

    use_canonicalizer = os.getenv("USE_CANONICALIZER", "1") == "1"

    if use_canonicalizer:
        stmts, parsed_stmt_count, autorepaired_stmt_count = canonicalize_depth_inserts_with_stats(
            stmts, schema, rows
        )
    else:
        parsed_stmt_count = sum(1 for s in stmts if parse_insert(s) is not None)
        autorepaired_stmt_count = 0

    maybe_debug_dump_rewritten(stmts, schema)

    if not stmts:
        return (
            "NO_VALID_INSERTS_AFTER_CANONICALIZATION",
            [],
            raw_stmt_count,
            parsed_stmt_count,
            autorepaired_stmt_count,
        )

    # Enforce explicit column-list and arity validation after preprocessing.
    shape_err = require_explicit_columns(stmts)
    if shape_err:
        return (
            shape_err,
            [],
            raw_stmt_count,
            parsed_stmt_count,
            autorepaired_stmt_count,
        )

    return None, stmts, raw_stmt_count, parsed_stmt_count, autorepaired_stmt_count

def exec_inserts(con: sqlite3.Connection, insert_stmts: List[str]) -> ExecResult:
    start = now_ms()
    cur = con.cursor()
    inserted = 0

    try:
        cur.execute("BEGIN;")
        for s in insert_stmts:
            cur.execute(s)
            inserted += 1
        cur.execute("COMMIT;")
        return ExecResult(True, None, inserted, now_ms() - start)
    except Exception as e:
        try:
            cur.execute("ROLLBACK;")
        except Exception:
            pass
        return ExecResult(False, str(e), inserted, now_ms() - start)



def method_m3_topo_with_id_catalog(
    con: sqlite3.Connection, schema: SchemaSpec, rows: int, seed: int
) -> Tuple[bool, int, int, Optional[str], int, int, int, int]:
    total_inserts = 0
    total_ms = 0
    total_raw_stmt_count = 0
    total_parsed_stmt_count = 0
    total_autorepaired_stmt_count = 0

    for i, t in enumerate(schema.topo_order):
        spec = table_spec(con, t)
        catalog = build_id_catalog(con, schema) if i > 0 else None
        prompt = prompt_topo_for_table(schema, t, spec, rows, seed, catalog)
        out = call_llm(prompt)

        prep_err, stmts, raw_stmt_count, parsed_stmt_count, autorepaired_stmt_count = preprocess_sql(
            out, schema, rows
        )
        total_raw_stmt_count += raw_stmt_count
        total_parsed_stmt_count += parsed_stmt_count
        total_autorepaired_stmt_count += autorepaired_stmt_count

        if prep_err:
            return (
                False,
                total_inserts,
                total_ms,
                prep_err,
                0,
                total_raw_stmt_count,
                total_parsed_stmt_count,
                total_autorepaired_stmt_count,
            )

        if len(stmts) != rows:
            return (
                False,
                total_inserts,
                total_ms,
                f"WRONG_ROW_COUNT:{t}:expected={rows}:got={len(stmts)}",
                0,
                total_raw_stmt_count,
                total_parsed_stmt_count,
                total_autorepaired_stmt_count,
            )

        counts = count_inserts_per_table(stmts, schema)
        got_for_target = counts.get(t, 0)
        total_generated = sum(counts.values())

        if got_for_target != rows or total_generated != rows:
            return (
                False,
                total_inserts,
                total_ms,
                f"WRONG_ROW_COUNT:{t}:expected={rows}:got={got_for_target}",
                0,
                total_raw_stmt_count,
                total_parsed_stmt_count,
                total_autorepaired_stmt_count,
            )

        res = exec_inserts(con, stmts)
        total_ms += res.elapsed_ms
        total_inserts += res.inserted_statements

        if not res.ok:
            return (
                False,
                total_inserts,
                total_ms,
                res.error,
                0,
                total_raw_stmt_count,
                total_parsed_stmt_count,
                total_autorepaired_stmt_count,
            )

    return (
        True,
        total_inserts,
        total_ms,
        None,
        0,
        total_raw_stmt_count,
        total_parsed_stmt_count,
        total_autorepaired_stmt_count,
    )

def method_m4_repair_loop(
    con: sqlite3.Connection,
    schema: SchemaSpec,
    rows: int,
    seed: int,
    max_iters: int = 3,
) -> Tuple[bool, int, int, Optional[str], int, int, int, int]:
    """
    Returns:
      ok,
      inserts_executed,
      elapsed_ms,
      error_msg,
      repair_iters,
      raw_stmt_count,
      parsed_stmt_count,
      autorepaired_stmt_count
    """
    all_specs = "\n".join(table_spec(con, t) for t in schema.tables)
    prompt = prompt_one_shot(schema, all_specs, rows, seed)
    out = call_llm(prompt)

    total_raw_stmt_count = 0
    total_parsed_stmt_count = 0
    total_autorepaired_stmt_count = 0
    total_ms = 0

    expected_total = rows * len(schema.tables)

    prep_err, stmts, raw_stmt_count, parsed_stmt_count, autorepaired_stmt_count = preprocess_sql(out, schema, rows)
    total_raw_stmt_count += raw_stmt_count
    total_parsed_stmt_count += parsed_stmt_count
    total_autorepaired_stmt_count += autorepaired_stmt_count

    if prep_err:
        err = prep_err
        failing_sql = out
    elif len(stmts) != expected_total:
        err = f"WRONG_ROW_COUNT:ALL:expected={expected_total}:got={len(stmts)}"
        failing_sql = out
    else:
        res = exec_inserts(con, stmts)
        total_ms += res.elapsed_ms
        if res.ok:
            return (
                True,
                res.inserted_statements,
                total_ms,
                None,
                0,
                total_raw_stmt_count,
                total_parsed_stmt_count,
                total_autorepaired_stmt_count,
            )
        err = res.error or "unknown error"
        failing_sql = "\n".join(stmts)

    for it in range(1, max_iters + 1):
        create_schema(con, schema)
        rep_prompt = prompt_repair(schema, all_specs, failing_sql, err, rows, seed + it)
        rep_out = call_llm(rep_prompt)

        prep_err, rep_stmts, raw_stmt_count, parsed_stmt_count, autorepaired_stmt_count = preprocess_sql(rep_out, schema, rows)
        total_raw_stmt_count += raw_stmt_count
        total_parsed_stmt_count += parsed_stmt_count
        total_autorepaired_stmt_count += autorepaired_stmt_count

        if prep_err:
            err = prep_err
            failing_sql = rep_out
            continue

        if len(rep_stmts) != expected_total:
            err = f"WRONG_ROW_COUNT:ALL:expected={expected_total}:got={len(rep_stmts)}"
            failing_sql = rep_out
            continue

        rep_res = exec_inserts(con, rep_stmts)
        total_ms += rep_res.elapsed_ms
        if rep_res.ok:
            return (
                True,
                rep_res.inserted_statements,
                total_ms,
                None,
                it,
                total_raw_stmt_count,
                total_parsed_stmt_count,
                total_autorepaired_stmt_count,
            )

        err = rep_res.error or "unknown error"
        failing_sql = "\n".join(rep_stmts)

    return (
        False,
        0,
        total_ms,
        err,
        max_iters,
        total_raw_stmt_count,
        total_parsed_stmt_count,
        total_autorepaired_stmt_count,
    )
# ============================================================
# Trial runner
# ============================================================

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
    db_path = os.path.join(
        out_dir,
        f"{family}__{schema.name}__{method}__seed{seed}__run{run_idx}.sqlite",
    )
    if os.path.exists(db_path):
        os.remove(db_path)

    con = sqlite_connect(db_path)
    create_schema(con, schema)

    use_canon = os.getenv("USE_CANONICALIZER", "1") == "1"
    use_repair = os.getenv("USE_AUTOREPAIR", "1") == "1"

    if not use_canon:
        mode = "RAW"
    elif use_canon and not use_repair:
        mode = "CANON"
    else:
        mode = "CANON+REPAIR"

    ok = False
    inserts = 0
    elapsed = 0
    err: Optional[str] = None
    repair_iters = 0
    raw_stmt_count = 0
    parsed_stmt_count = 0
    autorepaired_stmt_count = 0

    try:
        if method == "M3":
            (
                ok,
                inserts,
                elapsed,
                err,
                repair_iters,
                raw_stmt_count,
                parsed_stmt_count,
                autorepaired_stmt_count,
            ) = method_m3_topo_with_id_catalog(con, schema, rows, seed)

        elif method == "M4":
            (
                ok,
                inserts,
                elapsed,
                err,
                repair_iters,
                raw_stmt_count,
                parsed_stmt_count,
                autorepaired_stmt_count,
            ) = method_m4_repair_loop(con, schema, rows, seed)

        else:
            raise ValueError(f"Unsupported method: {method}")
    finally:
        con.close()

    if err is None:
        error_type = None
    elif (
        err.startswith("BANNED_TOKEN:")
        or err.startswith("UNKNOWN_TABLE:")
        or err.startswith("WRONG_ROW_COUNT:")
        or err in {
            "MALFORMED_INSERT",
            "NO_INSERTS_FOUND",
            "NO_VALID_INSERTS_AFTER_CANONICALIZATION",
            "MISSING_COLUMN_LIST",
            "ARITY_MISMATCH",
        }
    ):
        error_type = "FORMAT"
    else:
        error_type = classify_sqlite_error(err)

    return TrialMetrics(
        llm_backend=current_llm_backend(),
        llm_model=current_llm_model(),
        family=family,
        mode=mode,
        schema_name=schema.name,
        method=method,
        seed=seed,
        rows_per_table=rows,
        ok=ok,
        error_type=error_type,
        elapsed_ms=elapsed,
        inserts_executed=inserts,
        repair_iters=repair_iters,
        error_msg=err,
        raw_stmt_count=raw_stmt_count,
        parsed_stmt_count=parsed_stmt_count,
        autorepaired_stmt_count=autorepaired_stmt_count,
    )
# ============================================================
# CSV output
# ============================================================

def write_metrics_csv(path: str, rows: List[TrialMetrics]) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "llm_backend",
            "llm_model",
            "family",
            "mode",
            "schema_name",
            "method",
            "seed",
            "rows_per_table",
            "ok",
            "error_type",
            "elapsed_ms",
            "inserts_executed",
            "repair_iters",
            "raw_stmt_count",
            "parsed_stmt_count",
            "autorepaired_stmt_count",
            "error_msg",
        ])
        for r in rows:
            w.writerow([
                r.llm_backend,
                r.llm_model,
                r.family,
                r.mode,
                r.schema_name,
                r.method,
                r.seed,
                r.rows_per_table,
                int(r.ok),
                r.error_type or "",
                r.elapsed_ms,
                r.inserts_executed,
                r.repair_iters,
                r.raw_stmt_count,
                r.parsed_stmt_count,
                r.autorepaired_stmt_count,
                (r.error_msg or "").replace("\n", "\\n"),
            ])
# ============================================================
# Main
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="runs_out_1")
    p.add_argument("--family", type=str, required=True, choices=["depth", "fanout", "composite"])
    p.add_argument("--methods", type=str, default="M3")
    p.add_argument("--rows", type=int, default=100)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max_depth", type=int, default=6)
    p.add_argument("--fanouts", type=str, default="2,4,8,12")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    rng = random.Random(args.seed)
    all_metrics: List[TrialMetrics] = []

    use_canon = os.getenv("USE_CANONICALIZER", "1") == "1"
    use_repair = os.getenv("USE_AUTOREPAIR", "1") == "1"

    if not use_canon:
        mode = "RAW"
    elif use_canon and not use_repair:
        mode = "CANON"
    else:
        mode = "CANON+REPAIR"

    ensure_dir(args.out_dir)

    if args.family == "depth":
        for d in range(1, args.max_depth + 1):
            schema = schema_family_depth(d)
            for method in methods:
                for run_idx in range(args.runs):
                    seed = rng.randint(1, 10_000_000)
                    print(f"[depth d={d}] mode={mode} {method} run {run_idx + 1}/{args.runs} seed={seed}")
                    metric = run_trial(
                        out_dir=args.out_dir,
                        family="depth",
                        schema=schema,
                        method=method,
                        rows=args.rows,
                        seed=seed,
                        run_idx=run_idx,
                    )
                    all_metrics.append(metric)

    elif args.family == "fanout":
        ks = [int(x.strip()) for x in args.fanouts.split(",") if x.strip()]
        for k in ks:
            schema = schema_family_fanout(k)
            for method in methods:
                for run_idx in range(args.runs):
                    seed = rng.randint(1, 10_000_000)
                    print(f"[fanout k={k}] mode={mode} {method} run {run_idx + 1}/{args.runs} seed={seed}")
                    metric = run_trial(
                        out_dir=args.out_dir,
                        family="fanout",
                        schema=schema,
                        method=method,
                        rows=args.rows,
                        seed=seed,
                        run_idx=run_idx,
                    )
                    all_metrics.append(metric)

    elif args.family == "composite":
        schema = schema_family_composite()
        for method in methods:
            for run_idx in range(args.runs):
                seed = rng.randint(1, 10_000_000)
                print(f"[composite] mode={mode} {method} run {run_idx + 1}/{args.runs} seed={seed}")
                metric = run_trial(
                    out_dir=args.out_dir,
                    family="composite",
                    schema=schema,
                    method=method,
                    rows=args.rows,
                    seed=seed,
                    run_idx=run_idx,
                )
                all_metrics.append(metric)

    else:
        raise ValueError(f"Unsupported family: {args.family}")

    metrics_path = os.path.join(
        args.out_dir,
        f"metrics_{args.family}_{args.rows}_{mode}.csv",
    )
    write_metrics_csv(metrics_path, all_metrics)
    print(f"\nWrote metrics: {metrics_path}")

    total = len(all_metrics)
    successes = sum(1 for m in all_metrics if m.ok)
    failures = total - successes
    print(f"Completed {total} trials: {successes} success, {failures} failure.")

    if failures > 0:
        failure_counts: Dict[str, int] = {}
        for m in all_metrics:
            if not m.ok:
                key = m.error_type or "UNKNOWN"
                failure_counts[key] = failure_counts.get(key, 0) + 1

        print("Failure breakdown:")
        for k, v in sorted(failure_counts.items(), key=lambda x: (-x[1], x[0])):
            print(f"  {k}: {v}")

    return 0
if __name__ == "__main__":
    raise SystemExit(main())