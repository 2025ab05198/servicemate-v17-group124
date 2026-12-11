"""SQLite database layer and synthetic seed data for Library Services (V17)."""
from __future__ import annotations

import sqlite3
from pathlib import Path


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS members (
    member_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    tier TEXT NOT NULL,
    unpaid_fines_inr REAL NOT NULL DEFAULT 0.0,
    max_reservations INTEGER NOT NULL DEFAULT 3
);

CREATE TABLE IF NOT EXISTS books (
    book_id TEXT PRIMARY KEY,
    isbn TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    genre TEXT NOT NULL,
    branch TEXT NOT NULL,
    total_copies INTEGER NOT NULL,
    available_copies INTEGER NOT NULL,
    is_reference_only INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS reservations (
    reservation_id TEXT PRIMARY KEY,
    member_id TEXT NOT NULL,
    book_id TEXT NOT NULL,
    status TEXT NOT NULL,
    reserved_on TEXT NOT NULL,
    pickup_by TEXT NOT NULL,
    FOREIGN KEY (member_id) REFERENCES members(member_id),
    FOREIGN KEY (book_id) REFERENCES books(book_id)
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    idempotency_key TEXT PRIMARY KEY,
    member_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_state (
    session_id TEXT PRIMARY KEY,
    member_id TEXT NOT NULL,
    session_date TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS semantic_memory (
    member_id TEXT NOT NULL,
    fact_key TEXT NOT NULL,
    fact_value TEXT NOT NULL,
    consented INTEGER NOT NULL DEFAULT 1,
    updated_on TEXT NOT NULL,
    PRIMARY KEY (member_id, fact_key)
);

CREATE TABLE IF NOT EXISTS episodic_memory (
    episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
    member_id TEXT NOT NULL,
    event_date TEXT NOT NULL,
    event_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    keywords TEXT NOT NULL
);
"""


def get_connection(db_path: str | Path = "data/library.db") -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_and_seed_db(db_path: str | Path = "data/library.db", reset: bool = True) -> None:
    path = Path(db_path)
    if reset and path.exists():
        path.unlink()
    conn = get_connection(path)
    conn.executescript(SCHEMA_SQL)

    # Synthetic patrons (zero real personal data)
    members = [
        ("MEM101", "Aarav Verma", "Student", 40.0, 3),
        ("MEM102", "Meera Nair", "Faculty", 0.0, 5),
        ("MEM103", "Rohan Deshmukh", "Student", 280.0, 3),  # Exceeds Rs 200 fine block
        ("MEM104", "Kavya Sundaram", "Student", 0.0, 3),    # Will hold 3 active reservations
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO members VALUES (?, ?, ?, ?, ?)", members
    )

    books = [
        ("BK001", "9780132350884", "Clean Code", "Robert C. Martin", "Software Engineering", "Central Library", 4, 2, 0),
        ("BK002", "9780262033848", "Introduction to Algorithms", "Thomas H. Cormen", "Computer Science", "Central Library", 3, 1, 0),
        ("BK003", "9781492040347", "Designing Data-Intensive Applications", "Martin Kleppmann", "Distributed Systems", "Central Library", 2, 0, 0),
        ("BK004", "9780131103627", "The C Programming Language", "Brian Kernighan", "Programming", "South Wing", 5, 3, 0),
        ("BK005", "9780262046305", "Deep Learning", "Ian Goodfellow", "AI & ML", "Central Library", 3, 2, 0),
        ("BK006", "9780134685991", "Effective Java", "Joshua Bloch", "Programming", "South Wing", 2, 1, 0),
        ("BK007", "9780199535569", "Oxford Handbook of AI Ethics", "Markus Dubber", "Reference", "Central Library", 1, 1, 1),  # Reference-only
        ("BK008", "9781098150754", "AI Engineering", "Chip Huyen", "AI & ML", "Central Library", 4, 3, 0),
        ("BK009", "9780321125217", "Domain-Driven Design", "Eric Evans", "Software Engineering", "North Annex", 2, 2, 0),
        ("BK010", "9780201633610", "Design Patterns", "Erich Gamma", "Software Engineering", "South Wing", 3, 2, 0),
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO books VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", books
    )

    reservations = [
        ("RES1001", "MEM101", "BK002", "ACTIVE", "2026-11-10", "2026-11-17"),
        ("RES1002", "MEM102", "BK006", "ACTIVE", "2026-11-12", "2026-11-19"),
        ("RES1003", "MEM104", "BK001", "ACTIVE", "2026-11-11", "2026-11-18"),
        ("RES1004", "MEM104", "BK004", "ACTIVE", "2026-11-11", "2026-11-18"),
        ("RES1005", "MEM104", "BK005", "ACTIVE", "2026-11-12", "2026-11-19"),
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO reservations VALUES (?, ?, ?, ?, ?, ?)", reservations
    )

    conn.commit()
    conn.close()
