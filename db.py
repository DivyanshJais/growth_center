"""
db.py — everything about STORING data.

Idea in one line:
    Excel file  --->  clean it (remove duplicate rows)  --->  save into a SQLite file (growth.db)

Why SQLite?  It is just one file on disk, needs no server, and every change
(edited spend, a new task, a paused campaign) is saved permanently.
The dashboard and the chatbot both read from this same file, so they always agree.
"""

import sqlite3
from datetime import datetime
import pandas as pd

DB_PATH = "growth.db"
ORIGINAL_EXCEL = "data/Attendee_Dataset.xlsx"

# Excel sheet name  ->  (table name in SQLite, the column that uniquely identifies a row)
SHEETS = {
    "Event":                   ("event", None),
    "Targets":                 ("targets", "target_version"),
    "Campaigns":               ("campaigns", "campaign_id"),
    "Daily Marketing":         ("daily_marketing", "activity_id"),
    "People":                  ("people", "person_id"),
    "Interest and Engagement": ("interactions", "interaction_id"),
    "Registrations":           ("registrations", "registration_id"),
    "Registration History":    ("registration_history", "history_id"),
    "Check-ins":               ("checkins", "event_id"),
}

# Next-edition budget plan used on the "Decisions" tab (same numbers as slide 2, base case).
DEFAULT_PLAN_BUDGET = {
    "Campus Ambassadors": 55000, "College Partnerships": 60000, "Community Groups": 20000,
    "Creator Partners": 20000, "Organic Search": 20000, "Paid Social": 50000,
    "Student Referrals": 45000,
}


def connect():
    return sqlite3.connect(DB_PATH)


def _to_text(value):
    """Store dates as plain text like '2025-04-12 10:00:00' so SQLite and pandas agree."""
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return value


def load_excel(path_or_file):
    """Read every sheet, drop exact duplicate IDs (import retries), write to SQLite.
    Our own tables (plan, tasks) are kept, so a data refresh never deletes your tasks."""
    excel = pd.ExcelFile(path_or_file)
    report = {}
    with connect() as con:
        for sheet, (table, id_col) in SHEETS.items():
            if sheet not in excel.sheet_names:
                report[table] = "missing sheet"
                continue
            df = excel.parse(sheet)
            before = len(df)
            if id_col and id_col in df.columns:
                df = df.drop_duplicates(subset=id_col)          # the dataset's dedup rule
            df = df.apply(lambda col: col.map(_to_text))
            df.to_sql(table, con, if_exists="replace", index=False)
            report[table] = f"{len(df)} rows ({before - len(df)} duplicates removed)"
    create_app_tables()
    return report


def create_app_tables():
    """Tables that belong to OUR app (not the source data)."""
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS campaign_plan (
            campaign_name TEXT PRIMARY KEY,
            status TEXT DEFAULT 'active',          -- active / paused / stopped
            planned_budget_inr REAL DEFAULT 0,      -- next-edition budget for this campaign
            notes TEXT DEFAULT '')""")
        con.execute("""CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT, campaign_name TEXT, owner TEXT, due_date TEXT,
            status TEXT DEFAULT 'todo',             -- todo / doing / done
            created_by TEXT DEFAULT 'user', created_at TEXT)""")
        # every campaign in the source data gets one plan row (new campaigns too)
        names = [r[0] for r in con.execute("SELECT campaign_name FROM campaigns")]
        for name in names:
            con.execute("INSERT OR IGNORE INTO campaign_plan (campaign_name, planned_budget_inr) VALUES (?, ?)",
                        (name, DEFAULT_PLAN_BUDGET.get(name, 0)))


def ensure_database():
    """First run: build growth.db from the original Excel file."""
    with connect() as con:
        has = con.execute("SELECT name FROM sqlite_master WHERE name='people'").fetchone()
    if not has:
        load_excel(ORIGINAL_EXCEL)
    create_app_tables()


def reset_to_original():
    """Reload the original dataset AND clear plan + tasks."""
    with connect() as con:
        con.execute("DROP TABLE IF EXISTS campaign_plan")
        con.execute("DROP TABLE IF EXISTS tasks")
    return load_excel(ORIGINAL_EXCEL)


# ---------- small read/write helpers used by the app and the chatbot ----------

def read_table(table):
    with connect() as con:
        return pd.read_sql(f"SELECT * FROM {table}", con)


def replace_table(table, df):
    """Save an edited SOURCE table back (e.g. daily_marketing edited in the app)."""
    with connect() as con:
        df.to_sql(table, con, if_exists="replace", index=False)


def save_app_table(table, df):
    """Save an edited APP table (tasks / campaign_plan) but keep its structure
    (so task ids keep auto-numbering): delete all rows, then insert the edited ones."""
    df = df.dropna(how="all")
    with connect() as con:
        con.execute(f"DELETE FROM {table}")
        df.to_sql(table, con, if_exists="append", index=False)


def add_task(title, campaign_name, owner, due_date, created_by="user"):
    with connect() as con:
        con.execute("INSERT INTO tasks (title, campaign_name, owner, due_date, status, created_by, created_at) "
                    "VALUES (?, ?, ?, ?, 'todo', ?, ?)",
                    (title, campaign_name, owner, str(due_date), created_by,
                     datetime.now().strftime("%Y-%m-%d %H:%M")))


def update_plan(campaign_name, planned_budget_inr=None, status=None):
    with connect() as con:
        if planned_budget_inr is not None:
            con.execute("UPDATE campaign_plan SET planned_budget_inr=? WHERE campaign_name=?",
                        (float(planned_budget_inr), campaign_name))
        if status is not None:
            con.execute("UPDATE campaign_plan SET status=? WHERE campaign_name=?", (status, campaign_name))


def run_select(sql, limit=200):
    """Read-only SQL for the chatbot. Only SELECT/WITH queries are allowed."""
    clean = sql.strip().rstrip(";")
    first_word = clean.split()[0].lower() if clean else ""
    if first_word not in ("select", "with") or ";" in clean:
        raise ValueError("Only a single SELECT query is allowed.")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)   # read-only connection
    try:
        df = pd.read_sql(clean, con)
    finally:
        con.close()
    return df.head(limit)
