import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).parent / "evaluations.db"

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created TEXT, question TEXT, answer TEXT,
            relevance INTEGER, faithfulness INTEGER, risk TEXT
        )""")

def save_evaluation(question, answer, result):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO evaluations(created,question,answer,relevance,faithfulness,risk) VALUES(?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), question, answer,
             result["relevance"], result["faithfulness"], result["risk"])
        )

def get_history():
    with sqlite3.connect(DB_PATH) as con:
        return con.execute(
            "SELECT id,created,question,answer,relevance,faithfulness,risk FROM evaluations ORDER BY id DESC"
        ).fetchall()
