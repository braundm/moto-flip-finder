"""Stateless JSON commands shared by the Windows sidecar and CLI."""
import json
import os
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

from motoredge.sources import DEFECT, SOURCES, description, kas, scan_page, row


def connect(path=None):
    if path is None:
        path = Path(os.getenv("LOCALAPPDATA", Path.home())) / "MotorEdge" / "listings.sqlite3"
        path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS offers (
            url TEXT PRIMARY KEY, payload TEXT NOT NULL, seen TEXT NOT NULL,
            plan TEXT DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS prices (
            id INTEGER PRIMARY KEY, url TEXT, price REAL, observed TEXT
        );
        CREATE INDEX IF NOT EXISTS prices_url ON prices(url,id);
    """)
    return db


def remember(db, rows):
    stamp = datetime.now().isoformat(timespec="seconds")
    with db:
        for record in rows:
            key = record["url"]
            old = db.execute("SELECT payload FROM offers WHERE url=?", (key,)).fetchone()
            if old:
                previous = json.loads(old[0])
                for field in ("description", "estimate"):
                    if previous.get(field) and not record.get(field):
                        record[field] = previous[field]
            if record.get("description"):
                record["damaged"] |= bool(DEFECT.search(record["description"]))
            db.execute("""INSERT INTO offers(url,payload,seen) VALUES(?,?,?)
                ON CONFLICT(url) DO UPDATE SET payload=excluded.payload,seen=excluded.seen""",
                       (key, json.dumps(record, ensure_ascii=False), stamp))
            last = db.execute("SELECT price FROM prices WHERE url=? ORDER BY id DESC LIMIT 1", (key,)).fetchone()
            if not last or last[0] != record["price"]:
                db.execute("INSERT INTO prices(url,price,observed) VALUES(?,?,?)",
                           (key, record["price"], stamp))


def report(db):
    result = []
    for key, data, seen, plan in db.execute("SELECT * FROM offers ORDER BY seen DESC, rowid DESC"):
        prices = db.execute("SELECT price,observed FROM prices WHERE url=? ORDER BY id DESC LIMIT 12", (key,))
        result.append(dict(json.loads(data), seen=seen, plan=json.loads(plan), history=prices.fetchall()))
    return result


def import_predictions(content):
    data = json.loads(content)
    rows = []
    for item in data if isinstance(data, list) else data["predictions"]:
        listing = item.get("original_listing") or {}
        if listing.get("url") and item.get("listed_price_pln"):
            rows.append(row("Moto", listing["url"], listing.get("title") or "Motocykl",
                            item["listed_price_pln"], listing.get("location") or "",
                            listing.get("description") or "", estimate=item.get("predicted_price_pln")))
    if not rows:
        raise ValueError("Brak wyników w pliku predykcji")
    return rows


def command(db, req):
    action = req["action"]
    message = ""
    scanned = None
    next_page = None
    if action == "save":
        with db:
            db.execute("UPDATE offers SET plan=? WHERE url=?", (json.dumps(req["plan"]), req["url"]))
        return {"saved": True}
    if action == "scan":
        source = req["source"]
        url = req.get("url") or SOURCES[source]
        data = {}
        all_pages = req.get("pages") == "all"
        limit = 50 if all_pages else min(5, max(1, int(req.get("pages", 1))))
        warning = ""
        completed = 0
        first = max(1, int(req.get("start_page", 1)))
        last = first + limit - 1
        for page in range(first, last + 1):
            if page > 1:
                time.sleep(1.5)
            try:
                batch, more = scan_page(source, url, page)
            except (OSError, ValueError) as exc:
                if not completed:
                    raise
                warning = f" Wyniki częściowe: strona {page} niedostępna ({exc})."
                break
            before = len(data)
            data.update((r["url"], r) for r in batch)
            completed += 1
            if not more:
                break
            if len(data) == before:
                warning = " Wyniki częściowe: portal powtórzył stronę."
                break
            if page == last:
                next_page = page + 1
                warning = " Portal ma więcej stron."
        remember(db, data.values())
        scanned = list(data)
        message = f"Pobrano {len(data)} ofert z {completed} str." + warning
    elif action == "description":
        key = req["url"]
        record = json.loads(db.execute("SELECT payload FROM offers WHERE url=?", (key,)).fetchone()[0])
        record["description"] = description(key)
        record["damaged"] = bool(DEFECT.search(record["detail"]))
        remember(db, [record])
        message = "Pobrano opis sprzedawcy"
    elif action == "kas":
        remember(db, [kas(req["url"].strip(), req["text"])])
        message = "Dodano ogłoszenie KAS"
    elif action == "predictions":
        remember(db, import_predictions(req["text"]))
        message = "Wczytano wyceny motocykli"
    elif action != "list":
        raise ValueError("Nieznana komenda")
    return {"rows": report(db), "sources": SOURCES, "message": message, "scanned": scanned, "next_page": next_page}


def main():
    try:
        db = connect()
        response = command(db, json.load(sys.stdin.buffer))
    except Exception as exc:
        response = {"error": str(exc)}
    sys.stdout.buffer.write(json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8"))


if __name__ == "__main__":
    main()
