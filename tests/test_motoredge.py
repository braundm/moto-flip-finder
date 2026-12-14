import json
import pytest
from motoredge import engine, sources

URL = "https://elicytacje.mf.gov.pl/auction/announcements/2dd23fe2-8225-45b6-b130-598cb235f3c9"
TEXT = """Cena
10 000,00 zł
Data rozpoczęcia
18.12.2026, 10:00
Marka
BMW
Model
118
Rok produkcji
2012
Stan techniczny
używany
Miejscowość
KRAKÓW
Ulica
ROZRYWKA
Numer domu
45"""


def test_kas_distinguishes_offer_and_bid():
    r = sources.kas(URL, TEXT)
    assert r["kind"] == "Wolna ręka" and r["price"] == 10000 and not r["damaged"]
    assert r["location"] == "KRAKÓW ROZRYWKA 45"
    bid = sources.kas(URL, TEXT.replace("Cena", "Cena wywołania").replace("używany", "uszkodzony"))
    assert bid["kind"] == "Licytacja" and bid["damaged"]
    with pytest.raises(ValueError):
        sources.kas(URL, "Ogłoszenie zostało zarchiwizowane")


@pytest.mark.parametrize("bad", ["file:///etc/hosts", "https://www.olx.pl.example.com/",
                                  "https://localhost/", "https://www.olx.pl@localhost/"])
def test_disallowed_url(bad):
    with pytest.raises(ValueError):
        sources.verified(bad)


def test_prices_and_plan_persist(tmp_path):
    path = tmp_path / "test.sqlite3"
    db = engine.connect(path)
    item = sources.kas(URL, TEXT)
    engine.remember(db, [item, item])
    engine.command(db, dict(action="save", url=URL, plan={"star": True, "parts": 800}))
    engine.remember(db, [dict(item, price=8000)])
    db.close()
    r, = engine.report(engine.connect(path))
    assert r["plan"]["parts"] == 800
    assert [x[0] for x in r["history"]] == [8000, 10000]


def test_bailiff():
    h = """<a href="/licytacje/123/auto"><b>samochody osobowe</b><i>Opublikowano:</i>
    <i>10.12.2026</i><i>Honda</i><i>małopolskie</i><i>ul. Testowa Kraków</i>
    <i>Termin licytacji:</i><i>17.12.2026 10:00</i>
    <i>Cena wywołania</i><i>6982,50 zł</i><i>Suma oszacowania</i><i>9310 zł</i></a>"""
    r, = sources.bailiffs(h)
    assert r["price"] == 6982.5 and r["title"] == "Honda"


def test_otomoto_year_is_not_price():
    html = """<section><h2><a href="/osobowe/oferta/a">Toyota</a></h2>
      <p>Kraków (Małopolskie)</p>ad link 2009 12 500 zł</section>"""
    r, = sources.market(html, "OTOMOTO", sources.SOURCES["OTOMOTO"])
    assert r["price"] == 12500 and r["location"].startswith("Kraków")


def test_olx_and_description(monkeypatch):
    html = """<div data-testid="l-card"><a href="/d/oferta/auto?search_reason=1"><h4>IS</h4></a>
    <p data-testid="ad-price">7 800 zł</p><p data-testid="location-date">Kraków - dziś</p></div>"""
    monkeypatch.setattr(sources, "fetch", lambda _: html)
    db = engine.connect(":memory:")
    r, = engine.command(db, dict(action="scan", source="OLX"))["rows"]
    assert r["price"] == 7800 and r["url"].endswith("auto")
    monkeypatch.setattr(engine, "description", lambda _: "Do wymiany łącznik")
    r, = engine.command(db, dict(action="description", url=r["url"]))["rows"]
    assert r["damaged"]


def test_import_moto():
    data = [{"original_listing":{"url":"https://www.olx.pl/d/oferta/id","title":"Kawasaki"},
             "listed_price_pln":8400, "predicted_price_pln":9300}]
    item, = engine.import_predictions(json.dumps(data))
    assert item["estimate"] == 9300 and item["price"] == 8400
