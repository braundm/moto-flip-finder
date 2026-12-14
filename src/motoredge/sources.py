"""Adapters for public listing cards. No private APIs, cookies or logins."""
import re
from urllib.parse import urljoin, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request

from bs4 import BeautifulSoup
from moto_flip_finder.sources.olx.import_search import build_search_page_url

SOURCES = {
    "OLX": "https://www.olx.pl/motoryzacja/samochody/krakow/",
    "Moto": "https://www.olx.pl/motoryzacja/motocykle-skutery/krakow/",
    "OTOMOTO": "https://www.otomoto.pl/osobowe/krakow",
    "KRK": "https://licytacje.komornik.pl/wyszukiwarka-licytacji?mainCategory=MOVABLE&province=ma%C5%82opolskie",
    "KAS": "https://elicytacje.mf.gov.pl/auction/",
}
HOSTS = {urlsplit(u).hostname for u in SOURCES.values()}
DEFECT = re.compile(r"\b(?:uszkodzon\w*|awaria|usterk\w*|do (?:naprawy|remontu|wymiany)|nie odpala|check engine|nie można uruchomić|szarpie|korozja|wypadanie zapłonu)\b", re.I)


def verified(url):
    u = urlsplit(url)
    if u.scheme != 'https' or u.netloc not in HOSTS or "\\" in url:
        raise ValueError("Niedozwolony adres źródła")
    return url


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, verified(newurl))


def fetch(url):
    req = Request(verified(url), headers={"User-Agent": "MotorEdge/1.1", "Accept-Language": "pl"})
    with build_opener(Redirect).open(req, timeout=18) as response:
        body = response.read(12_000_001)
    if len(body) > 12_000_000:
        raise ValueError("Odpowiedź przekracza 12 MB")
    return body.decode("utf-8", "replace")


def clean(value):
    return " ".join(value.split())


def amount(value):
    result = re.search(r"(\d[\d ]*(?:,\d{2})?)\s*(?:zł|PLN)", clean(value), re.I)
    return float(result[1].replace(" ", "").replace(",", ".")) if result else None


def description(url):
    if "/oferta/" not in url or urlsplit(url).netloc not in {"www.olx.pl", "www.otomoto.pl"}:
        raise ValueError("Oczekiwano strony oferty OLX lub OTOMOTO")
    soup = BeautifulSoup(fetch(url), "html.parser")
    node = soup.select_one('[data-testid="description-box-content"], [data-testid="content-description-section"]')
    if not node:
        raise ValueError("Opis niedostępny. Sprawdź aktualność ogłoszenia.")
    return clean(node.get_text(" ", strip=True))[:9000]


def row(source, url, title, price, location, detail, **extra):
    if not price or not title:
        raise ValueError("Brak ceny lub nazwy")
    info = clean(title + " " + detail)
    return dict(source=source, url=verified(url.split("?")[0]), title=clean(title),
                price=price, location=clean(location), detail=clean(detail)[:2200],
                damaged=bool(DEFECT.search(info)), **extra)


def market(html, source, url):
    soup = BeautifulSoup(html, "html.parser")
    olx = source in ("OLX", "Moto")
    cards = soup.select('[data-testid="l-card"]' if olx else "section")
    for card in cards:
        a = card.select_one('a[href*="/oferta/"]')
        title = card.select_one("h4,h6,h3,h2")
        if not a or not title:
            continue
        link = urljoin(url, a["href"])
        if urlsplit(link).netloc not in {"www.olx.pl", "www.otomoto.pl"}:
            continue
        text = clean(card.get_text(" ", strip=True))
        if olx:
            place = card.select_one('[data-testid="location-date"]')
            location = place.get_text().split(" - ")[0] if place else ""
            price = card.select_one('[data-testid="ad-price"]')
            price = amount(price.get_text(" ")) if price else None
        else:
            location = next((p.text for p in card.select("p") if re.search(r" \([^)]+\)$", p.text.strip())), "")
            price = amount(text.split("ad link")[-1].strip())
            if "ad link" in text:
                price = amount(re.sub(r"^(?:19|20)\d{2} (?=\d)", "", text.split("ad link")[-1].strip()))
        if price:
            image = card.select_one('img[src*=".olxcdn.com/"],img[src*=".olxcdn.com:443/"]')
            yield row(source, link, title.get_text(" "), price, location, text,
                      image=image["src"] if image else "")


def bailiffs(html):
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.select('a[href*="/licytacje/"]'):
        parts = [clean(x) for x in a.stripped_strings]
        if not any(re.match("samochody|motocykle|pojazdy", x, re.I) for x in parts):
            continue
        if "Opublikowano:" not in parts or "Cena wywołania" not in parts:
            continue
        i = parts.index("Opublikowano:") + 2
        def field(label):
            return parts[parts.index(label)+1] if label in parts else ""
        yield row("KRK", urljoin(SOURCES["KRK"], a["href"]), parts[i],
                  amount(field("Cena wywołania")), parts[i+2], " · ".join(parts),
                  start=field("Początek:") or field("Termin licytacji:"),
                  end=field("Zakończenie:"), kind="Licytacja")


def kas(url, content):
    if not re.fullmatch(re.escape(SOURCES["KAS"]) + r"announcements/[a-f0-9-]{36}", url.split("?")[0]):
        raise ValueError("Wklej link do ogłoszenia na elicytacje.mf.gov.pl")
    lines = [clean(x) for x in content.replace("\t", "\n").splitlines() if clean(x)]
    def field(name):
        return lines[lines.index(name)+1] if name in lines[:-1] else ""
    if not field("Marka") or not field("Model") or "zarchiwizowane" in content.lower():
        raise ValueError("Potrzebna pełna treść aktywnego ogłoszenia KAS (Ctrl+A, Ctrl+C).")
    title = " ".join(field(k) for k in ("Marka", "Model", "Rok produkcji"))
    location = " ".join(field(k) for k in ("Miejscowość", "Ulica", "Numer domu"))
    keys = ["Stan techniczny", "Przebieg", "Rodzaj paliwa", "Pojemność silnika", "Skrzynia biegów",
            "Nr VIN", "OC ważne do", "Termin wpłaty wadium", "Wysokość wadium", "Terminy oględzin", "O przedmiocie"]
    detail = " · ".join(f"{k} — {field(k)}" for k in keys if field(k))
    return row("KAS", url, title, amount(field("Cena wywołania") or field("Cena")),
               location, detail, start=field("Data rozpoczęcia"), end=field("Data zakończenia"),
               kind="Licytacja" if field("Cena wywołania") else "Wolna ręka")


def scan(source, url, page=1):
    if source not in SOURCES or source == "KAS" or not url.startswith(SOURCES[source].split("krakow")[0].split("?")[0]):
        raise ValueError("Użyj linku do wyników wybranego portalu")
    if page > 1:
        url = build_search_page_url(url, page)
    html = fetch(url)
    rows = bailiffs(html) if source == "KRK" else market(html, source, url)
    found = {r["url"]: r for r in rows}
    if not found:
        raise ValueError("Brak kart pojazdów lub zmienił się układ strony. Sprawdź źródło.")
    return list(found.values())
