import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import tiktoken

SPARQL_URL = "https://query.wikidata.org/sparql"
RUWIKI_API = "https://ru.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "KinoManiakEpicProject/1.0 (https://github.com/amirAkhmetzhanov000/kino_mania)",
    "Accept": "application/sparql-results+json",
}

BASE_FILMS_PATH = Path("films.json")
OUT_PATH = Path("films_big.json")

# Normalization mapping table from Wikidata/English labels to films.json Russian vocabulary
GENRE_RULES: list[tuple[str, str]] = [
    ("научно-фантаст", "фантастика"),
    ("science fiction", "фантастика"),
    ("sci-fi", "фантастика"),
    ("кинофантаст", "фантастика"),
    ("фантастич", "фантастика"),
    ("киберпанк", "фантастика"),
    ("фэнтез", "фэнтези"),
    ("fantasy", "фэнтези"),
    ("ужас", "ужасы"),
    ("horror", "ужасы"),
    ("триллер", "триллер"),
    ("thriller", "триллер"),
    ("саспенс", "триллер"),
    ("детектив", "детектив"),
    ("mystery", "детектив"),
    ("фильм-тайна", "детектив"),
    ("криминал", "криминал"),
    ("crime", "криминал"),
    ("гангстер", "криминал"),
    ("боевик", "боевик"),
    ("action", "боевик"),
    ("экшн", "боевик"),
    ("приключ", "приключения"),
    ("adventure", "приключения"),
    ("комеди", "комедия"),
    ("comedy", "комедия"),
    ("трагикомед", "комедия"),
    ("чёрный юмор", "комедия"),
    ("мелодрам", "мелодрама"),
    ("romance", "мелодрама"),
    ("романтич", "мелодрама"),
    ("драм", "драма"),
    ("drama", "драма"),
    ("историч", "история"),
    ("history", "история"),
    ("биограф", "биография"),
    ("biography", "биография"),
    ("военн", "военный"),
    ("war", "военный"),
    ("музыкал", "музыка"),
    ("music", "музыка"),
    ("семейн", "семейный"),
    ("family", "семейный"),
    ("детск", "детский"),
    ("мультфильм", "мультфильм"),
    ("animation", "мультфильм"),
    ("аниме", "мультфильм"),
    ("вестерн", "вестерн"),
    ("western", "вестерн"),
    ("спортив", "спорт"),
    ("sport", "спорт"),
    ("документал", "документальный"),
    ("documentary", "документальный"),
]

COUNTRY_MAP: dict[str, str] = {
    "Республика Корея": "Южная Корея",
    "United States of America": "США",
    "United States": "США",
    "United Kingdom": "Великобритания",
    "Kazakhstan": "Казахстан",
    "France": "Франция",
    "Germany": "Германия",
    "Japan": "Япония",
    "South Korea": "Южная Корея",
    "Russia": "Россия",
    "Italy": "Италия",
    "Spain": "Испания",
    "Canada": "Канада",
    "Australia": "Австралия",
}

LANGUAGE_MAP: dict[str, str] = {
    "english": "английский",
    "russian": "русский",
    "kazakh": "казахский",
    "french": "французский",
    "japanese": "японский",
    "korean": "корейский",
    "italian": "итальянский",
    "german": "немецкий",
    "spanish": "испанский",
}


def normalize_genres(raw: str) -> list[str]:
    parts = [p.strip().lower() for p in raw.split("|") if p.strip()]
    result: list[str] = []
    for needle, canonical in GENRE_RULES:
        if any(needle in part for part in parts) and canonical not in result:
            result.append(canonical)
    return result[:3] or ["драма"]


def normalize_languages(raw: str) -> list[str]:
    parts = [p.strip().lower() for p in raw.split("|") if p.strip()]
    result: list[str] = []
    for p in parts:
        clean = re.sub(r"\s+язык$", "", p).strip()
        clean = LANGUAGE_MAP.get(clean, clean)
        if clean and clean not in result:
            result.append(clean)
    return result[:3] or ["английский"]


def normalize_countries(raw: str) -> list[str]:
    parts = [p.strip() for p in raw.split("|") if p.strip()]
    result: list[str] = []
    for p in parts:
        mapped = COUNTRY_MAP.get(p, p)
        if mapped not in result:
            result.append(mapped)
    return result[:3] or ["США"]


def clean_title(title: str) -> str:
    return re.sub(r"\s*\(фильм[^)]*\)$", "", title).strip()


def fetch_ruwiki_film_titles(target: int = 2400) -> list[str]:
    """Fetch real movie article titles from Russian Wikipedia category (fast MediaWiki API)."""
    titles: list[str] = []
    cmcontinue: str | None = None
    while len(titles) < target:
        params: dict[str, str] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": "Категория:Фильмы по алфавиту",
            "cmtype": "page",
            "cmnamespace": "0",
            "cmlimit": "500",
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        url = f"{RUWIKI_API}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        members = data.get("query", {}).get("categorymembers", [])
        for m in members:
            titles.append(m["title"])
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
        time.sleep(0.1)
    return titles[:target]


def fetch_qids_and_extracts(titles: list[str]) -> list[tuple[str, str, str]]:
    """Fetch (qid, clean_title, 1-sentence Russian extract) in batches of 20 from Russian Wikipedia."""
    results: list[tuple[str, str, str]] = []
    batch_size = 20
    for i in range(0, len(titles), batch_size):
        batch = titles[i : i + batch_size]
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "pageprops|extracts",
                "ppprop": "wikibase_item",
                "exintro": "1",
                "explaintext": "1",
                "exsentences": "1",
                "titles": "|".join(batch),
                "format": "json",
            }
        )
        req = urllib.request.Request(
            f"{RUWIKI_API}?{params}",
            headers={"User-Agent": HEADERS["User-Agent"]},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for page in data.get("query", {}).get("pages", {}).values():
                qid = page.get("pageprops", {}).get("wikibase_item")
                raw_title = page.get("title", "")
                text = (page.get("extract") or "").replace("\u0301", "").strip()
                text = re.sub(r"\s+", " ", text)
                if len(text) > 180:
                    text = text[:177].rsplit(" ", 1)[0].rstrip(",;:") + "..."
                if qid and raw_title and text:
                    results.append((qid, clean_title(raw_title), text))
        except Exception as exc:
            print(f"Wiki batch {i} warning: {exc}")
        time.sleep(0.05)
    return results


def fetch_wikidata_by_qids(qids: list[str]) -> dict[str, dict]:
    """Fetch exact year, minutes, genres, countries, languages from Wikidata using fast VALUES lookup."""
    by_qid: dict[str, dict] = {}
    batch_size = 120
    for i in range(0, len(qids), batch_size):
        chunk = qids[i : i + batch_size]
        values = " ".join(f"wd:{q}" for q in chunk)
        query = f"""
        SELECT ?film
               (MIN(YEAR(?pubDate)) AS ?year)
               (SAMPLE(?dur) AS ?minutes)
               (GROUP_CONCAT(DISTINCT ?genreLabel; separator="|") AS ?genres)
               (GROUP_CONCAT(DISTINCT ?countryLabel; separator="|") AS ?countries)
               (GROUP_CONCAT(DISTINCT ?langLabel; separator="|") AS ?languages)
        WHERE {{
          VALUES ?film {{ {values} }}
          ?film wdt:P577 ?pubDate ;
                wdt:P2047 ?dur ;
                wdt:P136 ?genre ;
                wdt:P495 ?country ;
                wdt:P364 ?lang .
          FILTER(?dur >= 65 && ?dur <= 240)
          ?genre rdfs:label ?genreLabel . FILTER(LANG(?genreLabel) = "ru")
          ?country rdfs:label ?countryLabel . FILTER(LANG(?countryLabel) = "ru")
          ?lang rdfs:label ?langLabel . FILTER(LANG(?langLabel) = "ru")
        }}
        GROUP BY ?film
        """
        data = urllib.parse.urlencode({"query": query}).encode("utf-8")
        req = urllib.request.Request(SPARQL_URL, data=data, headers=HEADERS, method="POST")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                for row in payload["results"]["bindings"]:
                    q = row["film"]["value"].rsplit("/", 1)[-1]
                    by_qid[q] = row
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"Wikidata chunk {i} failed: {exc}")
                else:
                    time.sleep(2)
        time.sleep(0.4)
        print(f"  Wikidata chunks processed: {min(i + batch_size, len(qids))}/{len(qids)} (matched: {len(by_qid)})")
        if len(by_qid) >= 1050:
            break
    return by_qid


def count_catalog_tokens(films: list[dict]) -> dict[str, int]:
    payload = json.dumps(films, ensure_ascii=False, separators=(",", ":"))
    enc = tiktoken.get_encoding("o200k_base")
    return {
        "film_count": len(films),
        "compact_json_chars": len(payload),
        "tokens_o200k_base": len(enc.encode(payload)),
    }


def main() -> None:
    base_films: list[dict] = json.loads(BASE_FILMS_PATH.read_text(encoding="utf-8"))
    seen_titles = {clean_title(f["title"]).lower() for f in base_films}

    print("1. Fetching film titles from Russian Wikipedia...")
    wiki_titles = fetch_ruwiki_film_titles(target=2200)
    print(f"   Fetched {len(wiki_titles)} Wikipedia titles")

    print("2. Fetching Wikidata QIDs and 1-sentence Russian extracts...")
    items = fetch_qids_and_extracts(wiki_titles)
    print(f"   Got {len(items)} items with QID + Russian description")

    # Deduplicate by QID and exclude titles already in films.json
    filtered_items: list[tuple[str, str, str]] = []
    seen_qids: set[str] = set()
    for qid, title, desc in items:
        if qid in seen_qids or title.lower() in seen_titles:
            continue
        seen_qids.add(qid)
        seen_titles.add(title.lower())
        filtered_items.append((qid, title, desc))

    print("3. Fetching verified metadata (year, minutes, genres, countries, languages) from Wikidata...")
    meta_by_qid = fetch_wikidata_by_qids([q for q, _, _ in filtered_items])

    big_films: list[dict] = list(base_films)
    next_idx = len(big_films) + 1
    for qid, title, desc in filtered_items:
        row = meta_by_qid.get(qid)
        if not row:
            continue
        year = int(row["year"]["value"])
        minutes = int(round(float(row["minutes"]["value"])))
        genres = normalize_genres(row["genres"]["value"])
        countries = normalize_countries(row["countries"]["value"])
        languages = normalize_languages(row["languages"]["value"])
        big_films.append(
            {
                "id": f"f-{next_idx:04d}",
                "title": title,
                "year": year,
                "minutes": minutes,
                "genres": genres,
                "countries": countries,
                "languages": languages,
                "description": desc,
            }
        )
        next_idx += 1
        if len(big_films) >= 1050:
            break

    OUT_PATH.write_text(
        json.dumps(big_films, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    stats = count_catalog_tokens(big_films)
    print("Built films_big.json:", stats)


if __name__ == "__main__":
    main()
