"""Fetch CC0 indoor photographs from Wikimedia Commons for the false-positive test (#47).

Only the MediaWiki API (no key) is used. For every query in QUERIES the script searches the File
namespace for `<query> incategory:CC-Zero filetype:bitmap`, reads the image info of the hits
(url, size, extmetadata) and keeps a file only if
  - extmetadata LicenseShortName is CC0,
  - it is a JPEG photograph (no PNG/GIF: those are mostly screenshots, diagrams and scans),
  - neither its title nor its categories match EXCLUDE (paintings, art objects, manuscripts, maps,
    plans, screenshots ...),
  - the short side of the downloaded thumbnail (width THUMB_W) is at least MIN_SHORT px,
  - it is not a duplicate (same title, same SHA-1 of the original, or same bytes of the thumbnail).
Queries are taken in turn (round robin) until TARGET files are saved. API requests are paced at about
1.5 per second, searches and image downloads slower. The output folder gets the images and manifest.csv
(file, page_url, image_url, license, artist, query); search_cache.json and info_cache.json keep
the search hits and their image info.
Re-running resumes from manifest.csv.

Usage: python3 fetch_commons_cc0.py OUT_DIR [TARGET]
"""
import csv, hashlib, html, json, re, sys, time
import urllib.error, urllib.parse, urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "marker-fp-eval/0.1 (research script)"
QUERIES = ["kitchen", "office interior", "corridor", "library interior", "shop interior", "classroom",
           "living room", "bathroom", "warehouse interior", "laboratory", "workshop interior", "supermarket",
           "bookshelf", "keyboard", "tiled floor"]
TARGET = 2000
THUMB_W = 1280
MIN_SHORT = 480
HITS_PER_QUERY = 300          # search results read per query (the API pages by 50)
PACE = 0.65                   # seconds between requests
IMAGE_PACE = 3.0              # extra wait before each image download (thumbnails are rate-limited, HTTP 429)
SEARCH_PACE = 2.0             # extra wait before each search request (the search backend is easily busy)
EXCLUDE = re.compile(
    r"painting|artwork|museum object|drawing|\bmap\b|maps\b|diagram|screenshot|screen shot|manuscript|"
    r"illuminat|engraving|etching|lithograph|woodcut|sketch|illustration|floor ?plan|blueprint|"
    r"stereograph|metropolitan museum|museum of art|gallery of art|rijksmuseum|\bposter\b|\bicon\b|\blogo\b",
    re.I)
EXCLUDE_CS = re.compile(r"\bMET\b")   # Metropolitan Museum of Art objects (case-sensitive)

_last = [0.0]


def get(url, params=None, binary=False, post=False):
    body = urllib.parse.urlencode(params).encode() if params and post else None   # POST: 50 long titles overflow a URL
    if params and not post:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        wait = _last[0] + PACE - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            return data if binary else json.loads(data)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                wait = float(e.headers.get("Retry-After") or 0) or 5 * 2 ** attempt
                print(f"HTTP {e.code}, waiting {wait:.0f} s", flush=True)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError("giving up on " + url)


def search(query):
    titles, off = [], 0
    while off is not None and len(titles) < HITS_PER_QUERY:
        for _ in range(40):
            time.sleep(SEARCH_PACE)
            r = get(API, {"action": "query", "format": "json", "list": "search", "srnamespace": 6, "srlimit": 50,
                          "sroffset": off, "srsearch": f"{query} incategory:CC-Zero filetype:bitmap"})
            if r.get("error", {}).get("code") != "cirrussearch-too-busy-error":
                break
            print("search busy, waiting:", query, off, flush=True)
            time.sleep(5)                            # the search backend asks us to come back later
        if "query" not in r:                         # e.g. an offset past the search backend's limit
            print("search stopped:", query, off, json.dumps(r.get("error", r))[:200], flush=True)
            break
        titles += [h["title"] for h in r["query"]["search"]]
        off = r.get("continue", {}).get("sroffset")
    return titles


def meta(v):
    return v.get("value", "") if isinstance(v, dict) else ""


def plain(s):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def infos(titles):
    out = []
    for i in range(0, len(titles), 50):
        r = get(API, {"action": "query", "format": "json", "prop": "imageinfo", "titles": "|".join(titles[i:i + 50]),
                      "iiprop": "url|extmetadata|size|sha1|mime", "iiurlwidth": THUMB_W,
                      "iiextmetadatafilter": "LicenseShortName|Artist|Categories"}, post=True)
        for p in r.get("query", {}).get("pages", {}).values():
            if p.get("imageinfo"):
                out.append((p["title"], p["imageinfo"][0]))
    return out


def keep(title, ii):
    """Returns (license, artist) if the file passes the rules, else None."""
    em = ii.get("extmetadata", {})
    lic = meta(em.get("LicenseShortName")).strip()
    if not lic.upper().startswith("CC0"):
        return None
    if ii.get("mime") != "image/jpeg":
        return None
    text = title + " " + meta(em.get("Categories"))
    if EXCLUDE.search(text) or EXCLUDE_CS.search(text):
        return None
    # Known gap: for some originals smaller than THUMB_W the reported thumb size is not the size of the
    # file served, so a few files under MIN_SHORT got through (10 of the 613 used in #47). Kept as used.
    w, h = ii.get("thumbwidth") or ii["width"], ii.get("thumbheight") or ii["height"]
    if min(w, h) < MIN_SHORT:
        return None
    return lic, plain(meta(em.get("Artist")))[:200]


def main():
    out = Path(sys.argv[1]); target = int(sys.argv[2]) if len(sys.argv) > 2 else TARGET
    out.mkdir(parents=True, exist_ok=True)
    man = out / "manifest.csv"
    cols = ["file", "page_url", "image_url", "license", "artist", "query"]
    rows = list(csv.DictReader(open(man, newline="", encoding="utf-8"))) if man.exists() else []
    seen_pages = {r["page_url"] for r in rows}
    seen_bytes = {hashlib.sha1((out / r["file"]).read_bytes()).hexdigest() for r in rows if (out / r["file"]).exists()}
    seen_sha, seen_title = set(), set()
    cand = {}
    cache_f = out / "search_cache.json"                  # search results, so that a re-run does not search again
    cache = json.load(open(cache_f)) if cache_f.exists() else {}
    icache_f = out / "info_cache.json"                   # image info of the hits, likewise
    icache = json.load(open(icache_f)) if icache_f.exists() else {}
    for q in QUERIES:
        if q not in cache:
            cache[q] = search(q)
            json.dump(cache, open(cache_f, "w"))
        ts = [t for t in cache[q][:HITS_PER_QUERY] if t not in seen_title]
        seen_title.update(ts)
        ok = []
        if q not in icache:
            icache[q] = infos(ts)
            json.dump(icache, open(icache_f, "w"))
        for title, ii in icache[q]:
            k = keep(title, ii)
            if k is None or ii.get("sha1") in seen_sha:
                continue
            seen_sha.add(ii.get("sha1"))
            ok.append((title, ii, *k))
        cand[q] = ok
        print(f"{q}: {len(ts)} hits, {len(ok)} kept", flush=True)
    f = open(man, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, cols)
    if not rows:
        w.writeheader()
    n = len(rows); pos = {q: 0 for q in QUERIES}
    while n < target and any(pos[q] < len(cand[q]) for q in QUERIES):
        for q in QUERIES:
            if n >= target or pos[q] >= len(cand[q]):
                continue
            title, ii, lic, artist = cand[q][pos[q]]; pos[q] += 1
            page = ii["descriptionurl"]
            if page in seen_pages:
                continue
            url = ii.get("thumburl") or ii["url"]
            try:
                time.sleep(IMAGE_PACE)
                data = get(url, binary=True)
            except Exception as e:                       # skip a file that cannot be fetched
                print("skip", title, repr(e)[:80], flush=True)
                continue
            hsh = hashlib.sha1(data).hexdigest()
            if hsh in seen_bytes or data[:2] != b"\xff\xd8":
                continue
            seen_bytes.add(hsh); seen_pages.add(page)
            name = f"{n:04d}_" + re.sub(r"[^A-Za-z0-9._-]+", "_", title.split(":", 1)[1])[:80]
            if not name.lower().endswith((".jpg", ".jpeg")):
                name += ".jpg"
            (out / name).write_bytes(data)
            w.writerow(dict(file=name, page_url=page, image_url=url, license=lic, artist=artist, query=q))
            f.flush(); n += 1
            if n % 100 == 0:
                print("saved", n, flush=True)
    f.close()
    print("done", n, {q: pos[q] for q in QUERIES}, flush=True)


if __name__ == "__main__":
    main()
