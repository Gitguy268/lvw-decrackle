"""Download the noise and real-rip sources and write the manifests in raw/.

  raw/noise/   real vinyl and tape noise: hazard records hr078 (CC0, 12 run-out grooves, FLAC)
               and Freesound CC0 previews (tape hiss, crackle, surface noise)
  raw/real/    real digitized records and tapes for evaluation: Wikimedia Commons (public domain,
               CC0, CC BY) and archive.org 78 rpm transfers of recordings from 1925 or earlier
  clean music  is not downloaded: audiocheck-transcode's raw/ (lossless, licence-checked) is reused,
               see clean_manifest() in build_data.py
python fetch_sources.py [noise|real]
"""
import json, re, subprocess, sys, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).parent / "raw"
UA = "lvw-decrackle-dataset/0.1"


def curl(url, dest=None, tries=3, max_bytes=None):
    if "upload.wikimedia.org" in url:  # Commons answers 429 to anonymous downloads: one polite try per file
        tries = 1
        time.sleep(8)
    for i in range(tries):
        args = ["curl", "-sfL", "-m", "300", "-A", UA, url] + (["-o", str(dest)] if dest else [])
        args += ["--max-filesize", str(max_bytes)] if max_bytes else []
        r = subprocess.run(args, capture_output=True, text=dest is None)
        if r.returncode == 0:
            return r.stdout
        time.sleep(30 * (i + 1) if "wikimedia" in url else 10 * (i + 1))
    raise RuntimeError(f"download failed: {url}")


def download(url, dest, max_bytes=None):
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    curl(url, tmp, max_bytes=max_bytes)
    tmp.rename(dest)


def fetch_all(rows, workers=1):
    """Download every row; rows whose file cannot be fetched are dropped from the manifest."""
    def one(r):
        try:
            download(r.get("file_url", r["url"]), RAW / r["path"], r.get("max_bytes"))
            return r
        except RuntimeError as e:
            print("skip", e, flush=True)
    with ThreadPoolExecutor(workers) as ex:  # Freesound caps each connection at ~85 KB/s
        return [r for r in ex.map(one, rows) if r]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(path, len(rows))


# ---------- noise ----------
FREESOUND_Q = ["tape hiss", "cassette noise", "vinyl crackle", "record surface noise", "vinyl noise", "tape noise",
               "gramophone crackle", "turntable noise"]
NOT_NOISE = re.compile(r"music|song|beat|loop|melody|swing|jazz|piano|guitar|voice|drum|synth", re.I)


def freesound_search(q, page):
    html = curl("https://freesound.org/search/?" + urllib.parse.urlencode(
        {"q": q, "f": 'license:"Creative Commons 0"', "page": page}))
    out = []
    # each result: a sound link, its title and its preview; previews are the only files reachable without an API key
    for m in re.finditer(r'href="/people/([^/"]+)/sounds/(\d+)/"[^>]*title="([^"]*)"', html):
        user, sid, title = m.groups()
        p = re.search(rf'https://cdn\.freesound\.org/previews/\d+/{sid}_\d+-lq\.mp3', html)
        if p:
            out.append({"id": int(sid), "user": user, "title": title, "preview": p.group(0).replace("-lq.mp3", "-hq.mp3")})
    return out


def fetch_noise():
    rows = []
    meta = json.loads(curl("https://archive.org/metadata/hr078"))
    for f in meta["files"]:
        if f["name"].endswith(".flac"):
            rows.append({"id": f"hr078/{f['name']}", "kind": "vinyl", "source": "archive.org hazard records hr078",
                         "creator": "file under toner", "licence": meta["metadata"]["licenseurl"],
                         "url": f"https://archive.org/download/hr078/{urllib.parse.quote(f['name'])}",
                         "path": f"noise/hr078/{f['name'].replace(' ', '')}"})
    seen = set()
    for q in FREESOUND_Q:
        for page in (1, 2):
            for s in freesound_search(q, page):  # previews over 12 MB (long ambiences) are skipped
                if s["id"] in seen or NOT_NOISE.search(s["title"]):
                    continue
                seen.add(s["id"])
                kind = "tape" if re.search(r"tape|cassette|hiss", q) else "vinyl"
                rows.append({"id": f"freesound/{s['id']}", "kind": kind, "source": "Freesound", "title": s["title"],
                             "creator": s["user"], "licence": "http://creativecommons.org/publicdomain/zero/1.0/",
                             "url": f"https://freesound.org/people/{s['user']}/sounds/{s['id']}/",
                             "file_url": s["preview"], "path": f"noise/freesound/{s['id']}.mp3", "max_bytes": 12_000_000})
            time.sleep(2)
    write(RAW / "noise_manifest.jsonl", fetch_all(rows, workers=8))


# ---------- real rips ----------
COMMONS_Q = ["shellac disc", "gramophone record", "phonograph record", "record player", "78 rpm", "cassette tape"]  # "phonograph cylinder" is always refused
SPEECH = re.compile(r"nixon|tape \d+, conversation|dpla|argument|voyager|greeting|pi[łl]sudski|reportage|apple cassette|"
                    r"alchemist|ll-q|car stereo|tape dicht|americanism|advertising|mission en france|rasmus|enhanced|"
                    r"demonstration|librivox|speech|interview|lecture"
                    # tape in the title only; the descriptions don't say these were played from tape
                    r"|vyvch|old tape loops", re.I)


def commons_query(q):
    rows, off = [], 0
    while off is not None and off < 300:
        p = {"action": "query", "generator": "search", "gsrsearch": q + " filetype:audio", "gsrnamespace": 6,
             "gsrlimit": 50, "gsroffset": off, "prop": "imageinfo", "format": "json",
             "iiprop": "url|mime|size|extmetadata", "iiextmetadatafilter": "LicenseShortName|LicenseUrl|DateTimeOriginal|Artist"}
        for i in range(5):
            time.sleep(6)  # Commons rate-limits anonymous clients hard
            try:
                r = json.loads(curl("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(p)))
                if "error" in r:  # rate-limit replies are JSON too
                    raise RuntimeError(r["error"].get("code"))
                break
            except (json.JSONDecodeError, RuntimeError):
                time.sleep(60)
        else:
            raise RuntimeError(f"Commons query failed: {q}")
        for pg in r.get("query", {}).get("pages", {}).values():
            ii = pg["imageinfo"][0]
            em = {k: re.sub(r"<[^>]+>", "", v.get("value", "")).strip() for k, v in ii.get("extmetadata", {}).items()}
            rows.append({"title": pg["title"], "url": ii["url"], "page": ii.get("descriptionurl"), "mime": ii["mime"],
                         "duration": ii.get("duration") or 0, "licence": em.get("LicenseShortName", ""),
                         "licence_url": em.get("LicenseUrl", ""), "date": em.get("DateTimeOriginal", "")[:40],
                         "creator": em.get("Artist", "")[:120], "query": q})
        off = r.get("continue", {}).get("gsroffset")
    return rows


def licence_ok(lic):
    return lic in ("Public domain", "CC0") or (lic.startswith("CC BY ") and "SA" not in lic)


def fetch_real():
    rows, seen = [], set()
    cache = RAW / "commons_query.json"  # the search is slow (rate limits); reuse it on re-runs
    found_by_q = json.loads(cache.read_text()) if cache.exists() else {}
    for q in COMMONS_Q:
        if not found_by_q.get(q):  # missing, or empty because the API refused the search
            found_by_q[q] = commons_query(q)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(found_by_q, ensure_ascii=False))
    for q, found in found_by_q.items():
        for c in found:
            t = c["title"][5:]
            if t in seen or not licence_ok(c["licence"]) or SPEECH.search(t) or c["duration"] < 40:
                continue
            seen.add(t)
            kind = "tape" if re.search("cassette|tape", q) else "cylinder" if re.search(r"cylinder|edison|kolessa", t, re.I) else "shellac"
            rows.append({"id": f"commons/{t}", "kind": kind, "source": "Wikimedia Commons", "title": t,
                         "creator": c["creator"], "date": c["date"], "licence": c["licence"],
                         "licence_url": c["licence_url"], "url": c["page"], "file_url": c["url"],
                         "path": "real/commons/" + re.sub(r"[^\w.-]+", "_", t)})
    # 78 rpm transfers on archive.org: the uploader's CC0 covers the transfer; recordings from 1925 or earlier
    # are also public domain in the US, later ones are not and are left out
    for ident in ("RogerWolfeKahnCollection1925-1932", "PaulWhiteman1920-1935CompleteCollection"):
        meta = json.loads(curl(f"https://archive.org/metadata/{ident}"))
        songs = set()
        for f in meta["files"]:
            m = re.match(r"(.+?)(19[12]\d)", f["name"])
            if not f["name"].endswith(".mp3") or not m or int(m.group(2)) > 1925 or m.group(1) in songs:
                continue
            songs.add(m.group(1))
            rows.append({"id": f"{ident}/{f['name']}", "kind": "shellac", "source": "archive.org", "title": f["name"],
                         "creator": "The Popular Jazz Archive (transfer)", "date": m.group(2),
                         "licence": meta["metadata"]["licenseurl"], "url": f"https://archive.org/details/{ident}",
                         "file_url": f"https://archive.org/download/{ident}/{urllib.parse.quote(f['name'])}",
                         "path": f"real/archive/{ident[:12]}_{re.sub(r'[^\w.-]+', '_', f['name'])}"})
    # Commons refuses most anonymous file downloads (HTTP 429), even paced: by default only Commons files
    # already on disk are used. COMMONS=1 python fetch_sources.py real tries the rest once each.
    import os
    if not os.environ.get("COMMONS"):
        rows = [r for r in rows if r["source"] != "Wikimedia Commons" or (RAW / r["path"]).exists()]
    write(RAW / "real_manifest.jsonl", fetch_all(rows))


if __name__ == "__main__":
    what = sys.argv[1:] or ["noise", "real"]
    if "noise" in what:
        fetch_noise()
    if "real" in what:
        fetch_real()
