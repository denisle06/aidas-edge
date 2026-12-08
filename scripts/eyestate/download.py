"""Scripted, resumable downloads of public eye-state datasets into <data_dir> (default data/eye).

Usage: python -I scripts/eyestate/download.py <data_dir> [mrl] [rtbene] [cew]   (default: all three)
"""
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data/eye").resolve()
DATA.mkdir(parents=True, exist_ok=True)
LOG = {}
UA = {"User-Agent": "Mozilla/5.0 (dataset-downloader)"}


def fetch(url, dest, tries=5, expect_size=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expect_size is None or dest.stat().st_size == expect_size):
        if expect_size is not None or dest.stat().st_size > 0:
            return True
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        try:
            have = part.stat().st_size if part.exists() else 0
            hdr = dict(UA)
            if have:
                hdr["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(part, mode) as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
            if expect_size is not None and part.stat().st_size != expect_size:
                raise IOError(f"size {part.stat().st_size} != {expect_size}")
            part.replace(dest)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}/{tries} {url}: {e}", flush=True)
            time.sleep(min(60, 5 * 2 ** attempt))
    return False


def mrl():
    ok = fetch("http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip", DATA / "mrl" / "mrlEyes_2018_01.zip")
    LOG["mrl"] = "ok" if ok else "FAILED"


def rtbene():
    api = "https://zenodo.org/api/records/3685316"
    try:
        with urllib.request.urlopen(urllib.request.Request(api, headers=UA), timeout=60) as r:
            rec = json.load(r)
    except Exception as e:  # noqa: BLE001
        LOG["rtbene"] = f"FAILED metadata: {e}"
        return
    files = rec.get("files", [])
    bad = []
    for f in files:
        name = f["key"]
        url = f["links"]["self"]
        print("rtbene", name, f.get("size"), flush=True)
        if not fetch(url, DATA / "rtbene" / name, expect_size=f.get("size")):
            bad.append(name)
    LOG["rtbene"] = f"{len(files) - len(bad)}/{len(files)} files" + (f" FAILED {bad}" if bad else "")


def cew():
    import gdown
    page = "https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html"
    out = DATA / "cew"
    out.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(page, headers=UA), timeout=60) as r:
            html = r.read().decode("utf-8", "ignore")
        (out / "page.html").write_text(html, encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        html = (out / "page.html").read_text(encoding="utf-8") if (out / "page.html").exists() else ""
        print("CEW page fetch failed:", e)
    ids = re.findall(r"drive\.google\.com/[^\"'\s<>]*?(?:id=|/d/)([A-Za-z0-9_-]{20,})", html)
    ids = list(dict.fromkeys(ids))
    print("CEW drive ids:", ids, flush=True)
    got = []
    for i in ids:
        dest_dir = out / i
        if dest_dir.exists() and any(dest_dir.iterdir()):
            got.append(i)
            continue
        dest_dir.mkdir(exist_ok=True)
        for attempt in range(4):
            try:
                p = gdown.download(id=i, output=str(dest_dir) + os.sep, quiet=True)
                if p:
                    got.append(i)
                    break
            except Exception as e:  # noqa: BLE001
                print("  gdown retry", i, e, flush=True)
                time.sleep(10 * (attempt + 1))
    LOG["cew"] = f"{len(got)}/{len(ids)} drive files"


if __name__ == "__main__":
    which = sys.argv[2:] or ["mrl", "rtbene", "cew"]
    for w in which:
        print("==", w, flush=True)
        globals()[w]()
    print(json.dumps(LOG, indent=1))
    (DATA / f"download_log_{'_'.join(which)}.json").write_text(json.dumps(LOG, indent=1))
