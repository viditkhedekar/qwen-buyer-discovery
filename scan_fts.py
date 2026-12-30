"""Find recent relevant UK Find a Tender notices via the public OCDS feed."""
import argparse
import datetime as dt
import json
import re
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

BASE = "https://www.find-tender.service.gov.uk"
PATH = "/api/1.0/ocdsReleasePackages"
SCOPES = {
    "Refrigeration": re.compile(r"cold[ -]?(?:room|store)|refrigeration|blast freez|spiral freez|walk[ -]in freez", re.I),
    "Packaging automation": re.compile(r"(?:packaging|packing|bottling|canning|filling|labelling|carton|pouch|palletis)(?:\w*) (?:line|machin|system|automat|equipment)|automat\w* (?:bagging|packing|packaging|palletis\w*)|case pack\w*", re.I),
}


def candidate(release):
    tender = release.get("tender") or {}
    title = tender.get("title") or ""
    summary = " ".join((tender.get("description") or "").split())
    buyer = (release.get("buyer") or {}).get("name")
    trigger_date = release.get("date", "")
    notice_id = release.get("id", "")
    if not buyer or not title or not re.fullmatch(r"\d{6}-\d{4}", notice_id):
        return None
    niches = [name for name, pattern in SCOPES.items() if pattern.search(title + " " + summary)]
    if not niches:
        return None
    if set(release.get("tag", ())) & {"award", "contract", "awardUpdate", "contractUpdate", "tenderCancellation"}:
        return None
    if tender.get("status") in {"complete", "cancelled", "withdrawn", "unsuccessful"}:
        return None
    deadline = (tender.get("tenderPeriod") or {}).get("endDate")
    if deadline:
        try:
            if dt.datetime.fromisoformat(deadline) <= dt.datetime.now(dt.timezone.utc):
                return None
        except (TypeError, ValueError):
            deadline = None
    return {
        "project_id": release["ocid"], "buyer": buyer, "niches": niches, "title": title,
        "published": trigger_date, "source_url": f"{BASE}/Notice/{notice_id}",
        "notice_status": tender.get("status"), "deadline": deadline, "scope_excerpt": summary[:1300],
        "notice_tags": release.get("tag", []),
    }


def scan(hours, pages):
    now = dt.datetime.now(dt.timezone.utc)
    url = BASE + PATH + "?" + urlencode({
        "updatedFrom": (now - dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%S"),
        "updatedTo": now.strftime("%Y-%m-%dT%H:%M:%S"), "limit": 100,
    })
    leads = {}
    seen = set()
    count = 0
    for _ in range(pages):
        if not url:
            break
        with urlopen(url, timeout=20) as response:
            payload = json.load(response)
        for release in payload.get("releases", []):
            count += 1
            # The endpoint returns newest notices first. A newer update can
            # supersede an older tender, including on the next page.
            ocid = release["ocid"]
            if ocid in seen:
                continue
            seen.add(ocid)
            row = candidate(release)
            if row:
                leads[ocid] = row
        url = payload.get("links", {}).get("next")
        if url and (urlsplit(url).scheme, urlsplit(url).netloc, urlsplit(url).path) != (
            "https", "www.find-tender.service.gov.uk", PATH
        ):
            raise ValueError("Unexpected pagination URL")
    return {"scanned": count, "lookback_hours": hours, "page_limit_reached": bool(url),
            "checked_at": now.isoformat(), "candidates": list(leads.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=36)
    parser.add_argument("--pages", type=int, default=4)
    args = parser.parse_args()
    if not (1 <= args.pages <= 8 and 1 <= args.hours <= 720):
        parser.error("Use 1 to 8 pages and 1 to 720 hours.")
    print(json.dumps(scan(args.hours, args.pages), indent=2, ensure_ascii=False))
