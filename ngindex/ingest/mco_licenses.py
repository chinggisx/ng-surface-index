"""Automated scraper & normalizer for Nigeria Mining Cadastre Office (MCO) Excel registries."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
import openpyxl

from ngindex.config import (
    CACHE_DIR,
    COMMODITY_KEYWORDS,
    CU_AREA_SQKM,
    INDUSTRIAL_COMMODITIES,
    MCO_FALLBACK_REVOKED_XLSX,
    MCO_FALLBACK_VALID_XLSX,
    MCO_PUBLICATIONS_URL,
    RAW_DIR,
    ensure_dirs,
)

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "NG-Surface-Index/0.2"}
EXCEL_EPOCH = date(1899, 12, 30)

TITLE_TYPE_MAP = {
    "QLS": "QL",
    "QL": "QL",
    "ML": "ML",
    "SSML": "SSML",
    "EL": "EL",
    "RP": "RP",
}

STATE_ALIASES = {
    "FCT ABUJA": "FCT",
    "ABUJA": "FCT",
    "ABUJA FEDERAL CAPITAL TERRITORY": "FCT",
    "FEDERAL CAPITAL TERRITORY": "FCT",
    "F.C.T": "FCT",
    "F.C.T.": "FCT",
    "NASSARAWA": "Nasarawa",
    "CROSS-RIVER": "Cross River",
    "AKWA-IBOM": "Akwa Ibom",
    "AKWAIBOM": "Akwa Ibom",
}

LGA_ALIASES = {
    "MUNICIPAL AREA COUNCIL": "Abuja Municipal",
    "ABUJA MUNICIPAL AREA COUNCIL": "Abuja Municipal",
    "AMAC": "Abuja Municipal",
    "SHAGAMU": "Sagamu",
}


def discover_mco_xlsx_urls(timeout: float = 20.0) -> dict[str, str]:
    """Scrape MCO publications page for the newest Valid Titles and Revoked/Dormant XLSX links."""
    urls = {
        "valid": MCO_FALLBACK_VALID_XLSX,
        "revoked": MCO_FALLBACK_REVOKED_XLSX,
    }
    try:
        resp = httpx.get(MCO_PUBLICATIONS_URL, headers=HEADERS, timeout=timeout, follow_redirects=True)
        resp.raise_for_status()
        html = resp.text
        matches = re.findall(
            r'<a[^>]+href=["\']([^"\']+\.xlsx)["\'][^>]*>(.*?)</a>',
            html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        valid_found = False
        revoked_found = False
        for href, label_html in matches:
            label = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", label_html)).strip().lower()
            full_url = urljoin(MCO_PUBLICATIONS_URL, href.strip())
            if not valid_found and "valid title" in label:
                urls["valid"] = full_url
                valid_found = True
            elif not revoked_found and ("revoked" in label and "dormant" in label):
                urls["revoked"] = full_url
                revoked_found = True
            elif not revoked_found and "revoked" in label:
                urls["revoked"] = full_url
                revoked_found = True
    except Exception as exc:
        logger.warning("Failed to scrape MCO publication index (%s); using verified fallback URLs.", exc)
    return urls


def download_file(url: str, dest: Path, timeout: float = 60.0) -> Path:
    """Download URL to dest if missing or return cached path."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, headers=HEADERS, timeout=timeout, follow_redirects=True) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65536):
                fh.write(chunk)
        tmp.replace(dest)
    return dest


def clean_whitespace(val: Any) -> str:
    """Collapse newlines, tabs, and repeated spaces into a clean string."""
    if val is None:
        return ""
    s = str(val).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if s.lower() in {"nil", "n/a", "na", "none", "-", "--"}:
        return ""
    return s


def excel_date_to_iso(val: Any) -> str | None:
    """Convert Excel serial number, datetime/date object, or date string into ISO YYYY-MM-DD."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    s = clean_whitespace(val)
    if not s:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", s):
        try:
            serial = int(float(s))
            if 20000 <= serial <= 80000:
                return (EXCEL_EPOCH + timedelta(days=serial)).isoformat()
        except ValueError:
            return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s[:10], fmt).date().isoformat()
        except ValueError:
            continue
    return None


def normalize_state_name(raw: str) -> str:
    """Normalize Nigerian state name casing and common spelling variations."""
    s = clean_whitespace(raw)
    if not s:
        return ""
    upper = re.sub(r"\s+", " ", s.upper()).strip()
    if upper in STATE_ALIASES:
        return STATE_ALIASES[upper]
    if upper == "FCT":
        return "FCT"
    return " ".join(w.capitalize() for w in upper.split(" "))


def normalize_lga_name(raw: str) -> str:
    """Normalize LGA name casing while preserving hyphens and slashes."""
    s = clean_whitespace(raw)
    if not s:
        return ""
    upper = re.sub(r"\s+", " ", s.upper()).strip()
    if upper in LGA_ALIASES:
        return LGA_ALIASES[upper]
    parts = re.split(r"([-/])", s.lower())
    out = []
    for part in parts:
        if part in {"-", "/"}:
            out.append(part)
        else:
            out.append(" ".join(w.capitalize() for w in part.split()))
    return "".join(out).strip()


def split_multi_values(raw: str) -> list[str]:
    """Split comma/semicolon/& separated state or LGA strings."""
    s = clean_whitespace(raw)
    if not s:
        return []
    tokens = re.split(r"[,;&]+|\band\b", s, flags=re.IGNORECASE)
    return [clean_whitespace(t) for t in tokens if clean_whitespace(t)]


def classify_commodities(mineral_text: str) -> list[str]:
    """Map raw mineral string into normalized commodity categories."""
    low = mineral_text.lower()
    if not low:
        return []
    tags: list[str] = []
    for tag, keywords in COMMODITY_KEYWORDS.items():
        if any(kw in low for kw in keywords):
            tags.append(tag)
    if not tags:
        tags.append("other")
    return tags


def normalize_title_type(raw: str) -> tuple[str, str]:
    """Return (canonical_title_type, raw_title_type), unifying QLS -> QL."""
    raw_clean = clean_whitespace(raw).upper()
    canonical = TITLE_TYPE_MAP.get(raw_clean, raw_clean or "UNKNOWN")
    return canonical, raw_clean or "UNKNOWN"


def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = clean_whitespace(val).replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group(0)) if m else None


def _detect_column_map(header_row: tuple[Any, ...]) -> dict[str, int]:
    """Locate canonical column indices from spreadsheet header row."""
    col_map: dict[str, int] = {}
    for idx, cell in enumerate(header_row):
        h = clean_whitespace(cell).upper()
        if not h:
            continue
        if h in {"TITLE", "TITLE TYPE", "TYPE"} and "title" not in col_map:
            col_map["title"] = idx
        elif ("CODE" in h or "LICENCE NO" in h or "LICENSE NO" in h or "TITLE NO" in h) and "code" not in col_map:
            col_map["code"] = idx
        elif ("HOLDER" in h or "COMPANY" in h or "APPLICANT" in h) and "holder" not in col_map:
            col_map["holder"] = idx
        elif "MINERAL" in h and "mineral" not in col_map:
            col_map["mineral"] = idx
        elif h == "CU" or "CADASTRE UNIT" in h or "NO OF CU" in h:
            col_map["cu"] = idx
        elif "AREA" in h and "area_sqkm" not in col_map:
            col_map["area_sqkm"] = idx
        elif "STATE" in h and "state" not in col_map:
            col_map["state"] = idx
        elif "LGA" in h or "LOCAL GOV" in h:
            col_map["lga"] = idx
        elif ("EFFECTIVE" in h or "GRANT" in h or "START" in h) and "effective_date" not in col_map:
            col_map["effective_date"] = idx
        elif ("EXPIR" in h or "END" in h) and "expiry_date" not in col_map:
            col_map["expiry_date"] = idx
    return col_map


def parse_mco_workbook(
    xlsx_path: Path,
    status: str = "valid",
    source_url: str = "",
) -> list[dict[str, Any]]:
    """Parse an MCO Excel workbook safely (preserving empty cells and stripping personal PII)."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        sheet_name = "BASE DATA" if "BASE DATA" in wb.sheetnames else wb.sheetnames[0]
        ws = wb[sheet_name]
        rows_iter = ws.iter_rows(values_only=True)

        header_row = None
        col_map: dict[str, int] = {}
        for candidate in rows_iter:
            cm = _detect_column_map(candidate)
            if "code" in cm or ("title" in cm and "holder" in cm):
                header_row = candidate
                col_map = cm
                break

        if header_row is None:
            # Fallback to known column order of 1792057400_pub.xlsx
            col_map = {
                "title": 1,
                "code": 2,
                "holder": 3,
                "mineral": 4,
                "cu": 5,
                "area_sqkm": 6,
                "state": 7,
                "lga": 8,
                "effective_date": 9,
                "expiry_date": 10,
            }
            wb.close()
            wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
            ws = wb[sheet_name]
            rows_iter = ws.iter_rows(values_only=True)
            next(rows_iter, None)

        records: list[dict[str, Any]] = []
        today_iso = date.today().isoformat()

        def _get(row: tuple[Any, ...], key: str) -> Any:
            idx = col_map.get(key)
            if idx is None or idx >= len(row):
                return None
            return row[idx]

        for row in rows_iter:
            if not row or all(c is None or clean_whitespace(c) == "" for c in row):
                continue
            raw_code = clean_whitespace(_get(row, "code"))
            holder = clean_whitespace(_get(row, "holder"))
            title_canonical, title_raw = normalize_title_type(_get(row, "title"))
            if not raw_code and not holder:
                continue
            if raw_code.upper() in {"CODE", "TOTAL"}:
                continue

            # Build normalized code (e.g., 70546 QL -> QL-70546 or preserve existing prefix)
            code_clean = raw_code.replace(" ", "").upper()
            if title_canonical != "UNKNOWN" and code_clean.isdigit():
                license_id = f"{title_canonical}-{code_clean}"
            else:
                license_id = f"{title_canonical}-{code_clean}" if status == "valid" else f"REV-{title_canonical}-{code_clean}"

            mineral_raw = clean_whitespace(_get(row, "mineral"))
            commodity_tags = classify_commodities(mineral_raw)

            cu_val = _parse_float(_get(row, "cu"))
            cu_int = int(round(cu_val)) if cu_val is not None and cu_val >= 0 else 0
            area_sqkm = _parse_float(_get(row, "area_sqkm"))
            if (area_sqkm is None or area_sqkm <= 0) and cu_int > 0:
                area_sqkm = round(cu_int * CU_AREA_SQKM, 4)
            elif area_sqkm is not None:
                area_sqkm = round(area_sqkm, 4)
            else:
                area_sqkm = 0.0

            states = [normalize_state_name(s) for s in split_multi_values(clean_whitespace(_get(row, "state")))]
            states = [s for s in states if s]
            lgas = [normalize_lga_name(l) for l in split_multi_values(clean_whitespace(_get(row, "lga")))]
            lgas = [l for l in lgas if l]

            eff_iso = excel_date_to_iso(_get(row, "effective_date"))
            exp_iso = excel_date_to_iso(_get(row, "expiry_date"))

            eff_status = status
            if status == "valid" and exp_iso and exp_iso < today_iso:
                eff_status = "expired"

            is_extraction = title_canonical in {"QL", "ML", "SSML"}
            is_industrial = bool(
                is_extraction
                and (
                    any(t in INDUSTRIAL_COMMODITIES for t in commodity_tags)
                    or cu_int >= 25
                )
            )

            records.append(
                {
                    "license_id": license_id,
                    "title_code": code_clean or raw_code,
                    "title_type": title_canonical,
                    "raw_title_type": title_raw,
                    "holder": holder or "Unknown Holder",
                    "mineral_raw": mineral_raw or "Unspecified",
                    "commodity_tags": commodity_tags,
                    "cu": cu_int,
                    "area_sqkm": area_sqkm,
                    "states": states,
                    "primary_state": states[0] if states else "",
                    "lgas": lgas,
                    "primary_lga": lgas[0] if lgas else "",
                    "effective_date": eff_iso,
                    "expiry_date": exp_iso,
                    "status": eff_status,
                    "is_industrial_priority": is_industrial,
                    "source_url": source_url,
                }
            )
        return records
    finally:
        wb.close()


def ingest_mco_licenses(force_download: bool = False) -> dict[str, Any]:
    """Download and normalize official MCO Valid and Revoked/Dormant license registries."""
    ensure_dirs()
    urls = discover_mco_xlsx_urls()
    valid_path = RAW_DIR / "mco_valid_titles.xlsx"
    revoked_path = RAW_DIR / "mco_revoked_titles.xlsx"

    if force_download or not valid_path.exists():
        logger.info("Downloading MCO Valid Titles: %s", urls["valid"])
        download_file(urls["valid"], valid_path)

    valid_records = parse_mco_workbook(valid_path, status="valid", source_url=urls["valid"])
    valid_sha = hashlib.sha256(valid_path.read_bytes()).hexdigest()[:16]

    revoked_records: list[dict[str, Any]] = []
    try:
        if force_download or not revoked_path.exists():
            logger.info("Downloading MCO Revoked/Dormant Titles: %s", urls["revoked"])
            download_file(urls["revoked"], revoked_path)
        revoked_records = parse_mco_workbook(revoked_path, status="revoked", source_url=urls["revoked"])
    except Exception as exc:
        logger.warning("Could not ingest revoked/dormant titles workbook: %s", exc)

    # Deduplicate by license_id (keep valid ahead of revoked if codes collide)
    seen: dict[str, dict[str, Any]] = {}
    for rec in valid_records + revoked_records:
        key = (rec["license_id"], rec["status"])
        key_str = f"{key[0]}::{key[1]}"
        if key_str not in seen:
            seen[key_str] = rec
    all_records = list(seen.values())

    cache_path = CACHE_DIR / "mco_licenses_normalized.json"
    cache_path.write_text(json.dumps(all_records, ensure_ascii=False), encoding="utf-8")

    summary = {
        "valid_url": urls["valid"],
        "valid_sha256_prefix": valid_sha,
        "valid_count": len(valid_records),
        "revoked_count": len(revoked_records),
        "total_deduped": len(all_records),
        "industrial_priority_count": sum(1 for r in all_records if r["is_industrial_priority"] and r["status"] == "valid"),
        "cache_path": str(cache_path),
    }
    logger.info("MCO ingestion complete: %s", summary)
    return summary
