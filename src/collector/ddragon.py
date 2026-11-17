from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import httpx

from src.common.config import ARTIFACTS_DIR
from src.common.files import write_json

DDRAGON_VERSIONS_URL = "https://ddragon.leagueoflegends.com/api/versions.json"
DDRAGON_CHAMPIONS_URL = "https://ddragon.leagueoflegends.com/cdn/{version}/data/{language}/champion.json"
DDRAGON_CHAMPIONS_FULL_URL = "https://ddragon.leagueoflegends.com/cdn/{version}/data/{language}/championFull.json"
DDRAGON_ITEMS_URL = "https://ddragon.leagueoflegends.com/cdn/{version}/data/{language}/item.json"


def fetch_versions(timeout: float = 10.0) -> list[str]:
    """Fetches list of available Data Dragon versions."""
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(DDRAGON_VERSIONS_URL)
        resp.raise_for_status()
        versions = resp.json()
    return numeric_versions(versions)


def numeric_versions(versions: list[str]) -> list[str]:
    """Ignore legacy aliases such as lolpatch_7.20 in Riot's versions endpoint."""
    if not isinstance(versions, list) or not all(isinstance(v, str) for v in versions):
        raise ValueError("Data Dragon versions must be a list of version strings")
    return [v for v in versions if re.fullmatch(r"\d+\.\d+\.\d+", v)]


def get_latest_version(timeout: float = 10.0) -> str:
    """Return the newest published Data Dragon build, not a regional client version."""
    versions = fetch_versions(timeout=timeout)
    if not versions:
        raise RuntimeError("No versions found from Data Dragon.")
    return max(versions, key=version_key)


def version_key(version: str) -> tuple[int, int, int]:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"Invalid Data Dragon version: {version!r}")
    major, minor, build = version.split(".")
    return int(major), int(minor), int(build)


def fetch_champion_data(
    version: str, language: str = "en_US", full: bool = False, timeout: float = 15.0
) -> dict[str, Any]:
    """Fetches champion data from Data Dragon for a given version."""
    version_key(version)
    url = (DDRAGON_CHAMPIONS_FULL_URL if full else DDRAGON_CHAMPIONS_URL).format(
        version=version, language=language
    )
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
    validate_champion_data(data, full=full)
    if data.get("version") != version:
        raise ValueError(f"Champion payload version does not match requested build {version}")
    return data


def validate_champion_data(payload: dict[str, Any], *, full: bool = False) -> None:
    """Reject missing/partial data instead of saving a plausible empty artifact."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or not data:
        raise ValueError("Data Dragon champion data is empty or malformed")
    seen: set[int] = set()
    for key, champion in data.items():
        try:
            cid = int(champion["key"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing or invalid champion ID for {key}") from exc
        if cid <= 0 or cid in seen or not champion.get("name"):
            raise ValueError(f"Invalid or duplicate champion: {key}")
        seen.add(cid)
        if full and (
            not isinstance(champion.get("stats"), dict) or not champion["stats"]
            or not isinstance(champion.get("spells"), list) or len(champion["spells"]) != 4
            or not all(isinstance(spell, dict) and spell for spell in champion["spells"])
            or not isinstance(champion.get("passive"), dict) or not champion["passive"]
        ):
            raise ValueError(f"Full champion data missing for {key}")


def fetch_item_data(version: str, language: str = "en_US", timeout: float = 15.0) -> dict[str, Any]:
    version_key(version)
    with httpx.Client(timeout=timeout) as client:
        response = client.get(DDRAGON_ITEMS_URL.format(version=version, language=language))
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict) or not payload["data"]:
        raise ValueError("Data Dragon item data is empty or malformed")
    if payload.get("version") != version:
        raise ValueError(f"Item payload version does not match requested build {version}")
    return payload


def build_champion_map(
    version: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Builds and optionally saves champion mapping:
    - id_to_name: int -> str (e.g. 103 -> "Ahri")
    - id_to_key: int -> str (e.g. 103 -> "Ahri")
    - name_to_id: str -> int (e.g. "Ahri" -> 103)
    - key_to_id: str -> int
    """
    if version is None:
        version = get_latest_version()

    champ_data = fetch_champion_data(version=version, full=False)
    validate_champion_data(champ_data)
    data = champ_data["data"]

    id_to_name: dict[int, str] = {}
    id_to_key: dict[int, str] = {}
    name_to_id: dict[str, int] = {}
    key_to_id: dict[str, int] = {}

    for key, cinfo in data.items():
        cid = int(cinfo["key"])
        cname = cinfo["name"]
        id_to_name[cid] = cname
        id_to_key[cid] = key
        name_to_id[cname.lower()] = cid
        key_to_id[key.lower()] = cid

    result = {
        "version": version,
        "id_to_name": id_to_name,
        "id_to_key": id_to_key,
        "name_to_id": name_to_id,
        "key_to_id": key_to_id,
    }

    if save_path is None:
        save_path = ARTIFACTS_DIR / "champion_map.json"

    write_json(save_path, result)

    return result


def load_champion_map(path: Optional[Path] = None) -> dict[str, Any]:
    """Loads champion_map from disk, or builds it from Data Dragon if not present."""
    if path is None:
        path = ARTIFACTS_DIR / "champion_map.json"

    if not path.exists():
        return build_champion_map(save_path=path)

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    return {
        "version": raw["version"],
        "id_to_name": {int(k): v for k, v in raw["id_to_name"].items()},
        "id_to_key": {int(k): v for k, v in raw["id_to_key"].items()},
        "name_to_id": raw["name_to_id"],
        "key_to_id": raw["key_to_id"],
    }
