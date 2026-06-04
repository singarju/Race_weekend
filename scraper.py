"""F1 data fetching via Jolpica (Ergast-compatible) and OpenF1 APIs."""
import json
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

JOLPICA = "https://api.jolpi.ca/ergast/f1"
OPENF1 = "https://api.openf1.org/v1"
CACHE_DIR = Path(__file__).parent / "data"
CACHE_DIR.mkdir(exist_ok=True)

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "F1Predictor/1.0 (singarju@iu.edu)"


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _load_cache(key: str, max_age_hours: float = 6) -> dict | None:
    p = _cache_path(key)
    if not p.exists():
        return None
    age = (datetime.now() - datetime.fromtimestamp(p.stat().st_mtime)).total_seconds()
    if age > max_age_hours * 3600:
        return None
    with open(p) as f:
        return json.load(f)


def _save_cache(key: str, data) -> None:
    with open(_cache_path(key), "w") as f:
        json.dump(data, f)


def _get(url: str, params: dict = None, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def get_schedule(year: int = None) -> list[dict]:
    year = year or datetime.now().year
    key = f"schedule_{year}"
    cached = _load_cache(key, max_age_hours=24)
    if cached:
        return cached
    data = _get(f"{JOLPICA}/{year}.json")
    races = data["MRData"]["RaceTable"]["Races"]
    _save_cache(key, races)
    return races


def get_next_race() -> dict | None:
    """Return the next upcoming race (or today's if race day)."""
    races = get_schedule()
    today = date.today()
    for race in races:
        race_date = datetime.strptime(race["date"], "%Y-%m-%d").date()
        if race_date >= today:
            return race
    return None


def is_race_day() -> tuple[bool, dict | None]:
    """Return (True, race) if today is a Grand Prix race day."""
    race = get_next_race()
    if not race:
        return False, None
    race_date = datetime.strptime(race["date"], "%Y-%m-%d").date()
    return race_date == date.today(), race


def get_driver_standings(year: int = None) -> list[dict]:
    year = year or datetime.now().year
    key = f"standings_drivers_{year}"
    cached = _load_cache(key, max_age_hours=12)
    if cached:
        return cached
    # Try current-season standings; fall back to last year if season not started
    for url in [
        f"{JOLPICA}/{year}/driverStandings.json",
        f"{JOLPICA}/{year - 1}/driverStandings.json",
    ]:
        try:
            data = _get(url)
            standings = data["MRData"]["StandingsTable"]["StandingsLists"]
            result = standings[0]["DriverStandings"] if standings else []
            if result:
                _save_cache(key, result)
                return result
        except Exception:
            continue
    return []


def get_constructor_standings(year: int = None) -> list[dict]:
    year = year or datetime.now().year
    key = f"standings_constructors_{year}"
    cached = _load_cache(key, max_age_hours=12)
    if cached:
        return cached
    for url in [
        f"{JOLPICA}/{year}/constructorStandings.json",
        f"{JOLPICA}/{year - 1}/constructorStandings.json",
    ]:
        try:
            data = _get(url)
            standings = data["MRData"]["StandingsTable"]["StandingsLists"]
            result = standings[0]["ConstructorStandings"] if standings else []
            if result:
                _save_cache(key, result)
                return result
        except Exception:
            continue
    return []


def get_race_results(year: int, round_num: int) -> list[dict]:
    key = f"results_{year}_{round_num}"
    cached = _load_cache(key, max_age_hours=48)
    if cached:
        return cached
    data = _get(f"{JOLPICA}/{year}/{round_num}/results.json")
    races = data["MRData"]["RaceTable"]["Races"]
    result = races[0]["Results"] if races else []
    _save_cache(key, result)
    return result


def get_qualifying_results(year: int, round_num: int) -> list[dict]:
    key = f"qualifying_{year}_{round_num}"
    cached = _load_cache(key, max_age_hours=12)
    if cached:
        return cached
    data = _get(f"{JOLPICA}/{year}/{round_num}/qualifying.json")
    races = data["MRData"]["RaceTable"]["Races"]
    result = races[0]["QualifyingResults"] if races else []
    if result:
        _save_cache(key, result)
    return result


def get_historical_results(years_back: int = 6) -> list[dict]:
    """Aggregate race results across multiple seasons for model training."""
    current_year = datetime.now().year
    all_results = []
    for year in range(current_year - years_back, current_year):
        key = f"all_results_{year}"
        cached = _load_cache(key, max_age_hours=168)  # 1 week
        if cached:
            all_results.extend(cached)
            continue
        try:
            data = _get(f"{JOLPICA}/{year}/results.json?limit=500")
            races = data["MRData"]["RaceTable"]["Races"]
            year_results = []
            for race in races:
                for result in race.get("Results", []):
                    year_results.append({
                        "year": year,
                        "round": int(race["round"]),
                        "circuit_id": race["Circuit"]["circuitId"],
                        "driver_id": result["Driver"]["driverId"],
                        "constructor_id": result["Constructor"]["constructorId"],
                        "grid": int(result.get("grid", 20)),
                        "finish": int(result["position"]) if result.get("position") else 20,
                        "status": result.get("status", ""),
                        "points": float(result.get("points", 0)),
                    })
            _save_cache(key, year_results)
            all_results.extend(year_results)
            time.sleep(0.5)
        except Exception as e:
            print(f"  Warning: could not fetch {year} results: {e}")
    return all_results


def get_historical_qualifying(years_back: int = 6) -> list[dict]:
    """Aggregate qualifying results across multiple seasons for model training."""
    current_year = datetime.now().year
    all_quali = []
    for year in range(current_year - years_back, current_year):
        key = f"all_qualifying_{year}"
        cached = _load_cache(key, max_age_hours=168)
        if cached:
            all_quali.extend(cached)
            continue
        try:
            data = _get(f"{JOLPICA}/{year}/qualifying.json?limit=500")
            races = data["MRData"]["RaceTable"]["Races"]
            year_quali = []
            for race in races:
                for q in race.get("QualifyingResults", []):
                    year_quali.append({
                        "year": year,
                        "round": int(race["round"]),
                        "circuit_id": race["Circuit"]["circuitId"],
                        "driver_id": q["Driver"]["driverId"],
                        "constructor_id": q["Constructor"]["constructorId"],
                        "position": int(q["position"]),
                    })
            _save_cache(key, year_quali)
            all_quali.extend(year_quali)
            time.sleep(0.5)
        except Exception as e:
            print(f"  Warning: could not fetch {year} qualifying: {e}")
    return all_quali


def get_current_drivers() -> list[dict]:
    """Active drivers this season."""
    year = datetime.now().year
    key = f"drivers_{year}"
    cached = _load_cache(key, max_age_hours=48)
    if cached:
        return cached
    data = _get(f"{JOLPICA}/{year}/drivers.json")
    drivers = data["MRData"]["DriverTable"]["Drivers"]
    _save_cache(key, drivers)
    return drivers
