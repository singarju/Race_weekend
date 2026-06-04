"""
F1 ML predictor: trains separate GradientBoosting models for
qualifying and race finish position using Jolpica historical data.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

MODEL_DIR = Path(__file__).parent / "data"
RACE_MODEL_PATH = MODEL_DIR / "model_race.joblib"
QUALI_MODEL_PATH = MODEL_DIR / "model_quali.joblib"
META_PATH = MODEL_DIR / "model_meta.json"


# ── feature engineering ────────────────────────────────────────────────────


def _rolling_avg(df: pd.DataFrame, group_cols: list, value_col: str,
                 window: int, new_col: str) -> pd.DataFrame:
    """Per-group rolling mean (shift(1) to avoid leakage)."""
    df = df.sort_values(["year", "round"])
    df[new_col] = (
        df.groupby(group_cols)[value_col]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )
    return df


def build_race_features(results: list[dict],
                        quali: list[dict],
                        driver_standings: list[dict],
                        constructor_standings: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    if df.empty:
        return df

    df["year"] = df["year"].astype(int)
    df["round"] = df["round"].astype(int)
    df["grid"] = df["grid"].astype(int).clip(1, 20)
    df["finish"] = df["finish"].astype(int).clip(1, 20)
    df["dnf"] = (~df["status"].str.startswith("Finished")).astype(int)

    # rolling recent form per driver (last 5 races)
    df = _rolling_avg(df, ["driver_id"], "finish", 5, "driver_recent_avg_finish")
    df = _rolling_avg(df, ["driver_id", "circuit_id"], "finish", 10, "driver_circuit_avg_finish")
    df = _rolling_avg(df, ["constructor_id"], "finish", 5, "constructor_recent_avg_finish")

    # circuit win rate per driver
    wins = df[df["finish"] == 1].groupby(["driver_id", "circuit_id"]).size().rename("driver_circuit_wins")
    df = df.merge(wins.reset_index(), on=["driver_id", "circuit_id"], how="left")
    df["driver_circuit_wins"] = df["driver_circuit_wins"].fillna(0)

    # encode categoricals
    le_driver = LabelEncoder()
    le_circuit = LabelEncoder()
    le_constructor = LabelEncoder()
    df["driver_enc"] = le_driver.fit_transform(df["driver_id"])
    df["circuit_enc"] = le_circuit.fit_transform(df["circuit_id"])
    df["constructor_enc"] = le_constructor.fit_transform(df["constructor_id"])

    return df, le_driver, le_circuit, le_constructor


def build_quali_features(quali: list[dict]) -> tuple:
    df = pd.DataFrame(quali)
    if df.empty:
        return df, None, None, None

    df["year"] = df["year"].astype(int)
    df["round"] = df["round"].astype(int)
    df["position"] = df["position"].astype(int).clip(1, 20)

    df = _rolling_avg(df, ["driver_id"], "position", 5, "driver_recent_avg_quali")
    df = _rolling_avg(df, ["driver_id", "circuit_id"], "position", 10, "driver_circuit_avg_quali")
    df = _rolling_avg(df, ["constructor_id"], "position", 5, "constructor_recent_avg_quali")

    le_driver = LabelEncoder()
    le_circuit = LabelEncoder()
    le_constructor = LabelEncoder()
    df["driver_enc"] = le_driver.fit_transform(df["driver_id"])
    df["circuit_enc"] = le_circuit.fit_transform(df["circuit_id"])
    df["constructor_enc"] = le_constructor.fit_transform(df["constructor_id"])

    return df, le_driver, le_circuit, le_constructor


# ── training ───────────────────────────────────────────────────────────────


def train(results: list[dict], quali: list[dict]) -> None:
    print("Training qualifying model …")
    df_q, le_d_q, le_c_q, le_con_q = build_quali_features(quali)
    if not df_q.empty:
        feat_q = ["driver_enc", "circuit_enc", "constructor_enc",
                  "driver_recent_avg_quali", "driver_circuit_avg_quali",
                  "constructor_recent_avg_quali"]
        X_q = df_q[feat_q].fillna(10)
        y_q = df_q["position"]
        model_q = GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                            learning_rate=0.05, random_state=42)
        model_q.fit(X_q, y_q)
        joblib.dump(model_q, QUALI_MODEL_PATH)
        print(f"  Qualifying model trained on {len(df_q)} rows.")

    print("Training race model …")
    out = build_race_features(results, quali, [], [])
    if isinstance(out, tuple):
        df_r, le_d_r, le_c_r, le_con_r = out
    else:
        print("  No race data."); return

    feat_r = ["driver_enc", "circuit_enc", "constructor_enc", "grid",
              "driver_recent_avg_finish", "driver_circuit_avg_finish",
              "constructor_recent_avg_finish", "driver_circuit_wins"]
    X_r = df_r[feat_r].fillna(10)
    y_r = df_r["finish"]
    model_r = GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                        learning_rate=0.05, random_state=42)
    model_r.fit(X_r, y_r)
    joblib.dump(model_r, RACE_MODEL_PATH)
    print(f"  Race model trained on {len(df_r)} rows.")

    meta = {
        "race_drivers": le_d_r.classes_.tolist(),
        "race_circuits": le_c_r.classes_.tolist(),
        "race_constructors": le_con_r.classes_.tolist(),
        "quali_drivers": le_d_q.classes_.tolist() if not df_q.empty else [],
        "quali_circuits": le_c_q.classes_.tolist() if not df_q.empty else [],
        "quali_constructors": le_con_q.classes_.tolist() if not df_q.empty else [],
        "race_results": results,
        "qualifying_results": quali,
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f)
    print("Models saved.")


def models_exist() -> bool:
    return RACE_MODEL_PATH.exists() and QUALI_MODEL_PATH.exists() and META_PATH.exists()


# ── prediction ─────────────────────────────────────────────────────────────


def _safe_encode(value: str, classes: list) -> int:
    if value in classes:
        return classes.index(value)
    return len(classes)  # unknown → out-of-range index → model sees unseen value


def _driver_stats(driver_id: str, circuit_id: str,
                  results: list[dict], quali: list[dict]) -> dict:
    """Compute features for a driver at a specific circuit from historical data."""
    driver_races = [r for r in results if r["driver_id"] == driver_id]
    circuit_races = [r for r in driver_races if r["circuit_id"] == circuit_id]
    recent = sorted(driver_races, key=lambda r: (r["year"], r["round"]))[-5:]

    driver_recent_avg_finish = (
        np.mean([r["finish"] for r in recent]) if recent else 12.0
    )
    driver_circuit_avg_finish = (
        np.mean([r["finish"] for r in circuit_races]) if circuit_races else driver_recent_avg_finish
    )
    driver_circuit_wins = sum(1 for r in circuit_races if r["finish"] == 1)

    driver_quali = [q for q in quali if q["driver_id"] == driver_id]
    circuit_quali = [q for q in driver_quali if q["circuit_id"] == circuit_id]
    recent_quali = sorted(driver_quali, key=lambda q: (q["year"], q["round"]))[-5:]

    driver_recent_avg_quali = (
        np.mean([q["position"] for q in recent_quali]) if recent_quali else 10.0
    )
    driver_circuit_avg_quali = (
        np.mean([q["position"] for q in circuit_quali]) if circuit_quali else driver_recent_avg_quali
    )
    return {
        "driver_recent_avg_finish": driver_recent_avg_finish,
        "driver_circuit_avg_finish": driver_circuit_avg_finish,
        "driver_circuit_wins": driver_circuit_wins,
        "driver_recent_avg_quali": driver_recent_avg_quali,
        "driver_circuit_avg_quali": driver_circuit_avg_quali,
    }


def _constructor_stats(constructor_id: str, results: list[dict], quali: list[dict]) -> dict:
    con_races = [r for r in results if r["constructor_id"] == constructor_id]
    recent = sorted(con_races, key=lambda r: (r["year"], r["round"]))[-10:]
    constructor_recent_avg_finish = (
        np.mean([r["finish"] for r in recent]) if recent else 10.0
    )
    con_quali = [q for q in quali if q["constructor_id"] == constructor_id]
    recent_q = sorted(con_quali, key=lambda q: (q["year"], q["round"]))[-10:]
    constructor_recent_avg_quali = (
        np.mean([q["position"] for q in recent_q]) if recent_q else 10.0
    )
    return {
        "constructor_recent_avg_finish": constructor_recent_avg_finish,
        "constructor_recent_avg_quali": constructor_recent_avg_quali,
    }


def predict_qualifying(driver_standings: list[dict],
                       constructor_standings: list[dict],
                       circuit_id: str) -> list[dict]:
    """Predict qualifying order for all current drivers."""
    if not models_exist():
        raise RuntimeError("Models not trained. Run train_model.py first.")

    model_q = joblib.load(QUALI_MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)

    results = meta["race_results"]
    quali = meta["qualifying_results"]
    q_drivers = meta["quali_drivers"]
    q_circuits = meta["quali_circuits"]
    q_constructors = meta["quali_constructors"]

    rows = []
    for entry in driver_standings:
        driver_id = entry["Driver"]["driverId"]
        constructor_id = entry["Constructors"][0]["constructorId"]
        stats = _driver_stats(driver_id, circuit_id, results, quali)
        con_stats = _constructor_stats(constructor_id, results, quali)

        row = {
            "driver_id": driver_id,
            "driver_name": f"{entry['Driver']['givenName']} {entry['Driver']['familyName']}",
            "constructor": entry["Constructors"][0]["name"],
            "driver_enc": _safe_encode(driver_id, q_drivers),
            "circuit_enc": _safe_encode(circuit_id, q_circuits),
            "constructor_enc": _safe_encode(constructor_id, q_constructors),
            **stats,
            **con_stats,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    feat = ["driver_enc", "circuit_enc", "constructor_enc",
            "driver_recent_avg_quali", "driver_circuit_avg_quali",
            "constructor_recent_avg_quali"]
    df["predicted_quali_pos"] = model_q.predict(df[feat].fillna(10))
    df = df.sort_values("predicted_quali_pos").reset_index(drop=True)
    df["predicted_grid"] = range(1, len(df) + 1)
    return df.to_dict("records")


def predict_race(driver_standings: list[dict],
                 constructor_standings: list[dict],
                 circuit_id: str,
                 qualifying_results: list[dict] | None = None,
                 predicted_quali: list[dict] | None = None) -> list[dict]:
    """Predict race finish positions."""
    if not models_exist():
        raise RuntimeError("Models not trained. Run train_model.py first.")

    model_r = joblib.load(RACE_MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)

    results = meta["race_results"]
    quali = meta["qualifying_results"]
    r_drivers = meta["race_drivers"]
    r_circuits = meta["race_circuits"]
    r_constructors = meta["race_constructors"]

    # build grid map: driver_id → grid position
    grid_map = {}
    if qualifying_results:
        for q in qualifying_results:
            grid_map[q["Driver"]["driverId"]] = int(q["position"])
    elif predicted_quali:
        for q in predicted_quali:
            grid_map[q["driver_id"]] = q["predicted_grid"]

    rows = []
    for entry in driver_standings:
        driver_id = entry["Driver"]["driverId"]
        constructor_id = entry["Constructors"][0]["constructorId"]
        stats = _driver_stats(driver_id, circuit_id, results, quali)
        con_stats = _constructor_stats(constructor_id, results, quali)
        grid = grid_map.get(driver_id, int(entry["position"]))

        row = {
            "driver_id": driver_id,
            "driver_name": f"{entry['Driver']['givenName']} {entry['Driver']['familyName']}",
            "constructor": entry["Constructors"][0]["name"],
            "championship_pos": int(entry["position"]),
            "driver_enc": _safe_encode(driver_id, r_drivers),
            "circuit_enc": _safe_encode(circuit_id, r_circuits),
            "constructor_enc": _safe_encode(constructor_id, r_constructors),
            "grid": grid,
            **stats,
            **con_stats,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    feat = ["driver_enc", "circuit_enc", "constructor_enc", "grid",
            "driver_recent_avg_finish", "driver_circuit_avg_finish",
            "constructor_recent_avg_finish", "driver_circuit_wins"]
    df["predicted_finish"] = model_r.predict(df[feat].fillna(10))
    df = df.sort_values("predicted_finish").reset_index(drop=True)
    df["predicted_position"] = range(1, len(df) + 1)
    return df.to_dict("records")
