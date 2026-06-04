"""
Daily F1 prediction runner.
Scheduled via Windows Task Scheduler to run every morning.

Logic:
  - Always refresh standings data
  - If today is Grand Prix day → run full prediction + send email
  - Otherwise → silent update (keeps cached data fresh)
"""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from scraper import (
    get_driver_standings,
    get_constructor_standings,
    get_qualifying_results,
    get_next_race,
    is_race_day,
)
from predictor import models_exist, predict_qualifying, predict_race
from emailer import send_prediction_email

LOG_FILE = Path(__file__).parent / "data" / "f1_predictor.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def check_env() -> bool:
    missing = [k for k in ("GMAIL_ADDRESS", "GMAIL_APP_PASSWORD") if not os.environ.get(k)]
    if missing:
        log.error("Missing env vars: %s — set them in .env", missing)
        return False
    return True


def run() -> None:
    log.info("=== F1 Predictor daily run ===")

    if not check_env():
        sys.exit(1)

    if not models_exist():
        log.error("Models not trained. Run: python train_model.py")
        sys.exit(1)

    today_is_race, race = is_race_day()

    if not race:
        log.info("No upcoming race found. Season may be over.")
        return

    race_name = race.get("raceName", "Grand Prix")
    race_date = race.get("date", "")
    circuit_id = race["Circuit"]["circuitId"]
    round_num = int(race["round"])
    year = int(race["season"])

    log.info("Next race: %s on %s (circuit: %s)", race_name, race_date, circuit_id)

    # Refresh standings (cached 12h, so this is cheap on repeat runs)
    log.info("Fetching current standings …")
    driver_standings = get_driver_standings()
    constructor_standings = get_constructor_standings()
    log.info("  %d drivers in standings.", len(driver_standings))

    if not today_is_race:
        log.info("Today is not race day (%s). Standings refreshed, nothing to send.", race_date)
        return

    log.info("TODAY IS RACE DAY — generating predictions for %s", race_name)

    # Try to use actual qualifying results (available Saturday evening)
    actual_quali = None
    try:
        actual_quali = get_qualifying_results(year, round_num)
        if actual_quali:
            log.info("Actual qualifying results available (%d drivers).", len(actual_quali))
    except Exception as e:
        log.warning("Could not fetch qualifying results: %s", e)

    # Predict qualifying (ML model)
    log.info("Running qualifying prediction …")
    quali_preds = predict_qualifying(driver_standings, constructor_standings, circuit_id)

    # Predict race, using actual quali grid if available
    log.info("Running race prediction …")
    race_preds = predict_race(
        driver_standings,
        constructor_standings,
        circuit_id,
        qualifying_results=actual_quali if actual_quali else None,
        predicted_quali=quali_preds if not actual_quali else None,
    )

    log.info("Predicted winner: %s (%s)", race_preds[0]["driver_name"],
             race_preds[0]["constructor"])
    log.info("Predicted pole:   %s (%s)", quali_preds[0]["driver_name"],
             quali_preds[0]["constructor"])

    log.info("Sending email …")
    try:
        send_prediction_email(race, quali_preds, race_preds, actual_quali)
        log.info("Email sent successfully.")
    except Exception as e:
        log.error("Failed to send email: %s", e)
        raise


if __name__ == "__main__":
    run()
