"""
One-time script: download historical F1 data and train the ML models.
Run this once before the daily job, and again periodically to retrain.

Usage:
    python train_model.py
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from scraper import get_historical_results, get_historical_qualifying
from predictor import train

YEARS_BACK = 6  # use last 6 seasons for training


def main():
    print(f"Fetching {YEARS_BACK} years of race results (may take ~30s) …")
    results = get_historical_results(years_back=YEARS_BACK)
    print(f"  {len(results)} race entries fetched.")

    print(f"Fetching {YEARS_BACK} years of qualifying results …")
    quali = get_historical_qualifying(years_back=YEARS_BACK)
    print(f"  {len(quali)} qualifying entries fetched.")

    if not results:
        print("ERROR: No race results fetched. Check your internet connection.")
        sys.exit(1)

    train(results, quali)
    print("\nDone! Models are ready. You can now run main.py.")


if __name__ == "__main__":
    main()
