# Race Weekend — F1 Predictor

An automated Formula 1 prediction system that scrapes live race data, runs a machine-learning model, and emails qualifying + race winner predictions every Grand Prix morning.

## How it works

1. **Daily job** — Windows Task Scheduler triggers `main.py` at 8:00 AM every day.
2. **Data scraping** — Pulls current driver/constructor standings and race schedule from the [Jolpica F1 API](https://api.jolpi.ca) (Ergast-compatible).
3. **ML prediction** — Two separate Gradient Boosting models (scikit-learn) predict qualifying grid order and race finish positions, trained on 6 years of historical F1 data.
4. **Email** — On Grand Prix Sundays, sends a formatted HTML email with the top-10 predicted qualifying and race order to all configured recipients.

## Project structure

```
f1_predictor/
├── main.py               # Daily entry point
├── scraper.py            # Jolpica API client with local caching
├── predictor.py          # ML model training and inference
├── emailer.py            # HTML email builder + Gmail SMTP sender
├── train_model.py        # One-time model training script
├── setup_scheduler.ps1   # Registers Windows Task Scheduler job
├── requirements.txt      # Python dependencies
├── .env.example          # Credentials template
└── data/                 # Cached API responses + trained models (git-ignored)
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure credentials

Copy `.env.example` to `.env` and fill in your values:

```env
GMAIL_ADDRESS=your_gmail@gmail.com
GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
RECIPIENT_EMAIL=you@example.com
EXTRA_RECIPIENTS=friend@example.com,another@example.com
SEND_HOUR=8
```

To get a Gmail App Password: [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords) (requires 2-Step Verification enabled).

### 3. Train the models

Downloads 6 years of F1 race and qualifying data, then trains the models. Takes ~30 seconds.

```bash
python train_model.py
```

### 4. Register the daily scheduler (Windows)

Run PowerShell as Administrator:

```powershell
.\setup_scheduler.ps1
```

This creates a Task Scheduler job that runs `main.py` at 8:00 AM daily. The email is only sent on Grand Prix race days — all other days it runs silently and refreshes cached data.

## ML model

| Model | Target | Key features |
|-------|--------|-------------|
| Qualifying | Grid position | Driver recent quali form, circuit history, constructor pace |
| Race | Finish position | Grid position, recent race form, circuit win history, constructor pace |

Both models are `GradientBoostingRegressor` trained on results from 2019–2024. Retrain anytime with `python train_model.py` to incorporate the latest season data.

## Adding recipients

Add addresses to `EXTRA_RECIPIENTS` in `.env` (comma-separated):

```env
EXTRA_RECIPIENTS=friend@example.com,another@example.com
```

## Data sources

- [Jolpica F1 API](https://api.jolpi.ca) — race results, standings, qualifying, schedule
- [OpenF1 API](https://openf1.org) — real-time session data
