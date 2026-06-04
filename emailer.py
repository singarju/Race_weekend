"""Send F1 prediction email via Gmail SMTP."""
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


PODIUM = ["🥇", "🥈", "🥉"]
FLAG = "🏁"
TEAM_COLORS = {
    "Red Bull": "#1e41ff",
    "Ferrari": "#dc0000",
    "Mercedes": "#00d2be",
    "McLaren": "#ff8000",
    "Aston Martin": "#006f62",
    "Alpine": "#0090ff",
    "Williams": "#005aff",
    "Racing Bulls": "#2b4562",
    "Kick Sauber": "#900000",
    "Haas": "#b6babd",
}


def _team_color(constructor: str) -> str:
    for name, color in TEAM_COLORS.items():
        if name.lower() in constructor.lower():
            return color
    return "#e10600"


def _podium_rows(predictions: list[dict], pos_key: str) -> str:
    rows = ""
    for i, p in enumerate(predictions[:10]):
        medal = PODIUM[i] if i < 3 else f"P{i+1}"
        color = _team_color(p["constructor"])
        rows += f"""
        <tr>
          <td style="padding:8px 12px;font-weight:bold;font-size:16px">{medal}</td>
          <td style="padding:8px 12px">
            <span style="display:inline-block;width:4px;height:20px;
                         background:{color};border-radius:2px;
                         vertical-align:middle;margin-right:8px"></span>
            <strong>{p["driver_name"]}</strong>
          </td>
          <td style="padding:8px 12px;color:#666">{p["constructor"]}</td>
        </tr>"""
    return rows


def build_email_html(race: dict,
                     quali_preds: list[dict],
                     race_preds: list[dict],
                     quali_actual: list[dict] | None = None) -> str:
    race_name = race.get("raceName", "Grand Prix")
    circuit = race.get("Circuit", {}).get("circuitName", "")
    location = race.get("Circuit", {}).get("Location", {})
    country = location.get("country", "")
    race_date = race.get("date", "")

    winner_name = race_preds[0]["driver_name"] if race_preds else "Unknown"
    winner_team = race_preds[0]["constructor"] if race_preds else ""
    pole_name = quali_preds[0]["driver_name"] if quali_preds else "Unknown"

    quali_source = "Qualifying Results" if quali_actual else "Predicted Qualifying"
    quali_rows = _podium_rows(quali_preds, "predicted_grid")
    race_rows = _podium_rows(race_preds, "predicted_position")

    return f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"></head>
<body style="margin:0;padding:0;background:#f5f5f5;font-family:'Segoe UI',Arial,sans-serif">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#f5f5f5;padding:30px 0">
<tr><td align="center">
<table width="600" cellpadding="0" cellspacing="0"
       style="background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 2px 12px rgba(0,0,0,.1)">

  <!-- Header -->
  <tr>
    <td style="background:linear-gradient(135deg,#e10600,#ff0000);padding:30px;text-align:center">
      <div style="font-size:40px">{FLAG}</div>
      <h1 style="margin:8px 0;color:#fff;font-size:24px">{race_name}</h1>
      <p style="margin:4px 0;color:rgba(255,255,255,.85);font-size:14px">
        {circuit} &bull; {country} &bull; {race_date}
      </p>
    </td>
  </tr>

  <!-- Headline -->
  <tr>
    <td style="padding:24px 30px 0">
      <div style="background:#fff8f8;border-left:4px solid #e10600;
                  border-radius:6px;padding:16px 20px">
        <p style="margin:0;font-size:13px;color:#999;text-transform:uppercase;
                  letter-spacing:1px">Predicted Race Winner</p>
        <p style="margin:6px 0 0;font-size:28px;font-weight:700;color:#e10600">
          {winner_name}
        </p>
        <p style="margin:2px 0 0;font-size:14px;color:#666">{winner_team}</p>
      </div>
    </td>
  </tr>

  <!-- Qualifying -->
  <tr>
    <td style="padding:24px 30px 0">
      <h2 style="margin:0 0 12px;font-size:16px;color:#333;
                 border-bottom:2px solid #f0f0f0;padding-bottom:8px">
        🕐 {quali_source}
      </h2>
      <table width="100%" cellpadding="0" cellspacing="0"
             style="border-collapse:collapse">
        <tr style="background:#f9f9f9">
          <th style="padding:8px 12px;text-align:left;font-size:12px;
                     color:#999;text-transform:uppercase"></th>
          <th style="padding:8px 12px;text-align:left;font-size:12px;
                     color:#999;text-transform:uppercase">Driver</th>
          <th style="padding:8px 12px;text-align:left;font-size:12px;
                     color:#999;text-transform:uppercase">Team</th>
        </tr>
        {quali_rows}
      </table>
    </td>
  </tr>

  <!-- Race -->
  <tr>
    <td style="padding:24px 30px 30px">
      <h2 style="margin:0 0 12px;font-size:16px;color:#333;
                 border-bottom:2px solid #f0f0f0;padding-bottom:8px">
        🏆 Predicted Race Finish
      </h2>
      <table width="100%" cellpadding="0" cellspacing="0"
             style="border-collapse:collapse">
        <tr style="background:#f9f9f9">
          <th style="padding:8px 12px;text-align:left;font-size:12px;
                     color:#999;text-transform:uppercase"></th>
          <th style="padding:8px 12px;text-align:left;font-size:12px;
                     color:#999;text-transform:uppercase">Driver</th>
          <th style="padding:8px 12px;text-align:left;font-size:12px;
                     color:#999;text-transform:uppercase">Team</th>
        </tr>
        {race_rows}
      </table>
    </td>
  </tr>

  <!-- Footer -->
  <tr>
    <td style="background:#f9f9f9;padding:16px 30px;text-align:center;
               border-top:1px solid #eee">
      <p style="margin:0;font-size:12px;color:#aaa">
        F1 Predictor &bull; ML-powered predictions using historical race data
      </p>
      <p style="margin:6px 0 0;font-size:12px">
        <a href="https://github.com/singarju/Race_weekend"
           style="color:#e10600;text-decoration:none">
          github.com/singarju/Race_weekend
        </a>
      </p>
    </td>
  </tr>

</table>
</td></tr>
</table>
</body>
</html>"""


def send_prediction_email(race: dict,
                          quali_preds: list[dict],
                          race_preds: list[dict],
                          quali_actual: list[dict] | None = None) -> None:
    gmail_addr = os.environ["GMAIL_ADDRESS"]
    app_password = os.environ["GMAIL_APP_PASSWORD"]

    primary = os.environ.get("RECIPIENT_EMAIL", gmail_addr)
    extra = [e.strip() for e in os.environ.get("EXTRA_RECIPIENTS", "").split(",") if e.strip()]
    recipients = [primary] + extra

    race_name = race.get("raceName", "Grand Prix")
    winner = race_preds[0]["driver_name"] if race_preds else "Unknown"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"F1 Predictions: {race_name} - Predicted Winner: {winner}"
    msg["From"] = f"F1 Predictor <{gmail_addr}>"
    msg["To"] = ", ".join(recipients)

    html = build_email_html(race, quali_preds, race_preds, quali_actual)
    msg.attach(MIMEText(html, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(gmail_addr, app_password)
        server.sendmail(gmail_addr, recipients, msg.as_string())

    print(f"Email sent to {recipients}: {race_name} - winner: {winner}")
