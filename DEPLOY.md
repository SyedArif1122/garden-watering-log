# Put Mizan online (free)

After this, Mizan is a web link you open on your phone or computer. Nothing to install, no
files to add, no scripts to run. The morning briefing arrives on its own every weekday.

You need two free accounts: **GitHub** (stores the files) and **Streamlit Community Cloud**
(runs the app). About 20 minutes, once.

## 1. Put the files on GitHub

1. Sign up at github.com.
2. Click **+** (top right) → **New repository**. Name it `mizan`, choose **Private**, click
   **Create repository**.
3. On the new page click **uploading an existing file**. Unzip `mizan-v3.zip` on your computer,
   open the `mizan-v3` folder, select everything inside it (including the `.streamlit` and
   `.github` folders) and drag it into the page. Click **Commit changes**.

   Hidden folders: on Windows, File Explorer → View → Show → Hidden items. On a Mac, press
   Cmd + Shift + . in Finder. If GitHub's upload skips a folder, use **Add file → Create new
   file** and type the path, e.g. `.github/workflows/briefing.yml`, then paste its contents.

## 2. Start the app on Streamlit Community Cloud

1. Go to share.streamlit.io and **Continue with GitHub**. Allow access to your `mizan` repository.
2. Click **Create app** → **Deploy a public app from GitHub** (the repository itself stays private).
   - Repository: `your-name/mizan`
   - Branch: `main`
   - Main file path: `app.py`
3. Open **Advanced settings → Secrets** and paste the contents of `.streamlit/secrets.toml.example`,
   filling in your values. **Always set `MIZAN_PASSWORD`**: it's the PIN that stops strangers
   using your app (and your AI credits) if they find the link.
4. Click **Deploy**. The first start takes a few minutes. You get a link like
   `https://your-name-mizan.streamlit.app`. Add it to your phone's home screen.

Changing a file later: edit it on GitHub (pencil icon) or upload a new version; the app updates
itself within a minute or two.

## 3. Install it on your phone, with notifications

**App icon:** open your Mizan link on the phone. Android (Chrome): **⋮ → Add to Home screen**.
iPhone (Safari): **Share → Add to Home Screen**. Mizan now opens from its own icon, full screen.

**Notifications in the notification bar** (free, no account, no API key):

1. Install **ntfy** from the Play Store or App Store.
2. Tap **+** and subscribe to a private topic name, e.g. `mizan-3f9a1c7e2b` (the Today screen
   suggests one). Treat it like a password: anyone who knows it could read your notifications.
3. Add two secrets, both in Streamlit (step 2.3) and in GitHub (step 4.1):
   `NTFY_TOPIC` = your topic, `MIZAN_APP_URL` = your Mizan link.
4. Test: Today → Get Mizan on your phone → **Send a test notification**.

The morning report (today's signals with entry, take profit and stop loss, the market timing clock,
news, stocks ready to buy, patterns about to break, dip-buy orders, what to avoid) and every price alert then arrive as notifications. Tap one to read it in full;
**Open Mizan** opens the app. Urgent alerts (target or stop hit) use the highest priority.

## 4. Morning and evening briefings on autopilot (GitHub Actions)

The file `.github/workflows/briefing.yml` runs the morning briefing at 08:30 and the evening
briefing at 16:30 Pakistan time, Monday to Friday, on GitHub's computers, and sends them to you.
Your computer can be off. The last scan is kept between runs, so the evening briefing can check how
the morning's plans did.

1. In your GitHub repository: **Settings → Secrets and variables → Actions → New repository secret**.
   Add the ones you use: `NTFY_TOPIC` and `MIZAN_APP_URL` (phone notifications),
   `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` (Telegram) and/or `CALLMEBOT_PHONE`,
   `CALLMEBOT_APIKEY` (WhatsApp).
2. **Actions** tab → if asked, click **I understand my workflows, go ahead and enable them**.
3. Test it now: **Actions → Morning and evening briefing → Run workflow** (choose morning or evening). Within a few minutes the message
   should arrive. If it doesn't, click the run to see what went wrong.

To scan **every Shariah stock** (KMI All Share, about 280) instead of KMI-30: **Settings → Secrets and
variables → Actions → Variables tab → New repository variable**, name `MIZAN_UNIVERSE`, value
`KMIALLSHR`, or `ALL` for every PSX stock labelled Shariah / Non-Shariah. The run then takes longer.

Optional variables too: `MIZAN_PROFIT_GOAL` (e.g. `500`: quick-trade TP sized for a PKR 500 profit
after costs, listing only realistic ones) and `MIZAN_CAPITAL` (amount per trade, default `100000`).

To change the times, edit the two `cron` lines in `briefing.yml` (if you change the evening one,
change the same text in the `KIND:` line too). The time is in UTC, which is
Pakistan time minus 5 hours (`30 3` = 08:30 PKT, `0 4` = 09:00 PKT). GitHub sometimes starts
scheduled runs 5 to 20 minutes late, which is why the default is half an hour before the open.

## 5. Scalp alerts on your phone (crypto, optional)

The file `.github/workflows/scalp.yml` checks the coin list on intraday candles and sends each NEW
scalp signal (entry, TP, SL, size, valid-until time) to your phone. It is **off** until you switch it on.

1. **Settings → Secrets and variables → Actions → Variables tab → New repository variable**: name
   `MIZAN_SCALP`, value `on`. Delete the variable to switch it off.
2. It then runs once an hour on 1-hour candles. Optional variables: `MIZAN_SCALP_AMOUNT` (USD per
   scalp, default `1000`) and `MIZAN_SCALP_INTERVAL` (`1h`, `15m` or `5m`).
3. Test it now: **Actions → Scalp alerts (crypto) → Run workflow**.

**For 15-minute alerts, use your own computer.** Running every 15 minutes on GitHub would use up a
private repository's free monthly minutes (check your plan's allowance). Schedule this command every
15 minutes instead, with the same secrets in the environment:

    python briefing.py --scalp --interval 15m --only-new --send

Windows: Task Scheduler → Create Task → Triggers: Daily, *Repeat task every 15 minutes*. Mac / Linux:
`crontab -e` and add `2-59/15 * * * * cd /path/to/mizan-v3 && python briefing.py --scalp --interval 15m --only-new --send`.
A scalp signal is only good for two candles (30 minutes on 15m), so it is worth acting on only if you
see the notification straight away.

## 6. Pre-move alerts on your phone (crypto, optional, v4.2)

The file `.github/workflows/premove.yml` checks every Binance spot USDT coin for coins that are **loading up
before a move** (squeeze, quiet accumulation, volume waking up, tight base, plus Binance announcements and
CoinGecko trending) and sends each coin once when it turns READY or BREAKING OUT, with the breakout level and the
"wrong below" level. It is **off** until you switch it on.

1. **Settings → Secrets and variables → Actions → Variables tab → New repository variable**: name
   `MIZAN_PREMOVE`, value `on`. Delete the variable to switch it off.
2. Optional variable `MIZAN_PREMOVE_MIN_SCORE` (default `60`): only coins at or above this Loading score.
   Optional secret `COINGECKO_API_KEY` (free Demo key from coingecko.com) for steadier trending data.
3. Test it now: **Actions → Pre-move alerts (crypto) → Run workflow** (sends every ready coin, not only new ones).

It runs hourly. For every 15 minutes, schedule this on your own computer with the same secrets:

    python briefing.py --premove --send

(`crontab -e`: `4-59/15 * * * * cd /path/to/mizan && python briefing.py --premove --send`.)

Note: GitHub's runners are in the US. Binance's price data host (`data-api.binance.vision`) works from there,
but the Binance announcements page may be blocked from US addresses. If so, the message ends with
"(Binance announcements unavailable)" and everything else still works; running it on your own computer avoids this.

## 7. Pro signal alerts on your phone (all markets, optional, v4.3)

The file `.github/workflows/pro.yml` runs the **7-gate Pro signals** (the 🎯 Pro signals tab) on a list, writes
every PRO BUY / WATCH into the signal journal, grades older signals against what the price did, and sends each
**new PRO BUY** once. It is **off** until you switch it on.

1. **Variables tab → New repository variable**: name `MIZAN_PRO`, value `on`.
2. Optional variable `MIZAN_PRO_LIST`: `BINANCE_ALL` (default, crypto coins), `EVERYTHING` (crypto + US stocks
   + gold), `BSTOCKS` (US stocks on Binance), `GOLD`, `MOVERS` or `PSX` (uses the briefing's PSX universe).
3. Test it: **Actions → Pro signal alerts → Run workflow**.

It runs at 00:20 UTC (after the daily candle closes) and 14:20 UTC on weekdays (US market open). On your own
computer: `python briefing.py --pro EVERYTHING --send` (add `--watch` to also get WATCH signals, `--max 300` to
scan more symbols).

Note: bStocks are not offered to US residents, and GitHub's runners are in the US. If Binance refuses the
bStock price requests from there, those symbols are skipped (shown as failed) and the coins and gold still work.
Running it on your own computer avoids this.

## 8. Open-trade alerts (break-even, profit lock, pump rule; optional, v4.4)

`.github/workflows/manage.yml` checks the filled Pro signals every hour and sends ACT NOW / RAISE STOP when a
stop should move up or a pump should be sold into. Variable `MIZAN_MANAGE` = `on` (needs `pro.yml` on too: it
shares its journal). For the trades in YOUR Portfolio tab, run on your computer, ideally every 15 minutes:

    python briefing.py --manage --send

## 9. Daily trade tickets on your phone (crypto, optional, v4.13)

Right after the Binance daily candle closes, the workflow `tickets.yml` makes a ticket for every coin in your list
and sends the BUY / BUY SMALL tickets: the order for the open, the chase cap, the stop, T1 / T2, the exit level,
the time exit and the size.

1. Repository → **Settings → Secrets and variables → Actions → Variables** → New repository variable:
   `MIZAN_TICKETS` = `on`.
2. Optional variables: `MIZAN_TICKETS_LIST` (default `MAJOR`; or `BINANCE_ALL`, `BSTOCKS`, `GOLD`, `EVERYTHING`),
   `MIZAN_TICKETS_ACCOUNT` (your account size, default 1000), `MIZAN_TICKETS_RISK` (max % per trade, default 1).
3. It uses the same message secrets as the briefing. Test it with **Actions → Trade tickets → Run workflow**.

On your own computer: `python tickets.py --list MAJOR --send --record`, and later `python tickets.py --grade`.

## Good to know

- **The app sleeps when nobody uses it** for a while. Opening the link wakes it in about a
  minute. The GitHub briefing doesn't depend on the app, so it still arrives.
- **Price alerts** (target, stop, dip reached, pattern breakout) are checked by the app itself, so
  they only run while the app is awake, and the free hosting forgets them when it restarts.
  For alerts that never sleep, run the app on a small always-on server instead (a basic
  cloud server costs a few dollars a month); the same files work there with
  `streamlit run app.py`.
- **Why not a Play Store app?** A store app would still need a server running Mizan, plus a
  developer account and store review. The home-screen icon + ntfy gives the same result (an icon,
  real notifications, tap to open) for free, and updates instantly when you change a file.
- **Settings typed into the app** (briefing time, Telegram details typed in the Day & swing tab)
  are lost when the free app restarts. Put anything permanent in **Secrets** (step 2.3) and the
  briefing time in `briefing.yml`.
- **Data from overseas servers:** both Streamlit Cloud and GitHub run outside Pakistan. Crypto
  data already has fallbacks for blocked regions. If PSX prices fail to load online, the error
  will say so; tell me and we'll add another source.
