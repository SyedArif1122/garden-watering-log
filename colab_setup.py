# ===== Mizan v3 (PSX Shariah + Crypto): one-click setup for Google Colab =====
# Paste this whole cell into Colab and press Run. Upload mizan-v3.zip when asked.
#
# Optional Colab Secrets (key icon in the left bar, turn on "Notebook access"):
#   ANTHROPIC_API_KEY or OPENAI_API_KEY  -> switches on the AI analyst
#   BINANCE_TESTNET_API_KEY + BINANCE_TESTNET_API_SECRET -> Binance Spot Testnet orders
#   BINANCE_API_KEY + BINANCE_API_SECRET -> optional live Spot keys (live mode stays locked by default)
#   BINANCE_LIVE_TRADING = "true" -> explicit live-trading enable flag (also confirm in the app)
#   MIZAN_PASSWORD                       -> your own access PIN for the public link
#   CALLMEBOT_USER (your Telegram @username) -> phone CALL when a target/stop is hit
#   TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID    -> Telegram message alerts
#   CALLMEBOT_PHONE + CALLMEBOT_APIKEY       -> WhatsApp message alerts
import os, sys, re, glob, time, shutil, zipfile, secrets, platform, subprocess, urllib.request

PORT = 8501
WORK = "/content/mizan_app"
CLOUDFLARED = "/content/cloudflared"
ST_LOG, TUN_LOG = "/content/streamlit.log", "/content/tunnel.log"

def step(msg): print(f"\n▶ {msg}", flush=True)
def fail(msg): raise SystemExit(f"❌ {msg}")
def tail(path, n=2500):
    try: return open(path, errors="replace").read()[-n:]
    except OSError: return "(no log yet)"
def http_ok(url, timeout=4):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        return urllib.request.urlopen(req, timeout=timeout).status == 200
    except Exception:
        return False

# 1. Upload and extract ------------------------------------------------------
os.makedirs("/content", exist_ok=True)
os.chdir("/content")
step("Choose your zip file (any name is fine). Press Cancel to reuse the last upload.")
zip_name = None
try:
    from google.colab import files
    uploaded = files.upload()
    zip_name = next((n for n in uploaded if n.lower().endswith(".zip")), None)
    if uploaded and not zip_name:
        fail("That wasn't a .zip file. Run the cell again and choose the zip.")
except SystemExit:
    raise
except Exception:
    pass                                   # upload cancelled or widget unavailable

if zip_name:
    shutil.rmtree(WORK, ignore_errors=True)
    try:
        with zipfile.ZipFile(zip_name) as z:
            root = os.path.realpath(WORK)
            for m in z.namelist():         # refuse files that try to escape the folder
                if not (os.path.realpath(os.path.join(root, m)) + os.sep).startswith(root + os.sep):
                    fail(f"Unsafe path inside the zip: {m}")
            z.extractall(WORK)
    except zipfile.BadZipFile:
        fail("The zip file is damaged. Download it again and retry.")
elif not os.path.isdir(WORK):
    fail("No zip uploaded yet. Run the cell again and choose the zip.")
else:
    print("ℹ️ No new upload, reusing the files from last time.")

found = sorted(glob.glob(f"{WORK}/**/app.py", recursive=True), key=len)
if not found:
    fail("app.py not found inside the zip. Re-download the original zip and try again.")
APP_DIR = os.path.dirname(found[0])
missing = [f for f in ("engine.py", "data.py", "candles.py", "learn.py", "daytrade.py", "alerts.py", "board.py", "briefing.py", "signals.py", "scalp.py", "calls.py",
                        "binance_spot.py", "dashboard.py", "portfolio.py", "requirements.txt") if not os.path.exists(f"{APP_DIR}/{f}")]
if missing:
    fail(f"The zip is missing {', '.join(missing)}. Make sure you uploaded mizan-v3.zip.")
print("✅ Extracted to", APP_DIR)

# 2. Install libraries (skipped when this runtime already has them; retries once) --------
import hashlib
PIP_MARK = "/content/.mizan_libs_ok"
req_hash = hashlib.sha256(open(f"{APP_DIR}/requirements.txt", "rb").read()).hexdigest()
if os.path.exists(PIP_MARK) and open(PIP_MARK).read().strip() == req_hash:
    print("\n✅ Libraries already installed (skipped, saves about a minute)")
else:
    step("Installing libraries (about 1 minute, only the first time)…")
    for attempt in (1, 2):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                            "-r", f"{APP_DIR}/requirements.txt"], capture_output=True, text=True)
        if r.returncode == 0:
            break
        if attempt == 2:
            print(r.stderr[-2500:])
            fail("Install failed (see the message above).")
        print("  …retrying install")
        time.sleep(3)
    open(PIP_MARK, "w").write(req_hash)
    print("✅ Libraries installed")

# 3. Secrets: AI keys and access PIN -------------------------------------------
step("Checking Colab Secrets…")
loaded = []
for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MIZAN_PASSWORD", "TELEGRAM_BOT_TOKEN",
             "TELEGRAM_CHAT_ID", "CALLMEBOT_USER", "CALLMEBOT_PHONE", "CALLMEBOT_APIKEY",
             "BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_API_SECRET",
             "BINANCE_API_KEY", "BINANCE_API_SECRET", "BINANCE_LIVE_TRADING"):

    try:
        from google.colab import userdata
        val = userdata.get(name)
        if val and val.strip():
            os.environ[name] = val.strip()
            loaded.append(name)
    except Exception:
        pass
has_ai = any(k in loaded for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"))
phone = [k for k in loaded if k.startswith(("TELEGRAM", "CALLMEBOT"))]
binance_testnet = all(k in loaded for k in ("BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_API_SECRET"))
binance_live = all(k in loaded for k in ("BINANCE_API_KEY", "BINANCE_API_SECRET"))
if phone:
    print("✅ Phone alert settings loaded:", ", ".join(phone))
if binance_testnet:
    print("✅ Binance Spot Testnet credentials loaded (recommended for testing).")
elif binance_live:
    print("⚠️ Binance live API credentials loaded. Live trading remains separately locked in Mizan settings.")
elif any(k.startswith("BINANCE_") for k in loaded):
    print("⚠️ Incomplete Binance credentials: add both API key and secret for the selected environment.")
print("✅ AI key loaded from Colab Secrets" if has_ai else
      "ℹ️ No AI key in Colab Secrets (optional). You can paste one in the app's sidebar.")
own_pin = "MIZAN_PASSWORD" in loaded
has_binance = binance_testnet or binance_live
if (has_ai or phone or has_binance) and not own_pin:
    # The link is public. Without a PIN, anyone who finds it could spend your AI credits.
    os.environ["MIZAN_PASSWORD"] = secrets.token_hex(3)
elif not own_pin:
    os.environ.pop("MIZAN_PASSWORD", None)      # clear a PIN left over from an earlier run
PIN = os.environ.get("MIZAN_PASSWORD", "")

# 4. Tunnel tool ---------------------------------------------------------------
step("Preparing the public link tool…")
def cloudflared_ok():
    try:
        return subprocess.run([CLOUDFLARED, "--version"], capture_output=True, timeout=15).returncode == 0
    except Exception:
        return False

if not cloudflared_ok():
    arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "amd64"
    url_cf = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url_cf, CLOUDFLARED)
            os.chmod(CLOUDFLARED, 0o755)
            if cloudflared_ok():
                break
        except Exception as e:
            print(f"  …download attempt {attempt + 1} failed ({type(e).__name__})")
        time.sleep(2)
have_tunnel = cloudflared_ok()
print("✅ Ready" if have_tunnel else "⚠️ Couldn't download the tunnel tool; will use Colab's own link.")

# 5. Start the app ---------------------------------------------------------------
def stop(pattern): subprocess.run(["pkill", "-f", pattern], capture_output=True)

def app_up():
    return http_ok(f"http://localhost:{PORT}/_stcore/health") or http_ok(f"http://localhost:{PORT}/healthz")

def start_app():
    stop("streamlit run app.py")
    time.sleep(1.5)
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(PORT),
         "--server.headless", "true", "--browser.gatherUsageStats", "false",
         "--server.fileWatcherType", "none", "--server.runOnSave", "false"],
        stdout=open(ST_LOG, "a"), stderr=subprocess.STDOUT, env=os.environ.copy(), cwd=APP_DIR,
        start_new_session=True)
    for _ in range(90):
        time.sleep(1)
        if proc.poll() is not None:
            return None
        if app_up():
            return proc
    return None

def start_tunnel():
    """Start a Cloudflare quick tunnel; return (process, url) or (None, None)."""
    for attempt in range(1, 4):
        stop("cloudflared tunnel")
        open(TUN_LOG, "w").close()
        tun = subprocess.Popen([CLOUDFLARED, "tunnel", "--url", f"http://localhost:{PORT}", "--no-autoupdate",
                                "--protocol", "http2"],    # http2 over TCP 443: steadier than QUIC on Colab
                               stdout=open(TUN_LOG, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(45):
            time.sleep(1)
            m = re.search(r"https://(?!api\.)[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com", tail(TUN_LOG, 20000))
            if m:
                link = m.group(0)
                for _ in range(15):        # new links take a few seconds to resolve
                    if http_ok(link + "/_stcore/health", timeout=6):
                        break
                    time.sleep(2)
                return tun, link
            if tun.poll() is not None:
                break
        print(f"  …attempt {attempt} didn't produce a link, trying again")
    return None, None

def show_link(link, colab_link=None, again=False):
    print("\n" + "=" * 62)
    print(("🔁 NEW LINK (the old one stopped working):\n\n   " if again else "🎉 OPEN YOUR APP HERE:\n\n   ")
          + (link or colab_link))
    if PIN and not again:
        print(f"\n🔑 Access PIN: {PIN}")
        print("   (The link is public; the PIN protects connected AI, alert and exchange credentials.)")
    if colab_link and not link:
        print("\nThis is Colab's own link: it only works in this browser, while you're signed in.")
    if not again:
        print("\nKeep this Colab tab open and this cell RUNNING (spinning) while you use the app.")
        print("Reloading the page is fine. If the link changes, the new one is printed below.")
        print("To stop the app: press the ■ stop button on this cell.")
    print("=" * 62, flush=True)

step("Starting the app…")
stop("cloudflared tunnel")
open(ST_LOG, "w").close()
app = start_app()
if app is None:
    print(tail(ST_LOG))
    fail("The app didn't start (log above). Paste this log to get help.")
print("✅ App is running")

# 6. Public link (up to 3 tries, then Colab's built-in link) -----------------------
url, tun, colab_url = None, None, None
if have_tunnel:
    step("Creating your public link…")
    tun, url = start_tunnel()
if not url:
    try:
        from google.colab.output import eval_js
        colab_url = eval_js(f"google.colab.kernel.proxyPort({PORT})")
    except Exception:
        pass
if not (url or colab_url):
    print("❌ Couldn't create a link. Run the cell again.\n\nTunnel log:\n" + tail(TUN_LOG, 1200))
    raise SystemExit
show_link(url, colab_url)

# 7. Watchdog: keep the cell running so Colab doesn't put the runtime to sleep, and bring the app
#    and the link back by themselves if either stops. (Before, the cell ended here: once Colab
#    idled or the tunnel dropped, the link died and reopening it never loaded.)
fails_app = fails_link = 0
try:
    while True:
        time.sleep(30)
        if app.poll() is not None or not app_up():
            fails_app += 1
            if fails_app >= 2:                         # two checks in a row (a busy app can be slow once)
                print(f"\n⚠️ {time.strftime('%H:%M:%S')} The app stopped; restarting it…", flush=True)
                print(tail(ST_LOG, 800))
                app = start_app() or app
                fails_app = 0
            continue
        fails_app = 0
        if not url:
            continue
        if tun is None or tun.poll() is not None or not http_ok(url + "/_stcore/health", timeout=10):
            fails_link += 1
            if fails_link >= 3:                        # ~1.5 minutes down: get a fresh link
                print(f"\n⚠️ {time.strftime('%H:%M:%S')} The public link stopped answering; making a new one…",
                      flush=True)
                tun2, url2 = start_tunnel()
                if url2:
                    tun, url = tun2, url2
                    show_link(url, again=True)
                fails_link = 0
        else:
            fails_link = 0
except KeyboardInterrupt:
    stop("cloudflared tunnel"); stop("streamlit run app.py")
    print("\n⏹ Stopped. Run the cell again to start Mizan.")
