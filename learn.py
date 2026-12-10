"""Learning centre for Mizan: candle patterns, technical analysis, fundamentals
and the working methods of well-known investors, all in plain words.

The investor summaries are written from general knowledge of their published
methods and books. They are short study notes, not quotations; read the books
themselves before relying on any detail.
"""
from __future__ import annotations

import math

import pandas as pd

import candles

# ----------------------------------------------------------------------------
# Candle pattern lessons
# ----------------------------------------------------------------------------
# Example candles (open, high, low, close) drawn after a short fall or rise.
FALL = [(100 - i, 100.4 - i, 98.6 - i, 99 - i) for i in range(30)]      # ends at 70
RISE = [(100 + i, 101.4 + i, 99.6 + i, 101 + i) for i in range(30)]     # ends at 130
BIG_RED, BIG_GREEN = (70, 70.2, 66.8, 67), (130, 133.2, 129.8, 133)

ARCHETYPES: dict[str, tuple[list, list]] = {       # key: (lead-in, pattern candles)
    "hammer": (FALL, [(69.8, 70.0, 66.0, 69.9)]),
    "inverted_hammer": (FALL, [(69.9, 73.8, 69.7, 70.1)]),
    "bull_engulfing": (FALL, [(69.5, 72.5, 69.2, 72.2)]),
    "piercing": (FALL, [BIG_RED, (66.6, 69.4, 66.4, 69.2)]),
    "bull_harami": (FALL, [BIG_RED, (67.6, 68.6, 67.4, 68.4)]),
    "morning_star": (FALL, [BIG_RED, (66.9, 67.3, 66.5, 67.0), (67.2, 70.2, 67.0, 70.0)]),
    "three_soldiers": (FALL, [(70.2, 72.3, 70.0, 72.0), (71.2, 74.2, 71.0, 74.0), (73.2, 76.2, 73.0, 76.0)]),
    "bull_marubozu": (RISE, [(130.0, 133.05, 129.95, 133.0)]),
    "shooting_star": (RISE, [(130.2, 134.0, 130.0, 130.1)]),
    "hanging_man": (RISE, [(130.1, 130.3, 126.2, 130.2)]),
    "bear_engulfing": (RISE, [(130.5, 130.8, 127.5, 127.8)]),
    "dark_cloud": (RISE, [BIG_GREEN, (133.4, 133.6, 130.6, 130.8)]),
    "bear_harami": (RISE, [BIG_GREEN, (132.4, 132.6, 131.4, 131.6)]),
    "evening_star": (RISE, [BIG_GREEN, (133.1, 133.5, 132.7, 133.0), (132.8, 133.0, 129.8, 130.0)]),
    "three_crows": (RISE, [(129.8, 130.0, 127.7, 128.0), (128.8, 129.0, 125.8, 126.0), (126.8, 127.0, 123.8, 124.0)]),
    "bear_marubozu": (FALL, [(70.0, 70.05, 66.95, 67.0)]),
    "doji": (RISE, [(130.0, 131.0, 129.0, 130.02)]),
    "inside_bar": (RISE, [(129.5, 130.2, 129.0, 129.9)]),
}

# key: (how to spot it, how to use it (long-only), the common mistake)
LESSONS: dict[str, tuple[str, str, str]] = {
    "hammer": (
        "Comes after a fall. Small body at the top of the candle, a lower wick at least twice the "
        "body, and almost no upper wick. Colour matters little; green is slightly better.",
        "Wait for the next candle to close above the hammer's high, then buy. Put the stop just "
        "under the hammer's low.",
        "Buying every hammer in a strong downtrend. Without a confirming candle and nearby "
        "support, most of them fail."),
    "inverted_hammer": (
        "Comes after a fall. Small body at the bottom, a long upper wick, almost no lower wick. "
        "It looks like a shooting star but appears at the bottom of a move.",
        "On its own it is weak. Buy only if the next candle is green and closes above the "
        "inverted hammer's body. Stop under its low.",
        "Mixing it up with a shooting star. Same shape, opposite location, opposite meaning."),
    "bull_engulfing": (
        "Comes after a fall. A red candle, then a green candle whose body opens at or below the "
        "red close and closes at or above the red open, fully covering it.",
        "One of the stronger reversal candles, especially at support with heavy volume. Buy on a "
        "close above the engulfing candle's high; stop under its low.",
        "Trading it in the middle of a sideways range, where engulfing candles appear all the "
        "time and mean nothing."),
    "piercing": (
        "Comes after a fall. A big red candle, then a green candle that opens at or below the red "
        "close and closes above the middle of the red body, without covering all of it.",
        "A weaker cousin of the bullish engulfing. Wait for a higher close on the next candle "
        "before buying; stop under the pattern's low.",
        "Counting it when the green candle closes below the halfway mark. Then sellers still "
        "hold the upper hand."),
    "bull_harami": (
        "Comes after a fall. A big red candle, then a small green candle that sits completely "
        "inside the red body.",
        "It only shows the selling has paused. Treat it as an alert and wait for a close above "
        "the big red candle's high before buying.",
        "Treating a pause as a reversal. A harami needs more confirmation than any other "
        "two-candle pattern."),
    "morning_star": (
        "Comes after a fall. Three candles: a big red one, a small-bodied one that shows "
        "hesitation, then a big green one that closes above the middle of the first.",
        "A reliable bottoming pattern when the third candle has strong volume. Buy on the next "
        "candle's strength; stop under the lowest point of the three.",
        "Accepting a weak third candle. If it doesn't recover at least half of the first candle, "
        "it isn't a morning star."),
    "three_soldiers": (
        "Three green candles in a row. Each opens inside the previous body, closes higher, and "
        "has only a small upper wick.",
        "It confirms that buyers have taken control. Chasing after three up-candles is risky, so "
        "the better entry is the first small pullback that holds.",
        "Buying the third candle at its high after a long rally. Late in a trend the same "
        "pattern often marks exhaustion."),
    "bull_marubozu": (
        "One big green candle with almost no wicks: it opens near its low and closes near its high.",
        "Shows strong demand. Strongest when it breaks out of a range on heavy volume. Its "
        "midpoint often acts as support on the next pullback.",
        "Assuming it must continue. After a long run a huge green candle can be the final burst "
        "of buying."),
    "shooting_star": (
        "Comes after a rise. Small body at the bottom, an upper wick at least twice the body, "
        "almost no lower wick.",
        "A warning for holders: tighten the stop or book part of the profit, especially at "
        "resistance. For new buyers, wait. Long-only, so never short it.",
        "Ignoring it because the trend is strong. One star rarely ends a trend, but at "
        "resistance with heavy volume it deserves respect."),
    "hanging_man": (
        "Comes after a rise. It has the hammer's shape (small body on top, long lower wick) but "
        "appears at the top of a move.",
        "A mild warning. It matters only if the next candle closes below the hanging man's body. "
        "Then tighten your stop.",
        "Selling a good position on the hanging man alone. Unconfirmed, it fails more often "
        "than it works."),
    "bear_engulfing": (
        "Comes after a rise. A green candle, then a red candle whose body fully covers the green "
        "body.",
        "A strong warning for holders, especially at resistance or on heavy volume. Book partial "
        "profit or move the stop up under the engulfing candle's low.",
        "Holding and hoping when it appears at a level where the price has already failed before."),
    "dark_cloud": (
        "Comes after a rise. A big green candle, then a red candle that opens at or above the "
        "green close and closes below the middle of the green body.",
        "Sellers have taken back more than half of the last advance. Avoid new buys until price "
        "closes back above the red candle's high.",
        "Counting a red candle that closes above the halfway mark. That is just a small dip."),
    "bear_harami": (
        "Comes after a rise. A big green candle, then a small red candle that sits completely "
        "inside the green body.",
        "Buying has paused. Hold, but don't add. If the next candle closes below the big green "
        "candle's low, the pause has become a reversal.",
        "Selling immediately. Most bearish haramis in an uptrend are only a one-candle rest."),
    "evening_star": (
        "Comes after a rise. Three candles: a big green one, a small-bodied one, then a big red "
        "one that closes below the middle of the first.",
        "A reliable topping pattern. Holders should protect profit; new buyers should stand "
        "aside until price recovers above the pattern's high.",
        "Waiting for 'one more candle' while a clear evening star at resistance eats the profit."),
    "three_crows": (
        "Three red candles in a row. Each opens inside the previous body and closes lower, with "
        "only small lower wicks.",
        "Sellers are in steady control. Do not buy the dip yet; wait for a bullish pattern and a "
        "confirming candle before considering entry.",
        "Calling it 'cheap' and buying. Three crows after a long rise often start a longer fall."),
    "bear_marubozu": (
        "One big red candle with almost no wicks: it opens near its high and closes near its low.",
        "Shows strong supply. If it breaks support on heavy volume, respect the stop without "
        "arguing.",
        "Averaging down into it. Adding to a losing position is how small losses become big ones."),
    "doji": (
        "Open and close are nearly equal, so the body is a thin line. Wicks can be any length.",
        "By itself it means indecision. After a long move it hints the move is tiring. Trade the "
        "break: above the doji's high is bullish, below its low is bearish.",
        "Reading every doji as a reversal. In a quiet sideways market dojis are everywhere and "
        "mean nothing."),
    "inside_bar": (
        "The candle's high is lower than the previous high and its low is higher than the "
        "previous low, so it fits entirely inside the earlier candle.",
        "The market is coiling. In an uptrend, a close above the earlier candle's high is a "
        "low-risk continuation entry, with the stop under the inside bar's low.",
        "Guessing the direction before the break. Let the price choose, then follow."),
}

GROUPS = {
    "Bullish (after a fall)": [k for k in candles.ORDER if candles.PATTERNS[k][1] > 0],
    "Bearish (after a rise)": [k for k in candles.ORDER if candles.PATTERNS[k][1] < 0],
    "Neutral (indecision)": [k for k in candles.ORDER if candles.PATTERNS[k][1] == 0],
}

CANDLE_BASICS = """
**How to read one candle.** Each candle is one session (one day in Mizan).

- The **body** runs from the open to the close. Green: it closed higher than it opened
  (buyers won). Red: it closed lower (sellers won).
- The **wicks** are the thin lines. The upper wick shows how high price went before sellers
  pushed it back; the lower wick shows how low it went before buyers pushed it back.
- A **big body** means one side was clearly in control. A **small body** means a close fight.
- A **long wick** means rejection: price tried to go there and was refused.

**Three rules that matter more than any pattern name**

1. **Location.** A bullish candle means most at support or in an uptrend's pullback. The same
   candle in the middle of nowhere means little.
2. **Confirmation.** Let the next candle agree before you act.
3. **Volume.** A pattern on heavy volume is a decision by many traders. On thin volume it may
   be noise.
"""

# ----------------------------------------------------------------------------
# Technical analysis lessons: (title, body, where to see it in Mizan)
# ----------------------------------------------------------------------------
TECHNICAL = [
    ("1. Trend comes first",
     "An uptrend is a series of higher highs and higher lows; a downtrend is lower highs and "
     "lower lows. Most of the money in trading is made by buying in uptrends, and most of the "
     "losses come from buying in downtrends because something 'looks cheap'.\n\n"
     "Moving averages make the trend easy to see. The **20-bar EMA** shows the short-term "
     "trend, the **50-bar average** the medium term, and the **200-bar average** the long term. "
     "Price above a rising 200-bar average is a healthy long-term uptrend. When the 50 crosses "
     "above the 200 it is called a golden cross; below, a death cross.",
     "Signal tab (trend rules) and Candles tab (trend ladder)."),
    ("2. Support, resistance and breakouts",
     "**Support** is a price where buyers have stepped in before; **resistance** is where "
     "sellers have. Old resistance, once broken, often becomes new support.\n\n"
     "A **breakout** is a close above resistance. Real breakouts come with heavy volume (about "
     "1.5 times normal or more). A breakout on thin volume fails often, so wait. A safer entry "
     "is the first pullback that holds above the broken level.",
     "Signal tab, Breakout guidance box (20-bar high and low)."),
    ("3. Volume: the footprint of big money",
     "Price shows what happened; volume shows how much conviction was behind it. Rising price "
     "on rising volume is healthy. Rising price on shrinking volume is tiring. A sharp fall on "
     "huge volume means big holders are leaving.\n\n"
     "**Chaikin Money Flow (CMF)** adds this up: above zero suggests accumulation (closes near "
     "the highs on volume), below zero suggests distribution.",
     "Signal tab (volume rules) and the volume panel under the chart."),
    ("4. Momentum: RSI and MACD",
     "**RSI** runs from 0 to 100 and measures how strong recent gains are against recent "
     "losses. Above 70 is stretched; below 30 is washed out. In an uptrend, the best entries "
     "are often when RSI dips to 40-50 and turns back up, not when it is at 70.\n\n"
     "**MACD** compares a fast and a slow average. When the MACD line crosses above its signal "
     "line, momentum is turning up; below, turning down.\n\n"
     "**Divergence** is an early warning: price makes a new high but RSI makes a lower high "
     "(momentum is fading), or price makes a new low but RSI makes a higher low (selling is "
     "drying up).",
     "RSI and MACD panels under the main chart; divergence appears in the reasons list."),
    ("5. Trend strength: ADX and supertrend",
     "**ADX** measures how strong a trend is, not its direction. Below 20 the market is "
     "choppy and trend signals fail often. Above 25 a real trend is under way. +DI above −DI "
     "means buyers lead.\n\n"
     "**Supertrend** is a trailing line built from volatility. Price above it: uptrend. A "
     "close below it flips the trend down and is a common exit rule.",
     "Dotted ADX line in the RSI panel; dashed supertrend line on the price chart."),
    ("6. Risk: the part that keeps you in the game",
     "No method wins every time. Professionals survive because each loss is small.\n\n"
     "- **Stop-loss:** decide where you are wrong before you buy. Mizan uses about 2 ATR below "
     "entry (ATR is the typical daily swing), or just under the last swing low.\n"
     "- **Risk per trade:** risk about 1% of capital on one idea. With PKR 500,000, that is "
     "PKR 5,000. If the stop is PKR 10 away, buy 500 shares.\n"
     "- **Reward to risk:** only take trades where the target is at least 1.5 to 2 times the "
     "risk. Then you can be wrong half the time and still grow.\n"
     "- **Trail the stop** as the trade works, so a winner can't turn into a loser.",
     "Signal tab, Entry and exit plan and Position size."),
    ("7. Bigger chart patterns",
     "Candle patterns last one to three candles. Chart patterns take weeks.\n\n"
     "- **Base or range:** price moves sideways after a rise, volume dries up, then it breaks "
     "out. The tighter and quieter the base, the better.\n"
     "- **Cup with handle:** a rounded dip (cup), a small drift down on low volume (handle), "
     "then a breakout above the handle.\n"
     "- **Flag:** a sharp rise, a short slanting pause, then continuation.\n"
     "- **Double bottom (W):** two lows near the same price; a break above the middle peak "
     "confirms. **Double top (M)** is the bearish mirror.\n"
     "- **Head and shoulders:** three peaks with the middle one highest; a break of the "
     "'neckline' below them warns the uptrend is over.",
     "A Bollinger squeeze note on the Signal tab flags tight bases before they break."),
    ("8. Use more than one timeframe",
     "Check the weekly chart for direction and the daily chart for timing. A daily buy signal "
     "inside a weekly downtrend is swimming against the current. Mizan blocks a Strong buy "
     "when the weekly trend is down for exactly this reason.",
     "Weekly row in the Candles tab trend ladder."),
]

# ----------------------------------------------------------------------------
# Fundamentals lessons
# ----------------------------------------------------------------------------
FUNDAMENTALS = [
    ("1. What fundamentals are for",
     "Technical analysis tells you **when** to buy. Fundamental analysis tells you **what** is "
     "worth buying. A strong chart on a weak company can collapse on one bad result; a good "
     "company bought in a downtrend can test your patience for years. The strongest setups "
     "have both: a sound business and a healthy chart.\n\n"
     "Mizan's signals are technical only. Do the checks below yourself, from the company's "
     "annual and quarterly reports (on the PSX data portal and the company's own website)."),
    ("2. Growth: is the business getting bigger?",
     "- **Revenue (sales)** should rise year after year.\n"
     "- **Net profit** and **EPS** (earnings per share: profit divided by number of shares) "
     "should rise with it. EPS growing 15-25% a year for several years is excellent.\n"
     "- Compare each quarter with the same quarter last year, not with the previous quarter, "
     "because many businesses are seasonal.\n"
     "- Check that profit comes from the main business, not from a one-time sale of assets."),
    ("3. Quality: is it a good business?",
     "- **ROE** (return on equity: profit ÷ shareholders' equity). Above 15% for many years "
     "suggests a strong business. Make sure it isn't high only because of heavy debt.\n"
     "- **Profit margins** (profit ÷ sales). Stable or rising margins mean the company can "
     "hold its prices.\n"
     "- **Free cash flow** (cash from operations minus spending on plant and equipment). "
     "Profit on paper should turn into real cash. Profit without cash is a warning.\n"
     "- **A moat:** something that keeps competitors away, such as a brand, low costs, a "
     "licence, or a distribution network."),
    ("4. Safety: can it survive a bad year?",
     "- **Debt.** Low debt means bad years are survivable. For Shariah investors this matters "
     "twice, because interest-bearing debt is also a screening test (see lesson 6).\n"
     "- **Current ratio** (current assets ÷ current liabilities). Above about 1.5 means the "
     "company can pay its near-term bills.\n"
     "- **Interest cover** (operating profit ÷ finance cost). The higher the better.\n"
     "- **Promoter and management record:** steady dividends, clean audits, no surprises."),
    ("5. Valuation: is the price fair?",
     "- **P/E** (price ÷ EPS): how many years of current profit you pay for. Compare with the "
     "company's own history and with its sector, never in isolation.\n"
     "- **PEG** (P/E ÷ growth rate). Around 1 or lower suggests growth at a fair price.\n"
     "- **P/B** (price ÷ book value per share). Most useful for banks, cement and other "
     "asset-heavy businesses.\n"
     "- **Dividend yield** (dividend ÷ price). A steady, covered dividend is real cash to you.\n"
     "- **Margin of safety:** buy well below what you believe the business is worth, so that "
     "being somewhat wrong doesn't hurt you.\n\n"
     "A low P/E alone is not a bargain. Cheap stocks with falling profits are called value "
     "traps."),
    ("6. Shariah screening",
     "The KMI indices on PSX are built with a Shariah screen. As commonly published, a company "
     "must pass tests like these:\n\n"
     "1. Its main business is permissible (no conventional banking or insurance, alcohol, "
     "tobacco, gambling and similar).\n"
     "2. Interest-bearing debt is under 37% of total assets.\n"
     "3. Non-compliant investments are under 33% of total assets.\n"
     "4. Non-compliant income is under 5% of total revenue.\n"
     "5. Illiquid (real) assets are at least 25% of total assets.\n"
     "6. The share price is at least the net liquid assets per share.\n\n"
     "Any non-compliant share of dividend income should be given away (purification). The "
     "list is re-screened periodically and stocks do drop out, so check the current KMI list "
     "and confirm these thresholds with the official methodology or a scholar you trust."),
    ("7. Crypto has different 'fundamentals'",
     "A coin has no sales, profit or dividends, so P/E and ROE do not apply. What you can "
     "check:\n\n"
     "- **What it is for** and whether people actually use it.\n"
     "- **Supply:** is there a fixed limit, or can new coins be created freely? Who holds most "
     "of it?\n"
     "- **Liquidity:** can you sell a normal position without moving the price?\n"
     "- **Track record:** years in existence, survival through past crashes.\n\n"
     "Because there are no earnings to anchor the price, crypto swings far more than shares. "
     "Use smaller positions. Scholars differ on its Shariah status; avoid interest-based "
     "lending, staking products you don't understand, futures and leverage."),
    ("8. A simple routine that joins both",
     "1. **Screen:** start from the KMI list (Shariah) and keep companies with rising EPS, "
     "ROE above 15%, modest debt and positive free cash flow.\n"
     "2. **Value:** drop the ones priced far above their own history and sector.\n"
     "3. **Time:** from the shortlist, buy only those where Mizan shows an uptrend and a "
     "fresh trigger. Run the Scanner on the list.\n"
     "4. **Protect:** size by risk, set the stop, and review each quarter's results. Sell if "
     "the reason you bought is no longer true."),
]

# ----------------------------------------------------------------------------
# Investor methods
# name, school, one-line style, core ideas, how Mizan relates, Shariah note, book
# ----------------------------------------------------------------------------
INVESTORS = [
    dict(name="Benjamin Graham", school="Fundamental", style="The father of value investing",
         ideas=["Buy with a margin of safety: pay clearly less than the business is worth.",
                "The market is a moody partner who offers a different price every day. Use his "
                "moods; don't let them guide you.",
                "Separate investing (analysis, safety of capital, adequate return) from speculation.",
                "Prefer solid balance sheets, steady earnings and a record of dividends."],
         mizan="Fundamentals lessons 4 and 5. Mizan does not value companies; do that step yourself.",
         shariah="", book="The Intelligent Investor"),
    dict(name="Warren Buffett", school="Fundamental", style="Wonderful businesses, held for years",
         ideas=["A great business at a fair price beats a fair business at a great price.",
                "Look for a durable moat, high return on equity, low debt and honest managers.",
                "Stay inside your circle of competence: only buy what you understand.",
                "Let time and compounding do the work; trade rarely."],
         mizan="Fundamentals lesson 3 (quality). The long-term trend rules help with entry timing.",
         shariah="His holdings include banks and insurers; take the principles, not the portfolio.",
         book="The Essays of Warren Buffett (his shareholder letters)"),
    dict(name="Peter Lynch", school="Fundamental", style="Growth at a reasonable price",
         ideas=["Invest in what you know and can explain in two minutes.",
                "Compare the P/E with the growth rate: a fairly priced company's P/E is roughly "
                "equal to its growth rate (the PEG idea).",
                "Know why you own each stock, and sell when that story changes.",
                "Small, boring, overlooked companies often have the most room to grow."],
         mizan="Fundamentals lessons 2 and 5.", shariah="", book="One Up on Wall Street"),
    dict(name="Philip Fisher", school="Fundamental", style="Outstanding growth companies",
         ideas=["Research the business deeply by talking to customers, suppliers and competitors.",
                "Favour companies with strong research, sales organisation and profit margins.",
                "Management integrity matters as much as the numbers.",
                "If the job was done right when buying, the time to sell is almost never."],
         mizan="Fundamentals lesson 3.", shariah="", book="Common Stocks and Uncommon Profits"),
    dict(name="John Templeton", school="Fundamental", style="Buy at the point of greatest pessimism",
         ideas=["The best bargains appear when most people are too afraid to buy.",
                "Look across many markets and sectors for value others are ignoring.",
                "Spread risk across several holdings; nobody is right every time.",
                "Stay humble and flexible: no method works in every period."],
         mizan="Use with care: Mizan refuses to buy in downtrends, so wait for the trend to turn.",
         shariah="", book="Investing the Templeton Way"),
    dict(name="Jesse Livermore", school="Technical", style="Trade with the trend, at key points",
         ideas=["Find the line of least resistance (the trend) and trade only in that direction.",
                "Wait for price to prove itself at a pivotal point before entering.",
                "Cut losses quickly; never average down on a losing trade.",
                "Add to positions only when they are already showing a profit.",
                "The big money is made by sitting patiently in a correct position."],
         mizan="Trend rules, breakout guidance and the stop-loss in the trade plan.",
         shariah="He also sold short and used heavy leverage, both outside Shariah limits. "
                 "Keep the discipline, not those tools.",
         book="Reminiscences of a Stock Operator (Edwin Lefèvre)"),
    dict(name="Nicolas Darvas", school="Technical", style="The box method",
         ideas=["Strong stocks rise in steps: a run-up, then a sideways 'box', then another run-up.",
                "Buy when price breaks above the top of the box on higher volume.",
                "Place the stop just under the top of the box that was broken.",
                "Raise the stop to the bottom of each new box as the stock climbs."],
         mizan="The 20-bar range, breakout guidance and trailing stop work the same way.",
         shariah="", book="How I Made $2,000,000 in the Stock Market"),
    dict(name="William O'Neil", school="Both", style="CAN SLIM: growth leaders breaking out",
         ideas=["Combine fundamentals and charts: big current and annual earnings growth, a new "
                "product or new high, leading stock in a leading sector, institutional buying, "
                "and a rising overall market.",
                "Buy as the stock breaks out of a sound base such as a cup with handle, on a "
                "volume surge.",
                "Cut every loss at about 7-8% below your buy price, without exception.",
                "Most stocks follow the general market, so don't fight a market downtrend."],
         mizan="Market filter, relative strength, volume and breakout rules; fundamentals lesson 2.",
         shariah="", book="How to Make Money in Stocks"),
    dict(name="Stan Weinstein", school="Technical", style="Stage analysis on weekly charts",
         ideas=["Every stock moves through four stages: 1 basing, 2 advancing, 3 topping, "
                "4 declining.",
                "Buy only in Stage 2: price above a rising 30-week moving average, breaking out "
                "of its base on strong volume.",
                "Never buy or hold in Stage 4, however cheap it looks.",
                "Favour stocks stronger than the market, in strong sectors."],
         mizan="Weekly trend rule, relative strength, and the stage estimate in 'Apply it' below.",
         shariah="", book="Secrets for Profiting in Bull and Bear Markets"),
    dict(name="Mark Minervini", school="Both", style="Trend template and tight entries",
         ideas=["Only consider stocks already in a confirmed uptrend: price above the 50, 150 and "
                "200-day averages, with those averages stacked in order and the 200-day rising.",
                "Prefer stocks near their 52-week high and well above their 52-week low.",
                "Enter where volatility contracts: each pullback in the base is smaller and "
                "quieter than the last, then price breaks out.",
                "Risk management first: small losses, and never let a decent gain turn into a loss."],
         mizan="The trend template checklist in 'Apply it' below; Bollinger squeeze note.",
         shariah="", book="Trade Like a Stock Market Wizard"),
    dict(name="Richard Dennis and the Turtles", school="Technical", style="Rule-based trend following",
         ideas=["Trading can be taught as a fixed set of rules; discipline matters more than talent.",
                "Buy breakouts above the highest price of the last 20 or 55 days.",
                "Size every position by volatility (ATR) so each trade risks the same small "
                "share of capital.",
                "Exit on a stop of about 2 ATR, or when price breaks a shorter-term low.",
                "Accept many small losses to catch a few very large trends."],
         mizan="Breakout rule, ATR stop, risk-based position size and the backtest.",
         shariah="They traded futures with leverage and went short. The rules for entries, "
                 "sizing and exits still apply to cash-only buying.",
         book="The Complete TurtleTrader (Michael Covel)"),
    dict(name="Paul Tudor Jones", school="Technical", style="Defence first",
         ideas=["Protecting capital comes before making money.",
                "Use the 200-day moving average as a line in the sand: be very careful below it.",
                "Look for trades where the possible gain is several times the possible loss.",
                "Never average losing positions."],
         mizan="The 200-bar trend gate (no Buy below it) and the reward-to-risk targets.",
         shariah="A macro trader using futures and leverage; take the risk principles only.",
         book="Market Wizards (Jack Schwager), interview chapter"),
]

COMMON_GROUND = """
**What nearly all of them agree on**

1. **Protect capital first.** Decide the exit before the entry and keep every loss small.
2. **Have a method and follow it.** Written rules beat feelings.
3. **Be patient.** Wait for your setup; most days there is nothing to do.
4. **Don't fight the main trend** (technicians), and **don't overpay** (fundamentalists).
5. **Never add to a losing position.**
6. **Know why you bought,** and sell when that reason is gone.
7. **Think for yourself.** Tips and crowds are usually late.
"""


# ----------------------------------------------------------------------------
# "Apply it": investor-style checks on the symbol being viewed
# ----------------------------------------------------------------------------
def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def trend_template(d: pd.DataFrame, bars_per_year: int = 250) -> list[tuple[str, bool | None]]:
    """A Minervini-style uptrend checklist. None = not enough history."""
    c = d["close"]
    r = d.iloc[-1]
    s50, s150, s200 = c.rolling(50).mean(), c.rolling(150).mean(), c.rolling(200).mean()
    hi = d["high"].tail(bars_per_year).max()
    lo = d["low"].tail(bars_per_year).min()
    full = len(d) >= 222

    def ok(v):
        return bool(v) if full else None

    out = [
        ("Price is above the 150-bar and 200-bar averages", ok(r.close > s150.iloc[-1] and r.close > s200.iloc[-1])),
        ("150-bar average is above the 200-bar average", ok(s150.iloc[-1] > s200.iloc[-1])),
        ("200-bar average has been rising for a month", ok(s200.iloc[-1] > s200.iloc[-22]) if full else None),
        ("50-bar average is above the 150-bar and 200-bar", ok(s50.iloc[-1] > s150.iloc[-1] and s50.iloc[-1] > s200.iloc[-1])),
        ("Price is above the 50-bar average", ok(r.close > s50.iloc[-1])),
        ("Price is at least 30% above its 1-year low", ok(r.close >= lo * 1.30)),
        ("Price is within 25% of its 1-year high", ok(r.close >= hi * 0.75)),
    ]
    if "rs" in d.columns and not _nan(r.rs):
        out.append(("Stronger than the market over the last 3 months", bool(r.rs > 0)))
    return out


def stage(d: pd.DataFrame, week_rule: str = "W-FRI") -> tuple[str, str, str]:
    """A Weinstein-style stage estimate: (stage, tone, explanation)."""
    w = d.set_index("date")["close"].resample(week_rule).last().dropna()
    if len(w) < 40:
        return "Not enough history", "wait", "Stage analysis needs about 40 weeks of prices."
    ma = w.rolling(30).mean()
    price, now, before = w.iloc[-1], ma.iloc[-1], ma.iloc[-6]
    slope = (now / before - 1) * 100
    if price > now and slope > 1:
        return ("Stage 2: advancing", "buy",
                f"Price is above a rising 30-week average (up {slope:.1f}% in 5 weeks). "
                "This is the only stage this method buys in.")
    if price < now and slope < -1:
        return ("Stage 4: declining", "sell",
                f"Price is below a falling 30-week average (down {abs(slope):.1f}% in 5 weeks). "
                "This method never buys or holds here.")
    if price >= now:
        return ("Stage 1 or 3: sideways", "wait",
                "Price is above a flat 30-week average. After a decline this is a base forming "
                "(Stage 1); after a long rise it may be a top forming (Stage 3). Wait for a "
                "clear breakout.")
    return ("Stage 1 or 3: sideways", "wait",
            "Price is below a flat 30-week average. No trend to follow yet; wait for it to "
            "climb back above a rising average.")


def breakout_levels(d: pd.DataFrame) -> dict:
    """Turtle-style 20 and 55-bar highs (excluding today) and how far price is from them."""
    r = d.iloc[-1]
    out = {}
    for n in (20, 55):
        if len(d) > n:
            level = d["high"].iloc[-n - 1:-1].max()
            out[n] = (level, (r.close / level - 1) * 100)
    return out
