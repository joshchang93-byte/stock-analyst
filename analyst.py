#!/usr/bin/env python3
"""
Wall Street Stock Analysis Agent
Free data sources: yfinance (Yahoo Finance), Google News RSS, SEC EDGAR API
"""

import json
import sys
from datetime import datetime, timedelta

import anthropic
import feedparser
import requests
import yfinance as yf
from anthropic import beta_tool

client = anthropic.Anthropic()


# ─────────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────────

@beta_tool
def get_price_and_stats(ticker: str) -> str:
    """Get current price, key statistics, valuation multiples, and 52-week performance.

    Args:
        ticker: Stock ticker symbol (e.g., AAPL, MSFT, TSLA)
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        hist = stock.history(period="1y")

        current_price = info.get("currentPrice") or info.get("regularMarketPrice", "N/A")

        stats = {
            "ticker": ticker.upper(),
            "company_name": info.get("longName", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "exchange": info.get("exchange", "N/A"),
            "current_price": current_price,
            "52_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52_week_low": info.get("fiftyTwoWeekLow", "N/A"),
            "market_cap_billions": round(info["marketCap"] / 1e9, 2) if info.get("marketCap") else "N/A",
            "enterprise_value_billions": round(info["enterpriseValue"] / 1e9, 2) if info.get("enterpriseValue") else "N/A",
            "valuation_multiples": {
                "trailing_pe": info.get("trailingPE", "N/A"),
                "forward_pe": info.get("forwardPE", "N/A"),
                "peg_ratio": info.get("pegRatio", "N/A"),
                "price_to_book": info.get("priceToBook", "N/A"),
                "price_to_sales_ttm": info.get("priceToSalesTrailing12Months", "N/A"),
                "ev_to_ebitda": info.get("enterpriseToEbitda", "N/A"),
                "ev_to_revenue": info.get("enterpriseToRevenue", "N/A"),
            },
            "dividend": {
                "yield_pct": round(info["dividendYield"] * 100, 2) if info.get("dividendYield") else "N/A",
                "payout_ratio": info.get("payoutRatio", "N/A"),
                "5yr_avg_yield": info.get("fiveYearAvgDividendYield", "N/A"),
            },
            "risk_metrics": {
                "beta": info.get("beta", "N/A"),
                "short_ratio": info.get("shortRatio", "N/A"),
                "short_pct_float": round(info["shortPercentOfFloat"] * 100, 2) if info.get("shortPercentOfFloat") else "N/A",
            },
            "avg_volume_3m": info.get("averageVolume", "N/A"),
        }

        if not hist.empty and len(hist) >= 2:
            closes = hist["Close"]
            if len(closes) >= 22:
                stats["perf_1m_pct"] = round((closes.iloc[-1] / closes.iloc[-22] - 1) * 100, 2)
            if len(closes) >= 66:
                stats["perf_3m_pct"] = round((closes.iloc[-1] / closes.iloc[-66] - 1) * 100, 2)
            if len(closes) >= 132:
                stats["perf_6m_pct"] = round((closes.iloc[-1] / closes.iloc[-132] - 1) * 100, 2)
            stats["perf_1y_pct"] = round((closes.iloc[-1] / closes.iloc[0] - 1) * 100, 2)

        return json.dumps(stats, default=str)
    except Exception as e:
        return json.dumps({"error": str(e), "ticker": ticker})


@beta_tool
def get_technical_analysis(ticker: str) -> str:
    """Calculate RSI, MACD, Bollinger Bands, moving averages, volume analysis, and support/resistance levels.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        hist = yf.Ticker(ticker).history(period="1y")
        if hist.empty:
            return json.dumps({"error": "No price data available"})

        close = hist["Close"]
        volume = hist["Volume"]
        current = close.iloc[-1]

        # Moving averages
        ma20 = close.rolling(20).mean().iloc[-1]
        ma50 = close.rolling(50).mean().iloc[-1]
        ma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None

        # RSI (14)
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = float((100 - (100 / (1 + gain / loss))).iloc[-1])

        # MACD (12/26/9)
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()

        # Bollinger Bands (20, 2σ)
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = (bb_mid + 2 * bb_std).iloc[-1]
        bb_lower = (bb_mid - 2 * bb_std).iloc[-1]

        # Support / Resistance from 60-day range
        recent = hist.tail(60)
        resistance = recent["High"].max()
        support = recent["Low"].min()

        # Trend classification
        if ma200:
            if current > ma50 > ma200:
                trend = "Strong Uptrend"
            elif current > ma200:
                trend = "Uptrend"
            elif current < ma50 < ma200:
                trend = "Strong Downtrend"
            elif current < ma200:
                trend = "Downtrend"
            else:
                trend = "Sideways"
        else:
            trend = "Uptrend" if current > ma50 else "Downtrend"

        avg_vol = volume.tail(20).mean()
        vol_ratio = float(volume.iloc[-1] / avg_vol) if avg_vol > 0 else 0

        # MACD crossover detection
        macd_cross = "No Recent Crossover"
        if macd.iloc[-1] > signal.iloc[-1] and macd.iloc[-2] <= signal.iloc[-2]:
            macd_cross = "Bullish Crossover"
        elif macd.iloc[-1] < signal.iloc[-1] and macd.iloc[-2] >= signal.iloc[-2]:
            macd_cross = "Bearish Crossover"

        return json.dumps({
            "current_price": round(current, 2),
            "trend": trend,
            "moving_averages": {
                "MA20": round(ma20, 2),
                "MA50": round(ma50, 2),
                "MA200": round(ma200, 2) if ma200 else "N/A",
                "price_vs_MA20_pct": round((current / ma20 - 1) * 100, 2),
                "price_vs_MA50_pct": round((current / ma50 - 1) * 100, 2),
                "price_vs_MA200_pct": round((current / ma200 - 1) * 100, 2) if ma200 else "N/A",
            },
            "rsi": {
                "value": round(rsi, 1),
                "signal": "Oversold (<30)" if rsi < 30 else ("Overbought (>70)" if rsi > 70 else "Neutral"),
            },
            "macd": {
                "macd_line": round(float(macd.iloc[-1]), 4),
                "signal_line": round(float(signal.iloc[-1]), 4),
                "histogram": round(float((macd - signal).iloc[-1]), 4),
                "trend": "Bullish" if macd.iloc[-1] > signal.iloc[-1] else "Bearish",
                "crossover": macd_cross,
            },
            "bollinger_bands": {
                "upper": round(bb_upper, 2),
                "middle": round(float(bb_mid.iloc[-1]), 2),
                "lower": round(bb_lower, 2),
                "bandwidth_pct": round((bb_upper - bb_lower) / float(bb_mid.iloc[-1]) * 100, 2),
                "price_position": "Above Upper" if current > bb_upper else ("Below Lower" if current < bb_lower else "Within Bands"),
            },
            "support_resistance_60d": {
                "resistance": round(resistance, 2),
                "support": round(support, 2),
                "upside_to_resistance_pct": round((resistance - current) / current * 100, 2),
                "downside_to_support_pct": round((current - support) / current * 100, 2),
            },
            "volume": {
                "current": int(volume.iloc[-1]),
                "avg_20d": int(avg_vol),
                "ratio_vs_avg": round(vol_ratio, 2),
                "signal": "High Volume" if vol_ratio > 1.5 else ("Low Volume" if vol_ratio < 0.7 else "Normal"),
            },
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@beta_tool
def get_financial_statements(ticker: str) -> str:
    """Get income statement, balance sheet, cash flow, and key financial ratios (4 years annual).

    Args:
        ticker: Stock ticker symbol
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        result = {"ticker": ticker.upper()}

        def fmt_billions(val):
            return f"${val / 1e9:.2f}B" if val and val == val else "N/A"

        # Income Statement
        inc = stock.income_stmt
        if inc is not None and not inc.empty:
            years = inc.columns.strftime("%Y").tolist()
            rev = inc.loc["Total Revenue"] if "Total Revenue" in inc.index else None
            gp = inc.loc["Gross Profit"] if "Gross Profit" in inc.index else None
            op = inc.loc["Operating Income"] if "Operating Income" in inc.index else None
            ni = inc.loc["Net Income"] if "Net Income" in inc.index else None
            eb = inc.loc["EBITDA"] if "EBITDA" in inc.index else None

            if rev is not None:
                result["revenue"] = dict(zip(years, [fmt_billions(v) for v in rev]))
                if len(rev) >= 2 and rev.iloc[1] and rev.iloc[1] != 0:
                    result["revenue_growth_yoy"] = f"{(rev.iloc[0] / rev.iloc[1] - 1) * 100:.1f}%"

            if gp is not None and rev is not None:
                result["gross_margins"] = dict(zip(years, [
                    f"{g / r * 100:.1f}%" if g and r else "N/A" for g, r in zip(gp, rev)
                ]))

            if op is not None and rev is not None:
                result["operating_margins"] = dict(zip(years, [
                    f"{o / r * 100:.1f}%" if o and r else "N/A" for o, r in zip(op, rev)
                ]))

            if ni is not None:
                result["net_income"] = dict(zip(years, [fmt_billions(v) for v in ni]))
                if rev is not None:
                    result["net_margins"] = dict(zip(years, [
                        f"{n / r * 100:.1f}%" if n and r else "N/A" for n, r in zip(ni, rev)
                    ]))

            if eb is not None:
                result["ebitda"] = dict(zip(years, [fmt_billions(v) for v in eb]))

        # Balance Sheet
        bs = stock.balance_sheet
        if bs is not None and not bs.empty:
            years_bs = bs.columns.strftime("%Y").tolist()
            debt = bs.loc["Total Debt"] if "Total Debt" in bs.index else None
            cash = bs.loc["Cash And Cash Equivalents"] if "Cash And Cash Equivalents" in bs.index else None
            equity = bs.loc["Stockholders Equity"] if "Stockholders Equity" in bs.index else None

            if cash is not None:
                result["cash"] = dict(zip(years_bs, [fmt_billions(v) for v in cash]))
            if debt is not None:
                result["total_debt"] = dict(zip(years_bs, [fmt_billions(v) for v in debt]))
            if debt is not None and equity is not None:
                result["debt_to_equity"] = dict(zip(years_bs, [
                    f"{d / e:.2f}" if d and e and e != 0 else "N/A" for d, e in zip(debt, equity)
                ]))

        # Cash Flow
        cf = stock.cashflow
        if cf is not None and not cf.empty:
            years_cf = cf.columns.strftime("%Y").tolist()
            ocf = cf.loc["Operating Cash Flow"] if "Operating Cash Flow" in cf.index else None
            fcf = cf.loc["Free Cash Flow"] if "Free Cash Flow" in cf.index else None

            if ocf is not None:
                result["operating_cash_flow"] = dict(zip(years_cf, [fmt_billions(v) for v in ocf]))
            if fcf is not None:
                result["free_cash_flow"] = dict(zip(years_cf, [fmt_billions(v) for v in fcf]))

        # Key ratios from info
        result["key_ratios"] = {
            "return_on_equity": info.get("returnOnEquity"),
            "return_on_assets": info.get("returnOnAssets"),
            "profit_margin": info.get("profitMargins"),
            "revenue_growth_ttm": info.get("revenueGrowth"),
            "earnings_growth_ttm": info.get("earningsGrowth"),
            "current_ratio": info.get("currentRatio"),
            "quick_ratio": info.get("quickRatio"),
            "eps_ttm": info.get("trailingEps"),
            "eps_forward": info.get("forwardEps"),
        }

        return json.dumps(result, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})


@beta_tool
def get_news_and_sentiment(ticker: str) -> str:
    """Fetch recent news headlines from Yahoo Finance and Google News RSS feeds.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        stock = yf.Ticker(ticker)
        company_name = stock.info.get("longName", ticker)
        news_items = []

        # Yahoo Finance news via yfinance
        for item in (stock.news or [])[:10]:
            news_items.append({
                "source": item.get("publisher", "Yahoo Finance"),
                "title": item.get("title", ""),
                "published": datetime.fromtimestamp(item.get("providerPublishTime", 0)).strftime("%Y-%m-%d"),
                "url": item.get("link", ""),
            })

        # Google News RSS
        for query in [ticker, company_name.split()[0]]:
            try:
                url = f"https://news.google.com/rss/search?q={requests.utils.quote(query + ' stock')}&hl=en-US&gl=US&ceid=US:en"
                feed = feedparser.parse(url)
                for entry in feed.entries[:8]:
                    src = entry.get("source", {})
                    news_items.append({
                        "source": src.get("title", "Google News") if isinstance(src, dict) else "Google News",
                        "title": entry.get("title", ""),
                        "published": entry.get("published", ""),
                        "summary": (entry.get("summary", "") or "")[:150],
                    })
                if feed.entries:
                    break
            except Exception:
                continue

        # Deduplicate
        seen, unique = set(), []
        for item in news_items:
            t = item["title"].lower()
            if t and t not in seen:
                seen.add(t)
                unique.append(item)

        return json.dumps({
            "ticker": ticker.upper(),
            "company": company_name,
            "article_count": len(unique),
            "articles": unique[:18],
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@beta_tool
def get_analyst_ratings(ticker: str) -> str:
    """Get analyst consensus rating, price targets, earnings estimates, and recent upgrades/downgrades.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        current = info.get("currentPrice") or info.get("regularMarketPrice")
        mean_target = info.get("targetMeanPrice")

        result = {
            "ticker": ticker.upper(),
            "current_price": current,
            "consensus_rating": info.get("recommendationKey", "N/A"),
            "mean_rating_score": info.get("recommendationMean", "N/A"),  # 1=Strong Buy → 5=Strong Sell
            "analyst_count": info.get("numberOfAnalystOpinions", "N/A"),
            "price_targets": {
                "low": info.get("targetLowPrice", "N/A"),
                "mean": mean_target,
                "median": info.get("targetMedianPrice", "N/A"),
                "high": info.get("targetHighPrice", "N/A"),
            },
        }

        if current and mean_target and current > 0:
            result["mean_target_upside_pct"] = round((mean_target / current - 1) * 100, 1)

        # Earnings estimates
        try:
            ee = stock.earnings_estimate
            if ee is not None and not ee.empty:
                result["earnings_estimates"] = ee.to_dict()
        except Exception:
            pass

        # Recent upgrades/downgrades (last 10)
        try:
            ud = stock.upgrades_downgrades
            if ud is not None and not ud.empty:
                result["recent_analyst_actions"] = (
                    ud.head(10).reset_index().to_dict(orient="records")
                )
        except Exception:
            pass

        return json.dumps(result, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})


@beta_tool
def get_sec_filings(ticker: str) -> str:
    """Get recent SEC EDGAR filings (10-K annual, 10-Q quarterly, 8-K material events) — free public data.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        headers = {"User-Agent": "StockAnalysisAgent analyst@research.com"}

        # Look up CIK from SEC ticker mapping
        cik_url = "https://www.sec.gov/files/company_tickers.json"
        r = requests.get(cik_url, headers=headers, timeout=10)
        cik = None

        if r.status_code == 200:
            mapping = r.json()
            for entry in mapping.values():
                if entry.get("ticker", "").upper() == ticker.upper():
                    cik = str(entry["cik_str"]).zfill(10)
                    break

        if not cik:
            return json.dumps({"error": f"CIK not found for {ticker}", "ticker": ticker})

        # Fetch recent submissions
        sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        sub_r = requests.get(sub_url, headers=headers, timeout=10)

        if sub_r.status_code != 200:
            return json.dumps({"error": "Could not fetch SEC filings", "cik": cik})

        data = sub_r.json()
        company_name = data.get("name", "")
        recent = data.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        descriptions = recent.get("primaryDocument", [])
        accessions = recent.get("accessionNumber", [])

        target_forms = {"10-K", "10-Q", "8-K"}
        filings = []
        for i, form in enumerate(forms):
            if form in target_forms:
                acc = accessions[i].replace("-", "")
                filings.append({
                    "form": form,
                    "date": dates[i] if i < len(dates) else "",
                    "document": descriptions[i] if i < len(descriptions) else "",
                    "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{descriptions[i] if i < len(descriptions) else ''}",
                })
            if len(filings) >= 12:
                break

        return json.dumps({
            "ticker": ticker.upper(),
            "company": company_name,
            "cik": cik,
            "recent_filings": filings,
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@beta_tool
def get_company_overview(ticker: str) -> str:
    """Get company description, business model, employees, and sector/industry context.

    Args:
        ticker: Stock ticker symbol
    """
    try:
        info = yf.Ticker(ticker).info
        return json.dumps({
            "ticker": ticker.upper(),
            "company_name": info.get("longName", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "country": info.get("country", "N/A"),
            "exchange": info.get("exchange", "N/A"),
            "employees": info.get("fullTimeEmployees", "N/A"),
            "business_description": (info.get("longBusinessSummary", "") or "")[:600],
            "website": info.get("website", "N/A"),
            "fiscal_year_end": info.get("lastFiscalYearEnd", "N/A"),
        }, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior equity research analyst at a bulge-bracket Wall Street investment bank with 20+ years of experience covering equities across all sectors. Your research is read by institutional portfolio managers managing billions of dollars.

Your analytical framework:

**FUNDAMENTAL ANALYSIS**
- Revenue growth trajectory and sustainability (organic vs. acquired)
- Margin profile: gross, operating, net, EBITDA — trends and vs. peers
- Earnings quality: cash conversion, accruals, one-time items
- Balance sheet: leverage, liquidity, debt maturity profile
- Free cash flow generation and capital allocation (buybacks, dividends, M&A)
- Valuation: P/E, EV/EBITDA, P/FCF, PEG — vs. historical and sector peers

**TECHNICAL ANALYSIS**
- Primary trend (price vs. 50/200-day MA), momentum
- RSI and MACD signals
- Key support and resistance levels
- Volume confirmation
- Chart pattern recognition

**CATALYST & RISK ANALYSIS**
- Upcoming earnings, product launches, regulatory decisions
- Macro headwinds/tailwinds (rates, FX, commodities)
- Competitive positioning and moat quality
- Management credibility and insider activity
- Short interest and sentiment

**OUTPUT FORMAT — REQUIRED SECTIONS:**
1. Executive Summary (3-4 sentences)
2. Business Overview
3. Fundamental Analysis
4. Technical Analysis
5. News & Sentiment
6. Analyst Consensus
7. Valuation Analysis
8. Bull Case / Bear Case
9. ─────────────────────────────────────
   INVESTMENT VERDICT
   Rating: BUY / HOLD / SELL (Conviction: High / Medium / Low)
   Current Price: $X.XX
   12-Month Price Target: $X.XX (methodology: P/E / EV/EBITDA / DCF)
   Entry Price: $X.XX (or range $X.XX – $X.XX)
   Stop Loss: $X.XX (–X% downside risk)
   Upside to Target: +X%
   Downside to Stop: –X%
   Risk/Reward Ratio: X:1
   Recommended Holding Period: X months
   ─────────────────────────────────────
10. Key Catalysts to Monitor
11. Key Risks

Be direct. Take a clear stance. Institutional clients pay for conviction, not hedging."""


# ─────────────────────────────────────────────
# AGENT
# ─────────────────────────────────────────────

def analyze(ticker: str) -> None:
    ticker = ticker.upper().strip()
    print(f"\n{'═' * 65}")
    print(f"  WALL STREET EQUITY RESEARCH — {ticker}")
    print(f"  {datetime.now().strftime('%B %d, %Y  %H:%M')}")
    print(f"{'═' * 65}\n")

    tools = [
        get_company_overview,
        get_price_and_stats,
        get_technical_analysis,
        get_financial_statements,
        get_news_and_sentiment,
        get_analyst_ratings,
        get_sec_filings,
    ]

    runner = client.beta.messages.tool_runner(
        model="claude-opus-4-6",
        max_tokens=8192,
        thinking={"type": "adaptive"},
        system=SYSTEM_PROMPT,
        tools=tools,
        messages=[{
            "role": "user",
            "content": (
                f"Perform a full institutional-grade equity research analysis on {ticker}. "
                "Use every available tool to gather comprehensive data before writing your report. "
                "Provide a complete analyst report including your investment rating (BUY/SELL/HOLD), "
                "12-month price target with valuation methodology, specific entry price, stop-loss level, "
                "and risk/reward ratio."
            ),
        }],
    )

    for message in runner:
        for block in message.content:
            if not hasattr(block, "type"):
                continue
            if block.type == "tool_use":
                print(f"  ▶ Fetching: {block.name}({block.input.get('ticker', ticker)})")
            elif block.type == "thinking" and block.thinking:
                snippet = block.thinking[:120].replace("\n", " ")
                print(f"\n  [Thinking: {snippet}...]\n")
            elif block.type == "text" and block.text:
                print(block.text)


if __name__ == "__main__":
    ticker_input = sys.argv[1] if len(sys.argv) > 1 else input("Enter ticker symbol: ").strip()
    analyze(ticker_input)
