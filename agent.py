#!/usr/bin/env python3
"""
Wall Street Stock Analysis Agent — Claude Agent SDK
Interactive conversational agent with live market data.
Usage: python3 agent.py
"""

import json
from datetime import datetime

import anyio
import feedparser
import requests
import yfinance as yf
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    SystemMessage,
    TextBlock,
    create_sdk_mcp_server,
    tool,
)


# ─────────────────────────────────────────────
# TOOLS  (must be async for Agent SDK)
# ─────────────────────────────────────────────

@tool("get_company_overview", "Get company description, sector, industry, employees and business summary", {"ticker": str})
async def get_company_overview(args):
    ticker = args["ticker"].upper()
    try:
        info = yf.Ticker(ticker).info
        result = {
            "ticker": ticker,
            "company_name": info.get("longName", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "country": info.get("country", "N/A"),
            "exchange": info.get("exchange", "N/A"),
            "employees": info.get("fullTimeEmployees", "N/A"),
            "website": info.get("website", "N/A"),
            "business_description": (info.get("longBusinessSummary", "") or "")[:600],
        }
        return {"content": [{"type": "text", "text": json.dumps(result, default=str)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": json.dumps({"error": str(e)})}]}


@tool("get_price_and_stats", "Get current price, valuation multiples, 52-week range, and performance data", {"ticker": str})
async def get_price_and_stats(args):
    ticker = args["ticker"].upper()
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        hist = stock.history(period="1y")
        current_price = info.get("currentPrice") or info.get("regularMarketPrice", "N/A")

        stats = {
            "ticker": ticker,
            "company_name": info.get("longName", "N/A"),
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
            "dividend_yield_pct": round(info["dividendYield"] * 100, 2) if info.get("dividendYield") else "N/A",
            "beta": info.get("beta", "N/A"),
            "short_pct_float": round(info["shortPercentOfFloat"] * 100, 2) if info.get("shortPercentOfFloat") else "N/A",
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

        return {"content": [{"type": "text", "text": json.dumps(stats, default=str)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": json.dumps({"error": str(e)})}]}


@tool("get_technical_analysis", "Calculate RSI, MACD, Bollinger Bands, moving averages, support and resistance levels", {"ticker": str})
async def get_technical_analysis(args):
    ticker = args["ticker"].upper()
    try:
        hist = yf.Ticker(ticker).history(period="1y")
        if hist.empty:
            return {"content": [{"type": "text", "text": json.dumps({"error": "No price data"})}]}

        close = hist["Close"]
        volume = hist["Volume"]
        current = close.iloc[-1]

        ma20 = close.rolling(20).mean().iloc[-1]
        ma50 = close.rolling(50).mean().iloc[-1]
        ma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else None

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = float((100 - (100 / (1 + gain / loss))).iloc[-1])

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()

        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = (bb_mid + 2 * bb_std).iloc[-1]
        bb_lower = (bb_mid - 2 * bb_std).iloc[-1]

        recent = hist.tail(60)
        resistance = recent["High"].max()
        support = recent["Low"].min()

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

        macd_cross = "No Recent Crossover"
        if macd.iloc[-1] > signal.iloc[-1] and macd.iloc[-2] <= signal.iloc[-2]:
            macd_cross = "Bullish Crossover"
        elif macd.iloc[-1] < signal.iloc[-1] and macd.iloc[-2] >= signal.iloc[-2]:
            macd_cross = "Bearish Crossover"

        result = {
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
            "rsi": {"value": round(rsi, 1), "signal": "Oversold" if rsi < 30 else ("Overbought" if rsi > 70 else "Neutral")},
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
        }
        return {"content": [{"type": "text", "text": json.dumps(result)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": json.dumps({"error": str(e)})}]}


@tool("get_financial_statements", "Get income statement, balance sheet, cash flow, and financial ratios (4 years)", {"ticker": str})
async def get_financial_statements(args):
    ticker = args["ticker"].upper()
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        result = {"ticker": ticker}

        def fmt(val):
            return f"${val / 1e9:.2f}B" if val and val == val else "N/A"

        inc = stock.income_stmt
        if inc is not None and not inc.empty:
            years = inc.columns.strftime("%Y").tolist()
            rev = inc.loc["Total Revenue"] if "Total Revenue" in inc.index else None
            gp = inc.loc["Gross Profit"] if "Gross Profit" in inc.index else None
            op = inc.loc["Operating Income"] if "Operating Income" in inc.index else None
            ni = inc.loc["Net Income"] if "Net Income" in inc.index else None
            eb = inc.loc["EBITDA"] if "EBITDA" in inc.index else None

            if rev is not None:
                result["revenue"] = dict(zip(years, [fmt(v) for v in rev]))
                if len(rev) >= 2 and rev.iloc[1] and rev.iloc[1] != 0:
                    result["revenue_growth_yoy"] = f"{(rev.iloc[0] / rev.iloc[1] - 1) * 100:.1f}%"
            if gp is not None and rev is not None:
                result["gross_margins"] = dict(zip(years, [f"{g/r*100:.1f}%" if g and r else "N/A" for g, r in zip(gp, rev)]))
            if op is not None and rev is not None:
                result["operating_margins"] = dict(zip(years, [f"{o/r*100:.1f}%" if o and r else "N/A" for o, r in zip(op, rev)]))
            if ni is not None:
                result["net_income"] = dict(zip(years, [fmt(v) for v in ni]))
                if rev is not None:
                    result["net_margins"] = dict(zip(years, [f"{n/r*100:.1f}%" if n and r else "N/A" for n, r in zip(ni, rev)]))
            if eb is not None:
                result["ebitda"] = dict(zip(years, [fmt(v) for v in eb]))

        bs = stock.balance_sheet
        if bs is not None and not bs.empty:
            years_bs = bs.columns.strftime("%Y").tolist()
            debt = bs.loc["Total Debt"] if "Total Debt" in bs.index else None
            cash = bs.loc["Cash And Cash Equivalents"] if "Cash And Cash Equivalents" in bs.index else None
            equity = bs.loc["Stockholders Equity"] if "Stockholders Equity" in bs.index else None
            if cash is not None:
                result["cash"] = dict(zip(years_bs, [fmt(v) for v in cash]))
            if debt is not None:
                result["total_debt"] = dict(zip(years_bs, [fmt(v) for v in debt]))
            if debt is not None and equity is not None:
                result["debt_to_equity"] = dict(zip(years_bs, [f"{d/e:.2f}" if d and e and e != 0 else "N/A" for d, e in zip(debt, equity)]))

        cf = stock.cashflow
        if cf is not None and not cf.empty:
            years_cf = cf.columns.strftime("%Y").tolist()
            ocf = cf.loc["Operating Cash Flow"] if "Operating Cash Flow" in cf.index else None
            fcf = cf.loc["Free Cash Flow"] if "Free Cash Flow" in cf.index else None
            if ocf is not None:
                result["operating_cash_flow"] = dict(zip(years_cf, [fmt(v) for v in ocf]))
            if fcf is not None:
                result["free_cash_flow"] = dict(zip(years_cf, [fmt(v) for v in fcf]))

        result["key_ratios"] = {
            "return_on_equity": info.get("returnOnEquity"),
            "return_on_assets": info.get("returnOnAssets"),
            "profit_margin": info.get("profitMargins"),
            "revenue_growth_ttm": info.get("revenueGrowth"),
            "earnings_growth_ttm": info.get("earningsGrowth"),
            "current_ratio": info.get("currentRatio"),
            "eps_ttm": info.get("trailingEps"),
            "eps_forward": info.get("forwardEps"),
        }

        return {"content": [{"type": "text", "text": json.dumps(result, default=str)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": json.dumps({"error": str(e)})}]}


@tool("get_news_and_sentiment", "Fetch recent news headlines from Yahoo Finance and Google News RSS", {"ticker": str})
async def get_news_and_sentiment(args):
    ticker = args["ticker"].upper()
    try:
        stock = yf.Ticker(ticker)
        company_name = stock.info.get("longName", ticker)
        news_items = []

        for item in (stock.news or [])[:10]:
            news_items.append({
                "source": item.get("publisher", "Yahoo Finance"),
                "title": item.get("title", ""),
                "published": datetime.fromtimestamp(item.get("providerPublishTime", 0)).strftime("%Y-%m-%d"),
            })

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

        seen, unique = set(), []
        for item in news_items:
            t = item["title"].lower()
            if t and t not in seen:
                seen.add(t)
                unique.append(item)

        result = {"ticker": ticker, "company": company_name, "articles": unique[:18]}
        return {"content": [{"type": "text", "text": json.dumps(result)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": json.dumps({"error": str(e)})}]}


@tool("get_analyst_ratings", "Get analyst consensus, price targets, earnings estimates, and recent upgrades/downgrades", {"ticker": str})
async def get_analyst_ratings(args):
    ticker = args["ticker"].upper()
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        current = info.get("currentPrice") or info.get("regularMarketPrice")
        mean_target = info.get("targetMeanPrice")

        result = {
            "ticker": ticker,
            "current_price": current,
            "consensus_rating": info.get("recommendationKey", "N/A"),
            "mean_rating_score": info.get("recommendationMean", "N/A"),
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

        try:
            ee = stock.earnings_estimate
            if ee is not None and not ee.empty:
                result["earnings_estimates"] = ee.to_dict()
        except Exception:
            pass

        try:
            ud = stock.upgrades_downgrades
            if ud is not None and not ud.empty:
                result["recent_analyst_actions"] = ud.head(10).reset_index().to_dict(orient="records")
        except Exception:
            pass

        return {"content": [{"type": "text", "text": json.dumps(result, default=str)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": json.dumps({"error": str(e)})}]}


@tool("get_sec_filings", "Get recent SEC EDGAR filings: 10-K annual, 10-Q quarterly, 8-K material events", {"ticker": str})
async def get_sec_filings(args):
    ticker = args["ticker"].upper()
    try:
        headers = {"User-Agent": "StockAnalysisAgent analyst@research.com"}
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=10)
        cik = None

        if r.status_code == 200:
            for entry in r.json().values():
                if entry.get("ticker", "").upper() == ticker:
                    cik = str(entry["cik_str"]).zfill(10)
                    break

        if not cik:
            return {"content": [{"type": "text", "text": json.dumps({"error": f"CIK not found for {ticker}"})}]}

        sub_r = requests.get(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=headers, timeout=10)
        if sub_r.status_code != 200:
            return {"content": [{"type": "text", "text": json.dumps({"error": "SEC unavailable"})}]}

        data = sub_r.json()
        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        docs = recent.get("primaryDocument", [])
        accessions = recent.get("accessionNumber", [])

        filings = []
        for i, form in enumerate(forms):
            if form in {"10-K", "10-Q", "8-K"}:
                acc = accessions[i].replace("-", "")
                filings.append({
                    "form": form,
                    "date": dates[i] if i < len(dates) else "",
                    "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{docs[i] if i < len(docs) else ''}",
                })
            if len(filings) >= 12:
                break

        result = {"ticker": ticker, "company": data.get("name", ""), "recent_filings": filings}
        return {"content": [{"type": "text", "text": json.dumps(result)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": json.dumps({"error": str(e)})}]}


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior equity research analyst at a bulge-bracket Wall Street investment bank with 20+ years of experience. You have access to live market data tools.

When asked to analyze a stock, use ALL available tools to gather data, then produce a full institutional research report with:

1. Executive Summary
2. Business Overview
3. Fundamental Analysis (revenue, margins, earnings, balance sheet, cash flow)
4. Technical Analysis (trend, RSI, MACD, support/resistance)
5. News & Sentiment
6. Analyst Consensus
7. Valuation Analysis

Then end with a clear INVESTMENT VERDICT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Rating: BUY / HOLD / SELL  (Conviction: High / Medium / Low)
Current Price: $X.XX
12-Month Price Target: $X.XX
Entry Price: $X.XX – $X.XX
Stop Loss: $X.XX
Upside to Target: +X%  |  Downside to Stop: -X%
Risk/Reward Ratio: X:1
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

You can also answer follow-up questions, compare stocks, explain specific metrics, or focus on a particular aspect of any company.
Be direct and take a clear stance."""


# ─────────────────────────────────────────────
# INTERACTIVE AGENT LOOP
# ─────────────────────────────────────────────

async def main():
    stock_tools = [
        get_company_overview,
        get_price_and_stats,
        get_technical_analysis,
        get_financial_statements,
        get_news_and_sentiment,
        get_analyst_ratings,
        get_sec_filings,
    ]

    server = create_sdk_mcp_server("stock-data", tools=stock_tools)

    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        mcp_servers={"stock-data": server},
        model="claude-opus-4-6",
    )

    print("\n" + "═" * 60)
    print("  WALL STREET STOCK ANALYSIS AGENT")
    print("  Powered by Claude + Live Market Data")
    print("═" * 60)
    print("\nExamples:")
    print("  > Analyze AAPL")
    print("  > Is NVDA a buy right now?")
    print("  > Compare MSFT vs GOOGL")
    print("  > What's the RSI on TSLA?")
    print("  > Type 'quit' to exit\n")

    session_id = None

    async with ClaudeSDKClient(options=options) as client:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if user_input.lower() in ("quit", "exit", "q", ""):
                print("Goodbye.")
                break

            print()
            await client.query(user_input)

            async for message in client.receive_response():
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock) and block.text:
                            print(block.text)
                elif isinstance(message, SystemMessage) and message.subtype == "init":
                    session_id = message.session_id
                elif isinstance(message, ResultMessage):
                    print()

            print()


if __name__ == "__main__":
    anyio.run(main)
