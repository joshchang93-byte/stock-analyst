#!/usr/bin/env python3
"""
Wall Street Stock Analysis — Telegram Bot
Send a ticker or question, get an institutional research report back.
"""

import logging
import os

import anthropic
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")

client = anthropic.Anthropic()

# Store conversation history per user (supports follow-up questions)
conversations: dict[int, list] = {}

SYSTEM_PROMPT = """You are a senior Wall Street equity research analyst with 20+ years of experience. When given a stock ticker, perform a full institutional-grade analysis using web search and web fetch to gather live data from Yahoo Finance, SEC EDGAR, Reuters, Bloomberg, and CNBC.

Your report must include:
1. Executive Summary
2. Business Overview
3. Fundamental Analysis (revenue, margins, earnings, free cash flow, balance sheet)
4. Technical Analysis (trend, RSI, MACD, moving averages, support/resistance)
5. News & Sentiment (recent headlines and their implications)
6. Analyst Consensus (ratings and price targets)
7. Valuation Analysis (P/E, EV/EBITDA vs peers and historical)

End every report with this exact section:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INVESTMENT VERDICT
Rating: BUY / HOLD / SELL (Conviction: High/Medium/Low)
Current Price: $X.XX
12-Month Price Target: $X.XX
Entry Price: $X.XX – $X.XX
Stop Loss: $X.XX
Upside to Target: +X%
Downside to Stop: -X%
Risk/Reward Ratio: X:1
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Always state the date of data retrieved. Be direct and take a clear stance.
You can also answer follow-up questions about any stock you have already analysed."""


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📈 *Wall Street Stock Analysis Agent*\n\n"
        "Send me a ticker or a question:\n\n"
        "• `AAPL` — full research report\n"
        "• `Is NVDA a buy right now?`\n"
        "• `Compare MSFT vs GOOGL`\n"
        "• `What's Tesla's RSI?`\n\n"
        "Type /clear to start a fresh conversation.",
        parse_mode="Markdown",
    )


async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    conversations.pop(update.effective_user.id, None)
    await update.message.reply_text("Conversation cleared. Send a ticker to start a new analysis.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    user_text = update.message.text.strip()

    if user_id not in conversations:
        conversations[user_id] = []

    conversations[user_id].append({"role": "user", "content": user_text})

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    try:
        messages = conversations[user_id].copy()
        max_continuations = 5

        for _ in range(max_continuations):
            response = client.messages.create(
                model="claude-opus-4-6",
                max_tokens=8192,
                system=SYSTEM_PROMPT,
                tools=[
                    {"type": "web_search_20250305", "name": "web_search"},
                    {"type": "web_fetch_20250910", "name": "web_fetch"},
                ],
                messages=messages,
            )

            if response.stop_reason != "pause_turn":
                break

            # Server-side tool hit iteration limit — re-send to continue
            messages = [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": response.content},
            ]

        reply = next(
            (b.text for b in response.content if hasattr(b, "type") and b.type == "text"),
            "Analysis complete — no text response generated.",
        )

        # Save assistant reply to conversation history
        conversations[user_id].append({"role": "assistant", "content": reply})

        # Telegram max message length is 4096 characters — split if needed
        for i in range(0, len(reply), 4096):
            await update.message.reply_text(reply[i : i + 4096])

    except Exception as e:
        logging.error(f"Error: {e}")
        await update.message.reply_text(f"Something went wrong: {str(e)}")


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("TELEGRAM_BOT_TOKEN environment variable not set")

    app = (
    Application.builder()
    .token(token)
    .connect_timeout(30)
    .read_timeout(30)
    .write_timeout(30)
    .pool_timeout(30)
    .build()
)
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("clear", clear))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Bot is running... Press Ctrl+C to stop.")
    app.run_polling()


if __name__ == "__main__":
    main()
