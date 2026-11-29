import asyncio
import os
import sys

from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

import kino
from dialog import DialogSession
from kino import base_films_filename, create_client, load_films

WELCOME_TEXT = (
    "Привет! Я «Киноманьяк» — подбираю фильмы строго из проверенного каталога.\n\n"
    "Что я умею:\n"
    "• Подобрать 1–3 фильма по сложному запросу (на русском или казахском)\n"
    "• Задать один уточняющий вопрос, если запрос слишком общий\n"
    "• Показать новые варианты без повторов по слову «Ещё»\n"
    "• Запомнить исключения до конца разговора (например: «уже смотрел Начало»)\n\n"
    "Команды: /start, /reset — начать диалог заново, /help — подсказка."
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        print(
            "Ошибка: не задана переменная TELEGRAM_BOT_TOKEN.\n"
            "Создайте бота в @BotFather и добавьте TELEGRAM_BOT_TOKEN=... в локальный файл .env."
        )
        sys.exit(1)

    # Keep live Telegram chat logs separate from the benchmark calls.jsonl
    kino.LOG_FILE = Path("bot_calls.jsonl")

    films = load_films(base_films_filename)
    client, model = create_client()
    sessions: dict[int, DialogSession] = {}

    def get_session(chat_id: int) -> DialogSession:
        if chat_id not in sessions:
            sessions[chat_id] = DialogSession(films=films)
        return sessions[chat_id]

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat is None or update.message is None:
            return
        get_session(update.effective_chat.id).reset()
        await update.message.reply_text(WELCOME_TEXT)

    async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat is None or update.message is None:
            return
        get_session(update.effective_chat.id).reset()
        await update.message.reply_text("Диалог и список исключений сброшены. Какой фильм ищем?")

    async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message is None:
            return
        await update.message.reply_text(WELCOME_TEXT)

    async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat is None or update.message is None or not update.message.text:
            return
        session = get_session(update.effective_chat.id)
        reply = await asyncio.to_thread(
            session.handle_message,
            client,
            model,
            update.message.text,
        )
        await update.message.reply_text(reply.text)

    print(f"Бот «Киноманьяк» запущен (модель: {model}, фильмов в каталоге: {len(films)})")
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.run_polling()


if __name__ == "__main__":
    main()
