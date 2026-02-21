"""Точка входа. Запуск: python3 main.py <файл.txt>"""

import json
import sys

from analyzer import analyze_call
from config import PROVIDER, MODEL


def main():
    if len(sys.argv) < 2:
        print("❌ Передайте файл транскрибации: python3 main.py <файл.txt>")
        sys.exit(1)

    filepath = sys.argv[1]
    with open(filepath, "r", encoding="utf-8") as f:
        transcript = f.read()

    print(f"📄 Файл: {filepath}")
    print(f"🤖 Провайдер: {PROVIDER} | Модель: {MODEL}\n")
    print("🔍 Извлекаю факты...\n")

    try:
        result = analyze_call(transcript)
        output = json.dumps(result, ensure_ascii=False, indent=2)
        print(output)

        with open("call_analysis_result.json", "w", encoding="utf-8") as f:
            f.write(output)
        print("\n💾 Сохранено в call_analysis_result.json")

    except Exception as e:
        print(f"❌ Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
