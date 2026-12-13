"""Talk to the main agent in the terminal, without the GUI:  python run_cli.py

Arguments are optional; they are used as ready-made messages and answers, e.g. for a quick test:
    python run_cli.py "Run the analysis on 10% of the data" "yes" "yes"
"""
# [TR] Arayüz açılmazsa YEDEK PLAN: aynı konuşma terminalde (aynı Session sınıfı, aynı ajanlar, aynı log).
#   Satır işaretleri: ">>" başlatma mesajı, "<<" rapor, "tool" araç çağrısı, "!!" program kuralı, "?" soru, "=" son cevap.
import sys
import time

from urlagents.session import Session

ICONS = {"start": ">>", "report": "<<", "tool": "   tool", "refused": "!!", "question": "?", "final": "="}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    script = sys.argv[1:]
    session, shown = Session(), 0

    def read(prompt):
        if script:
            text = script.pop(0)
            print(f"{prompt}{text}")
            return text
        return input(prompt) if len(sys.argv) == 1 else None

    while (request := read("\nYou: ")):
        session.submit(request)
        while session.running or shown < len(session.log.events):
            for e in session.log.events[shown:]:
                shown += 1
                if e["kind"] in ICONS:
                    extra = f"  [{e['status']}, {e['seconds']} s, numbers: {e['number_check']}]" if e["kind"] == "report" else ""
                    extra += f"  ERROR {e['error']}" if e.get("error") else ""
                    print(f"{ICONS[e['kind']]} {e['from']} -> {e['to']}: {e['text']}{extra}", flush=True)
            if session.question:
                if session.question["details"]:
                    print("   (" + session.question["details"] + ")")
                session.question, answer = None, read("Your answer: ")
                session.answer(answer or "no")
            time.sleep(0.2)
    print("\nLLM usage:")
    for row in session.log.summary():
        print("  ", row)
    print("Log:", session.log.dir)


if __name__ == "__main__":
    main()
