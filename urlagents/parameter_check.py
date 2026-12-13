"""Checks that parameter values come from the user (or config.yaml) and were not invented by the LLM."""
# [TR] BU DOSYA NEDİR? Parametre değerlerinin kaynağını denetler. İki katman:
#   not_from_user     : ana ajan görev metnine kullanıcının yazmadığı/onaylamadığı bir değer koyduysa
#                       (ve bu varsayılan değilse) görev ajanı BAŞLATILMAZ (session.py -> invented_parameters).
#   differs_from_task : görev ajanı araca görev metnindekinden farklı bir değer verirse araç ÇALIŞMAZ
#                       (session.py -> _run_tool).
# [TR] Neden eklendi? Bir testte Ajan 3 kimse istemeden use_scheme_features=True verdi; Naive Bayes'in F1'i
#   0,39'dan 0,67'ye çıktı. Sayılar doğruydu ama deney yanlıştı.
# [TR] Varsayılanlar config.yaml'dan okunur (default_parameters). Yeni bir parametre config.yaml'a
#   eklenince burası onu otomatik tanır.
import re

from .number_check import NUMBER, _values

SHARES = {"test_size", "contamination"}          # between 0 and 1; '1%' means 0.01


def default_parameters(cfg: dict) -> dict[str, set]:
    """Parameter name -> default value(s). max_depth has two: one for the tree and one for the forest."""
    defaults = {"sample_percent": {cfg["data"]["sample_percent"]}, "test_size": {cfg["data"]["test_size"]},
                "cv_folds": {cfg["evaluation"]["cv_folds"]}}
    for section in (cfg["features"], cfg["outliers"], *cfg["algorithms"].values()):
        for name, value in section.items():
            defaults.setdefault(name, set()).add(value)
    return defaults


def named_parameters(text: str, defaults: dict[str, set]) -> dict:
    """Parameters that a task names with a value: 'with max_depth=10' -> {'max_depth': 10.0}"""
    found = {}
    for name in defaults:
        match = re.search(rf"\b{name}\b['\"`]?\s*(?:=|:|to|of|is)?\s*(true|false|-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*(%?)", text, re.I)
        if match:
            value = match[1].lower()
            found[name] = value == "true" if value in ("true", "false") else float(value)
            if match[2] and name in SHARES:
                found[name] = round(found[name] / 100, 10)
    return found


def _is_default(name, value, defaults) -> bool:
    return defaults[name] == {value}


def _mentioned(name: str, value, text: str) -> bool:
    """Is the value in the text? 0.25 may also be written as 25%. Switches have to be named."""
    if isinstance(value, bool):
        return bool(re.search(rf"{name}|scheme|http/https", text, re.I))
    numbers = {n for token in NUMBER.findall(text) for n, _ in _values(token)}
    return any(abs(n - value) < 1e-12 or abs(n / 100 - value) < 1e-12 for n in numbers)


def not_from_user(task: str, user_text: str, defaults: dict[str, set]) -> list[str]:
    """Values in a task of the main agent that are no defaults and that the user neither wrote nor approved."""
    return [f"{name}={value:g}" if not isinstance(value, bool) else f"{name}={value}"
            for name, value in named_parameters(task, defaults).items()
            if not _is_default(name, value, defaults) and not _mentioned(name, value, user_text)]


def differs_from_task(given: dict, available, task: str, defaults: dict[str, set]) -> str | None:
    """Compares the arguments of a tool call with the task. None if they agree, otherwise what to change."""
    named = named_parameters(task, defaults)
    for name in available:
        if name in named:
            if name in given and given[name] != named[name] or name not in given and not _is_default(name, named[name], defaults):
                return f"The task says {name}={named[name]}. Call the tool with this value."
        elif name in given and not _is_default(name, given[name], defaults) and (
                isinstance(given[name], bool) or not _mentioned(name, given[name], task)):
            return f"The task does not name {name}. Leave it out."
    return None
