"""Checks a report: do its numbers come from the tools, and are all required fields in it?"""
# [TR] BU DOSYA NEDİR? [PDF 2.6] "The numbers in the reports must come from the tools, not from the LLM."
#   Bunu yalnızca prompt'ta söylemek yetmez (küçük LLM'ler sayı uydurabilir), program da denetler:
#   unverified_numbers : rapordaki her sayı araç sonuçlarında (yuvarlanmış veya % olarak) var mı?
#                        10'a kadar tam sayılar atlanır ("5 folds", "agent 4", liste numaraları).
#   missing_fields     : must_report alanlarından raporda yazılmayan var mı? Varsa program ekler.
# [TR] Zayıf yan (hoca sorarsa): program SAYILARI denetler, YORUMLARI denetlemez. Kesin sonuçlar için
#   Results & Analysis ekranına bakılır; oradaki her şey doğrudan araçlardan gelir.
import re

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*(?:e-?\d+)?%?", re.IGNORECASE)


def _values(token: str) -> list[tuple[float, int]]:
    """Possible (value, decimals) readings of a token: 1,234 may be 1234 or 1.234."""
    token = token.rstrip("%").lower()
    readings = []
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", token):
        readings.append((float(re.sub(r"[.,]", "", token)), 0))
    plain = token.replace(",", "") if "," in token and "." in token else token.replace(",", ".")
    try:
        mantissa = plain.split("e")[0]
        readings.append((float(plain), len(mantissa.split(".")[1]) if "." in mantissa else 0))
    except ValueError:
        pass
    return readings


def states_value(text: str, value) -> bool:
    """Is this value in the text? Numbers may be rounded or written as a percentage."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value).lower() in text.lower()
    return any(abs(value * scale - shown) <= 0.5 * 10 ** -decimals + 1e-9 if abs(value) >= 1e-3 else shown == value
               for token in NUMBER.findall(text) for shown, decimals in _values(token) for scale in (1, 100))


def missing_fields(text: str, facts: dict, fields: list[str]) -> list[str]:
    """Required fields of the tool results that a report does not state, as 'name = value'."""
    missing = []

    def search(node: dict, path: list[str]):
        for key, value in node.items():
            if isinstance(value, dict):
                search(value, path + [key])
            elif key in fields and not states_value(text, value):
                missing.append(".".join([p for p in path[1:] if p not in ("algorithms", "parameters", "scores")] + [key])
                               + f" = {value}")
    search(facts, [])
    return missing


def unverified_numbers(text: str, *sources: str) -> list[str]:
    """Numbers in `text` that appear in none of the sources, also not rounded or as a percentage."""
    known = {value for source in sources for token in NUMBER.findall(source) for value, _ in _values(token)}
    missing = []
    for token in NUMBER.findall(text):
        readings = _values(token)
        if any(value == int(value) and abs(value) <= 10 for value, _ in readings):
            continue                                       # list numbers, "5 folds", "agent 4"
        ok = any(abs(k * scale - value) <= 0.5 * 10 ** -decimals + 1e-9
                 for value, decimals in readings for k in known for scale in (1, 100))
        if not ok and token not in missing:
            missing.append(token)
    return missing
