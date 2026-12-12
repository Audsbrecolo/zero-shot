"""Conservative SI label parsing. Never evaluate an OCR string as a Pint expression."""

import math
import re
from functools import lru_cache
from itertools import combinations

import pint

NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,2})?")
ATOM = re.compile(r"(°C|%|[pnumkMG]?(?:mol|Hz|Pa|V|A|F|m|s|g|K|J|W|N|C|Ω|L)|cm|min|h)(?:\^([+-]?[0-9]))?")
SUPER = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "+-0123456789")
QUANTITIES = {
    "temperature": "K",
    "current": "A",
    "voltage": "V",
    "time": "s",
    "length": "m",
    "pressure": "Pa",
    "frequency": "Hz",
    "capacitance": "F",
    "current density": "A/cm^2",
}
ALIASES = {"°C": "degC", "%": "percent", "Ω": "ohm"}


@lru_cache(maxsize=1)
def _registry():
    return pint.UnitRegistry()


def parse(text):
    """Parse one quantity or axis label. Unknown notation remains unverified."""
    source = text.strip()
    label = re.fullmatch(r"([^()[\]]+?)\s*(?:\(([^()]+)\)|\[([^\[\]]+)\])", source)
    quantity = label[1].strip().lower() if label else None
    s = (label[2] or label[3]) if label else source
    s = s.strip().replace("μ", "u").replace("µ", "u").replace("−", "-")
    s = re.sub(r"[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + m[0].translate(SUPER), s)
    number = NUMBER.match(s)
    value = float(number[0]) if number else None
    if number:
        s = s[number.end() :].strip()
    if not s or len(s) > 48 or (value is not None and not math.isfinite(value)):
        return None
    s = re.sub(r"\s*([*/·])\s*", r"\1", s)
    parts = re.split(r"([*/·]|\s+)", s)
    if len(parts) > 9 or s.count("/") > 1:
        return None
    reg = _registry()
    unit = None
    for i in range(0, len(parts), 2):
        atom = ATOM.fullmatch(parts[i])
        if not atom or (atom[1] == "°C" and (atom[2] or len(parts) > 1)):
            return None
        exponent = int(atom[2] or 1)
        if not exponent:
            return None
        symbol = ALIASES.get(atom[1], atom[1].replace("Ω", "ohm"))
        try:
            factor = reg.Unit(symbol)
        except pint.UndefinedUnitError:
            return None
        if exponent != 1:
            factor = factor**exponent
        if unit is None:
            unit = factor
        elif parts[i - 1] == "/":
            unit = unit / factor
        else:
            unit = unit * factor
    try:
        base = reg.Quantity(value if value is not None else 1, unit).to_base_units()
    except (ArithmeticError, pint.PintError):
        return None
    if not math.isfinite(base.magnitude):
        return None
    result = dict(
        unit=s,
        dimension=str(base.dimensionality),
        base_unit=str(base.units),
        base_value=float(base.magnitude) if value is not None else None,
    )
    if quantity in QUANTITIES:
        result.update(
            quantity=quantity,
            expected_dimension_match=unit.dimensionality == reg.Unit(QUANTITIES[quantity]).dimensionality,
        )
    return result


def analyze(regions):
    readings, comparisons = {}, []
    for region in regions:
        reading = parse(region["text"])
        if reading:
            # Two scales of the same engine can repeat a systematic prefix error (μ/p).
            reading["verify_prefix"] = bool(re.search(r"(?:^|[ ·*/])[pu][A-Za-zΩ]", reading["unit"]))
            reading["uncertain"] = region["status"] != "agree" or reading["verify_prefix"]
        readings[region["id"]] = reading
    for (i, a), (j, b) in combinations(readings.items(), 2):
        if not a or not b:
            continue
        compatible = a["dimension"] == b["dimension"]
        row = dict(regions=[i, j], same_dimension=compatible, uncertain=a["uncertain"] or b["uncertain"])
        if compatible and None not in (a["base_value"], b["base_value"]):
            row["equivalent"] = math.isclose(a["base_value"], b["base_value"], rel_tol=1e-8)
        comparisons.append(row)
    return dict(readings=readings, comparisons=comparisons)
