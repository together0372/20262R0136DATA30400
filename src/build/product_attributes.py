import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NUMBER = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\s+\d+/\d+|[./,]\d+)?)"
LENGTH_UNIT = r"(?:millimeters?|centimeters?|inches|inch|feet|foot|meters?|mm|cm|ft|in|[\"'])"
UNIT = (
    r"fluid ounces?|fl\.?\s*oz\.?|kilograms?|grams?|ounces?|pounds?|milliliters?|liters?|"
    r"kilowatts?|watts?|volts?|milliamps?[- ]?hours?|mah|mAh|tb|gb|mb|kw|kgs?|ml|lbs?|oz|g|l|w|v"
    rf"|{LENGTH_UNIT}"
)
SUFFIX = r"(?![a-z0-9])"
MEASURE = re.compile(rf"(?<![a-z0-9./])(?P<value>{NUMBER})\s*-?\s*(?P<unit>{UNIT}){SUFFIX}", re.I)
DIMENSIONS = re.compile(
    rf"(?<![a-z0-9.])(?P<a>{NUMBER})\s*[x×]\s*(?P<b>{NUMBER})"
    rf"(?:\s*[x×]\s*(?P<c>{NUMBER}))?\s*-?\s*(?P<unit>{LENGTH_UNIT}){SUFFIX}",
    re.I,
)
PACK_BEFORE = re.compile(r"\b(?:pack|package|set|bundle|box)\s+of\s+(\d{1,4})\b")
PACK_AFTER = re.compile(r"\b(\d{1,4})\s*[- ]?\s*(?:packs?|pcs|pieces|count|ct)\b")
CLOTHING = re.compile(r"\bsize\s*(?:is|was|of|:)?\s*(xxxl|xxl|xl|xs|large|medium|small|[sml])\b")
DEVICE = re.compile(
    r"\b(iphone|ipad|pixel|apple watch|galaxy(?:\s+[saz])?|kindle paperwhite|fire hd|echo dot)"
    r"\s*[- ]?\s*(\d{1,3})(?:\s+(pro max|pro|plus|mini|ultra|max|fe|se))?\b"
)
MODEL = re.compile(r"(?<![a-z0-9])(?:[a-z0-9]+(?:[-_.][a-z0-9]+){0,3})(?![a-z0-9])")
MODEL_LABEL = re.compile(r"\b(?:model|sku|part\s*(?:no|number)|mpn)\s*[:#-]?\s*$")
MODEL_FAMILY = re.compile(r"^([a-z]{2,})\d{2,}(?:[a-z]\d*)?$")
GENERIC_CODE = re.compile(
    r"^(?:(?:usb|hdmi|wi-?fi|bluetooth|pcie|ddr|ipx)\d*|\d+(?:[dksp]|x\d+|p|hz|v|w|mah|gb|tb|"
    r"mm|cm|in|ft|pcs|pc|pack|pk|ct|oz|lb|ml|kg|g|l|x)|[x\d]+|gen\d+)$"
)
COMPATIBLE = re.compile(
    r"\b(?:compatible\s+with|designed\s+for|made\s+for|replacement\s+for|fits?|fitting|"
    r"(?:use[ds]?|works?)\s+with|works?\s+on|for)\b"
)
PREVIOUS = re.compile(
    r"\b(?:compared\s+(?:to|with)|upgraded\s+from|instead\s+of|unlike|my\s+old|"
    r"previous(?:ly|\s+model)?|used\s+to\s+have|replacement\s+of)\b"
)
NEGATED = re.compile(
    r"\b(?:not|never|incompatible\s+with|(?:does|do|did|is|was)n'?t|won't|cannot)\b"
)
MEASURE_EXPLICIT = {
    "length": re.compile(
        r"\b(?:long|wide|width|height|tall|diameter|length|depth|size|measures?)\b"
    ),
    "mass": re.compile(r"\b(?:weight|weighs?|heavy)\b"),
    "volume": re.compile(r"\b(?:capacity|holds?|contains?|fluid|volume|tank|bottle)\b"),
    "voltage": re.compile(r"\b(?:voltage|volts?|power supply|input|output)\b"),
    "power": re.compile(r"\b(?:wattage|watts?|rated|power|input|output)\b"),
    "battery": re.compile(r"\b(?:battery|capacity)\b"),
    "ram": re.compile(r"\b(?:ram|ddr\d*|sdram)\b"),
    "storage": re.compile(r"\b(?:ssd|hdd|storage|hard drive|flash drive|sd card|disk)\b"),
}
RAM = re.compile(r"\b(?:ram|ddr\d*|sdram)\b")
STORAGE = re.compile(r"\b(?:ssd|hdd|storage|hard drive|flash drive|sd card|disk)\b")
WORD = re.compile(r"[a-z0-9]+")
CLAUSE = re.compile(r"[.!?,;\n]")

FRACTIONS = str.maketrans({"½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅓": " 1/3", "⅔": " 2/3"})
PUNCTUATION = str.maketrans({"−": "-", "–": "-", "—": "-", "‑": "-", "″": '"', "′": "'", "⁄": "/"})
UNITS = {
    "mm": ("length", 1),
    "cm": ("length", 10),
    "meters": ("length", 1000),
    "in": ("length", 25.4),
    "inch": ("length", 25.4),
    "inches": ("length", 25.4),
    '"': ("length", 25.4),
    "ft": ("length", 304.8),
    "feet": ("length", 304.8),
    "foot": ("length", 304.8),
    "'": ("length", 304.8),
    "g": ("mass", 1),
    "kg": ("mass", 1000),
    "oz": ("mass", 28.349523),
    "lb": ("mass", 453.59237),
    "ml": ("volume", 1),
    "l": ("volume", 1000),
    "floz": ("volume", 29.57353),
    "mb": ("data", 0.001),
    "gb": ("data", 1),
    "tb": ("data", 1000),
    "w": ("power", 1),
    "kw": ("power", 1000),
    "v": ("voltage", 1),
    "mah": ("battery", 1),
}
UNIT_ALIASES = {
    "millimeter": "mm",
    "millimeters": "mm",
    "centimeter": "cm",
    "centimeters": "cm",
    "meter": "meters",
    "gram": "g",
    "grams": "g",
    "kilogram": "kg",
    "kilograms": "kg",
    "kgs": "kg",
    "ounce": "oz",
    "ounces": "oz",
    "pound": "lb",
    "pounds": "lb",
    "lbs": "lb",
    "fluidounce": "floz",
    "fluidounces": "floz",
    "liter": "l",
    "liters": "l",
    "milliliter": "ml",
    "milliliters": "ml",
    "watt": "w",
    "watts": "w",
    "kilowatt": "kw",
    "kilowatts": "kw",
    "volt": "v",
    "volts": "v",
    "milliamphour": "mah",
    "milliamp-hour": "mah",
    "milliamphours": "mah",
    "milliamp-hours": "mah",
}
WEIGHTS = {
    "brand": 0.72,
    "model": 1.20,
    "device": 1.10,
    "pack": 0.65,
    "clothing": 0.60,
    "dimensions": 0.70,
    "length": 0.45,
    "mass": 0.42,
    "volume": 0.55,
    "ram": 0.75,
    "storage": 0.73,
    "data": 0.50,
    "power": 0.52,
    "voltage": 0.50,
    "battery": 0.54,
}
CONFLICT_WEIGHTS = {
    "model": 1.05,
    "device": 0.92,
    "pack": 0.78,
    "clothing": 0.68,
    "dimensions": 0.60,
    "length": 0.48,
    "mass": 0.43,
    "volume": 0.58,
    "ram": 0.70,
    "storage": 0.68,
    "power": 0.55,
    "voltage": 0.59,
    "battery": 0.58,
}
ATTRIBUTE_KINDS = tuple(WEIGHTS)


@dataclass(frozen=True)
class Attribute:
    kind: str
    value: tuple
    role: str
    confidence: float
    conflict: bool = False
    family: str = ""
    review: int = -1


@dataclass(frozen=True)
class Profile:
    groups: dict


def normalize(text):
    return (
        unicodedata.normalize("NFKC", str(text or "").translate(FRACTIONS))
        .translate(PUNCTUATION)
        .casefold()
    )


def _convert_number(text):
    if re.fullmatch(r"\d{1,3}(,\d{3})+(?:\.\d+)?", text):
        return float(text.replace(",", ""))
    if "/" not in text:
        return float(text.replace(",", "."))
    whole, fraction = text.rsplit(" ", 1) if " " in text else ("0", text)
    numerator, denominator = (int(part) for part in fraction.split("/"))
    return float(whole) + numerator / denominator if denominator else np.nan


def _near(text, start, end):
    before = re.split(CLAUSE, text[max(0, start - 54) : start])[-1]
    after = re.split(CLAUSE, text[end : min(len(text), end + 28)])[0]
    return before, after


def _role(before, source):
    if source == "review" and (PREVIOUS.search(before) or NEGATED.search(before[-25:])):
        return "ignore"
    mentions = list(COMPATIBLE.finditer(before))
    if mentions and len(before) - mentions[-1].end() < 26:
        return "compat"
    return "item"


def _numeric(match, text, source, review, dimension=False):
    before, after = _near(text, *match.span())
    role = _role(before, source)
    if role == "ignore":
        return None
    unit = re.sub(r"[.\s]", "", match["unit"])
    if unit == "in" and re.match(r"\s+(?:my|the|a|this|his|her|their|another|it)\b", after):
        return None
    kind, scale = UNITS[UNIT_ALIASES.get(unit, unit)]
    values = (
        [match[name] for name in ("a", "b", "c") if match[name] is not None]
        if dimension
        else [match["value"]]
    )
    numeric = tuple(sorted(scale * _convert_number(value) for value in values))
    if not all(np.isfinite(x) and x > 0 for x in numeric):
        return None
    context = before + " " + after
    if kind == "data":
        # Prevent RAM/storage from contradicting each other in multi-spec products.
        ram, storage = bool(RAM.search(context)), bool(STORAGE.search(context))
        kind = "ram" if ram and not storage else "storage" if storage and not ram else "data"
    explicit = kind in MEASURE_EXPLICIT and bool(MEASURE_EXPLICIT[kind].search(context))
    if dimension:
        kind = "dimensions"
        explicit = True
    if source == "title":
        confidence = 0.94
    elif source == "review":
        confidence = 0.86 if explicit else 0.63
    else:
        confidence = 0.78 if source == "features" and explicit else 0.51
    ranged = bool(re.search(r"\d\s*(?:-|to)\s*$", before))
    if ranged:
        confidence *= 0.6
    conflict = (
        kind in CONFLICT_WEIGHTS
        and confidence >= 0.78
        and role == "item"
        and (unit not in {"oz", "ounce", "ounces"} or explicit)
        and not ranged
    )
    return Attribute(kind, numeric, role, confidence, conflict, review=review)


def _model_entries(text, source, review, excluded):
    reserved = []
    for match in DEVICE.finditer(text):
        before, _ = _near(text, *match.span())
        role = _role(before, source)
        reserved.append(match.span())
        if role != "ignore":
            family, generation, variant = match.groups()
            confidence = 0.95 if source in {"title", "review"} else 0.72
            yield Attribute(
                "device",
                (int(generation), variant or ""),
                role,
                confidence,
                confidence >= 0.9,
                family,
                review,
            )
    for match in MODEL.finditer(text):
        token = match[0]
        value = re.sub(r"[^a-z0-9]", "", token)
        if not re.search(r"[a-z]", value) or not re.search(r"\d", value):
            continue
        if any(
            not (match.end() <= start or match.start() >= end)
            for start, end in (*excluded, *reserved)
        ):
            continue
        if GENERIC_CODE.fullmatch(value) or len(value) > 24:
            continue
        before, _ = _near(text, *match.span())
        explicit = bool(MODEL_LABEL.search(before))
        if len(value) < (3 if explicit else 4):
            continue
        role = _role(before, source)
        if role == "ignore":
            continue
        family = MODEL_FAMILY.fullmatch(value)
        confidence = 0.97 if explicit else 0.82 if source in {"review", "title"} else 0.56
        if re.fullmatch(r"\d{4}[a-z]", value):
            confidence *= 0.6
        trusted = explicit or (source == "title" and family is not None)
        yield Attribute(
            "model", (value,), role, confidence, trusted, family[1] if family else "", review
        )


def parse(text, source, review=-1):
    text = normalize(text)
    if not text:
        return []
    found = []
    reserved = []
    for is_dimension, pattern in ((True, DIMENSIONS), (False, MEASURE)):
        for match in pattern.finditer(text):
            if any(start <= match.start() < end for start, end in reserved):
                continue
            if is_dimension:
                reserved.append(match.span())
            entry = _numeric(match, text, source, review, is_dimension)
            if entry is not None:
                found.append(entry)
                if not is_dimension:
                    reserved.append(match.span())
    for kind, pattern in (("pack", PACK_BEFORE), ("pack", PACK_AFTER), ("clothing", CLOTHING)):
        for match in pattern.finditer(text):
            before, _ = _near(text, *match.span())
            role = _role(before, source)
            if role == "item":
                value = (
                    int(match[1])
                    if kind == "pack"
                    else {"small": "s", "medium": "m", "large": "l"}.get(match[1], match[1])
                )
                if kind != "pack" or value > 0:
                    confidence = 0.92 if source in {"title", "review"} else 0.68
                    found.append(
                        Attribute(
                            kind, (value,), role, confidence, confidence >= 0.9, review=review
                        )
                    )
            reserved.append(match.span())
    found.extend(_model_entries(text, source, review, reserved))
    return found


def profile(attributes):
    grouped = defaultdict(dict)
    for item in attributes:
        key = (item.family, item.value, item.review)
        bucket = grouped[item.kind, item.role]
        previous = bucket.get(key)
        if previous is None or (item.confidence, item.conflict) > (
            previous.confidence,
            previous.conflict,
        ):
            bucket[key] = item
    return Profile({key: tuple(bucket.values()) for key, bucket in grouped.items()})


def brand_key(store):
    label = re.sub(r"^(?:visit the|brand)\s*[: ]*", "", normalize(store))
    words = tuple(WORD.findall(re.sub(r"\s+store$", "", label)))
    if not 1 <= len(words) <= 5 or (
        len(words) == 1 and (len(words[0]) < 3 or words[0] in ENGLISH_STOP_WORDS)
    ):
        return ()
    return (
        words
        if any(word not in {"generic", "unbranded", "unknown", "default"} for word in words)
        else ()
    )


def catalog_profile(row):
    attributes = [
        value
        for field in ("title", "features", "description")
        for value in parse(row.get(field), field)
    ]
    brand = brand_key(row.get("store"))
    if brand:
        attributes.append(Attribute("brand", brand, "item", 0.9))
    return profile(attributes)


def query_profile(reviews, brands):
    attributes = []
    for i, review in enumerate(reviews):
        attributes.extend(parse(review, "review", i))
        text = normalize(review)
        tokens = list(WORD.finditer(text))
        words = [m[0] for m in tokens]
        max_length = min(5, len(words))
        for start, term in enumerate(tokens):
            for length in range(1, min(max_length, len(words) - start) + 1):
                name = tuple(words[start : start + length])
                if name in brands:
                    before, _ = _near(text, *term.span())
                    if _role(before, "review") == "item":
                        attributes.append(Attribute("brand", name, "item", 0.78, review=i))
    return profile(attributes)


def _match(a, b):
    if a.kind == "device" and a.family != b.family:
        return 0.0
    if a.kind in {"brand", "model", "clothing", "pack", "device"}:
        if a.value == b.value:
            return 1.0
        if a.kind == "device" and a.value[0] == b.value[0] and (not a.value[1] or not b.value[1]):
            return 0.52
        return 0.0
    if len(a.value) != len(b.value):
        return 0.0
    deviation = max(abs(x - y) / max(x, y) for x, y in zip(a.value, b.value, strict=True))
    return 1.0 if deviation <= 0.025 else 0.0


def _conflict(a, b):
    if not (a.conflict and b.conflict):
        return False
    if a.kind in {"device", "model"}:
        return a.family and a.family == b.family and not _match(a, b)
    if a.kind in {"pack", "clothing"}:
        return a.value != b.value
    if len(a.value) != len(b.value):
        return False
    return any(abs(x - y) / max(x, y) >= 0.12 for x, y in zip(a.value, b.value, strict=True))


def compare(query, candidate, include_repeated=True):
    matches, conflicts, repeated_conflicts = {}, {}, {}
    for (kind, role), references in query.groups.items():
        product = candidate.groups.get((kind, role), ())
        if not product:
            continue
        review_matches = {}
        for reference in references:
            nearest = max(_match(reference, value) * value.confidence for value in product)
            value = nearest * reference.confidence
            if value > 0:
                review_matches[reference.review] = max(
                    value, review_matches.get(reference.review, 0)
                )
        if review_matches:
            score = max(review_matches.values()) * (1 + 0.18 * min(2, len(review_matches) - 1))
            matches[kind] = max(matches.get(kind, 0), WEIGHTS[kind] * score)
            continue
        reliable = [value for value in references if value.conflict]
        if not reliable or kind not in CONFLICT_WEIGHTS:
            continue
        primary = [value for value in product if value.conflict]
        if not primary:
            continue
        first, second = reliable[0], primary[0]
        if any(not _match(first, value) for value in references):
            continue
        if any(not _match(second, value) for value in product if value.confidence >= 0.65):
            continue
        if _conflict(first, second):
            confidence = max(a.confidence for a in reliable) * max(b.confidence for b in primary)
            strength = CONFLICT_WEIGHTS[kind] * confidence
            conflicts[kind] = max(conflicts.get(kind, 0), strength)
            if include_repeated and (
                kind in {"device", "model"} or len({a.review for a in reliable}) >= 2
            ):
                repeated_conflicts[kind] = max(repeated_conflicts.get(kind, 0), strength)
    return matches, conflicts, repeated_conflicts
