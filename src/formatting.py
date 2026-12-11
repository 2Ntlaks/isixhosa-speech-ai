"""Offline, zero-API caption formatter for Thetha Studio (isiXhosa, isiZulu, SA English).

Thetha's Whisper models are trained on `scoring.normalise()` targets (D-0010): lowercase,
no punctuation, hyphens converted to spaces (`e-Afrika` -> `e afrika`, `ka-2009` -> `ka 2009`).
This module restores human-readable casing, Nguni orthography, and punctuation locally on CPU
using deterministic linguistic rules + Silero VAD pause timing.

Design guarantees:
- 100% offline, pure Python stdlib, < 20 ms per file on CPU.
- Strict Word-Integrity Guard: every transformation only changes letter case, inserts
  punctuation (`.`, `,`, `?`), or joins split Nguni prefix-hyphens (`-`), so
  `scoring.normalise(raw) == scoring.normalise(formatted)` is guaranteed.
- Never invents, substitutes, or drops words.
"""
from __future__ import annotations

import re
import unicodedata

FORMAT_MODES = ("captions", "raw")

_FORMAT_ALIASES = {
    "captions": "captions",
    "caption": "captions",
    "smart": "captions",
    "formatted": "captions",
    "1": "captions",
    "true": "captions",
    "on": "captions",
    "raw": "raw",
    "0": "raw",
    "false": "raw",
    "off": "raw",
    "none": "raw",
}

# ---------------------------------------------------------------------------
# Strict Word-Integrity Guard (matches src/scoring.py::normalise exactly)
# ---------------------------------------------------------------------------

def normalise_words(text: str) -> str:
    """Exact mirror of `scoring.normalise` without importing jiwer."""
    text = re.sub(r"\[[^\]]*\]", " ", str(text))
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s']", " ", text)
    text = text.replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def verify_word_integrity(raw: str, formatted: str) -> bool:
    """Return True iff `formatted` preserves the exact normalised word sequence of `raw`."""
    return normalise_words(raw) == normalise_words(formatted)


def normalize_format_mode(value: str | bool | int | None, default: str = "captions") -> str:
    """Parse API/UI format query values into `'captions'` or `'raw'`."""
    if value is None:
        return default
    if isinstance(value, bool):
        return "captions" if value else "raw"
    key = str(value).strip().lower()
    if key in _FORMAT_ALIASES:
        return _FORMAT_ALIASES[key]
    raise ValueError(f"format must be 'captions' or 'raw' (got {value!r})")


# ---------------------------------------------------------------------------
# Domain-general South African, Nguni, and international lexicons
# ---------------------------------------------------------------------------

# Multi-word phrases (longest match applied first).
# Hyphenated targets like KwaZulu-Natal / COVID-19 / Wi-Fi remain 100% invariant under scoring.normalise().
MULTI_WORD_PHRASES: dict[tuple[str, ...], tuple[str, ...]] = {
    # South Africa & provinces / cities / landmarks
    ("south", "africa"): ("South", "Africa"),
    ("south", "african"): ("South", "African"),
    ("south", "africans"): ("South", "Africans"),
    ("mzantsi", "afrika"): ("Mzantsi", "Afrika"),
    ("umzantsi", "afrika"): ("uMzantsi", "Afrika"),
    ("emzantsi", "afrika"): ("eMzantsi", "Afrika"),
    ("womzantsi", "afrika"): ("woMzantsi", "Afrika"),
    ("zomzantsi", "afrika"): ("zoMzantsi", "Afrika"),
    ("yomzantsi", "afrika"): ("yoMzantsi", "Afrika"),
    ("lomzantsi", "afrika"): ("loMzantsi", "Afrika"),
    ("komzantsi", "afrika"): ("koMzantsi", "Afrika"),
    ("ngomzantsi", "afrika"): ("ngoMzantsi", "Afrika"),
    ("lasemzantsi", "afrika"): ("laseMzantsi", "Afrika"),
    ("wasemzantsi", "afrika"): ("waseMzantsi", "Afrika"),
    ("yasemzantsi", "afrika"): ("yaseMzantsi", "Afrika"),
    ("sasemzantsi", "afrika"): ("saseMzantsi", "Afrika"),
    ("zasemzantsi", "afrika"): ("zaseMzantsi", "Afrika"),
    ("ningizimu", "afrika"): ("Ningizimu", "Afrika"),
    ("iningizimu", "afrika"): ("iNingizimu", "Afrika"),
    ("eningizimu", "afrika"): ("eNingizimu", "Afrika"),
    ("waseningizimu", "afrika"): ("waseNingizimu", "Afrika"),
    ("yaseningizimu", "afrika"): ("yaseNingizimu", "Afrika"),
    ("saseningizimu", "afrika"): ("saseNingizimu", "Afrika"),
    ("zaseningizimu", "afrika"): ("zaseNingizimu", "Afrika"),
    ("laseningizimu", "afrika"): ("laseNingizimu", "Afrika"),
    ("kwaseningizimu", "afrika"): ("kwaseNingizimu", "Afrika"),
    ("naseningizimu", "afrika"): ("naseNingizimu", "Afrika"),
    ("baseningizimu", "afrika"): ("baseNingizimu", "Afrika"),
    ("kwazulu", "natal"): ("KwaZulu-Natal",),
    ("cape", "town"): ("Cape", "Town"),
    ("eastern", "cape"): ("Eastern", "Cape"),
    ("western", "cape"): ("Western", "Cape"),
    ("northern", "cape"): ("Northern", "Cape"),
    ("free", "state"): ("Free", "State"),
    ("port", "elizabeth"): ("Port", "Elizabeth"),
    ("east", "london"): ("East", "London"),
    ("cape", "flats"): ("Cape", "Flats"),
    ("table", "mountain"): ("Table", "Mountain"),
    ("robben", "island"): ("Robben", "Island"),
    ("bush", "radio"): ("Bush", "Radio"),
    ("daily", "maverick"): ("Daily", "Maverick"),
    ("pick", "n", "pay"): ("Pick", "n", "Pay"),
    ("cell", "c"): ("Cell", "C"),
    ("hugging", "face"): ("Hugging", "Face"),
    # Well-known South African public figures
    ("nelson", "mandela"): ("Nelson", "Mandela"),
    ("cyril", "ramaphosa"): ("Cyril", "Ramaphosa"),
    ("desmond", "tutu"): ("Desmond", "Tutu"),
    ("thabo", "mbeki"): ("Thabo", "Mbeki"),
    ("jacob", "zuma"): ("Jacob", "Zuma"),
    ("oliver", "tambo"): ("Oliver", "Tambo"),
    ("steve", "biko"): ("Steve", "Biko"),
    # Major world regions / countries / bodies
    ("united", "states"): ("United", "States"),
    ("united", "kingdom"): ("United", "Kingdom"),
    ("united", "nations"): ("United", "Nations"),
    ("european", "union"): ("European", "Union"),
    ("african", "union"): ("African", "Union"),
    ("new", "york"): ("New", "York"),
    ("new", "zealand"): ("New", "Zealand"),
    ("hong", "kong"): ("Hong", "Kong"),
    ("saudi", "arabia"): ("Saudi", "Arabia"),
    ("sri", "lanka"): ("Sri", "Lanka"),
    ("costa", "rica"): ("Costa", "Rica"),
    ("puerto", "rico"): ("Puerto", "Rico"),
    ("sierra", "leone"): ("Sierra", "Leone"),
    ("burkina", "faso"): ("Burkina", "Faso"),
    ("south", "korea"): ("South", "Korea"),
    ("north", "korea"): ("North", "Korea"),
    ("middle", "east"): ("Middle", "East"),
    ("world", "cup"): ("World", "Cup"),
    ("world", "war"): ("World", "War"),
    ("covid", "19"): ("COVID-19",),
    ("wi", "fi"): ("Wi-Fi",),
}

# Standalone proper nouns, places, languages, institutions, and brands (unambiguous lowercase keys).
PROPER_NOUNS: dict[str, str] = {
    # Languages (English & Nguni bare stems)
    "xhosa": "Xhosa", "zulu": "Zulu", "afrikaans": "Afrikaans", "english": "English",
    "sotho": "Sotho", "sesotho": "Sesotho", "setswana": "Setswana", "tswana": "Tswana",
    "sepedi": "Sepedi", "pedi": "Pedi", "siswati": "siSwati", "swati": "Swati",
    "tshivenda": "Tshivenda", "venda": "Venda", "xitsonga": "Xitsonga", "tsonga": "Tsonga",
    "ndebele": "Ndebele", "nguni": "Nguni", "swahili": "Swahili", "kiswahili": "Kiswahili",
    "french": "French", "spanish": "Spanish", "german": "German", "portuguese": "Portuguese",
    "italian": "Italian", "arabic": "Arabic", "chinese": "Chinese", "japanese": "Japanese",
    "russian": "Russian", "hindi": "Hindi", "latin": "Latin", "greek": "Greek",
    "dutch": "Dutch", "korean": "Korean", "catalan": "Catalan", "turkish": "Turkish",
    # South African cities, provinces, regions, landmarks
    "gauteng": "Gauteng", "mpumalanga": "Mpumalanga", "limpopo": "Limpopo",
    "kwazulu": "KwaZulu", "natal": "Natal", "transkei": "Transkei", "ciskei": "Ciskei",
    "zululand": "Zululand", "pondoland": "Pondoland", "karoo": "Karoo", "kalahari": "Kalahari",
    "drakensberg": "Drakensberg",
    "johannesburg": "Johannesburg", "pretoria": "Pretoria", "tshwane": "Tshwane",
    "durban": "Durban", "ethekwini": "eThekwini", "soweto": "Soweto", "bellville": "Bellville",
    "stellenbosch": "Stellenbosch", "polokwane": "Polokwane", "bloemfontein": "Bloemfontein",
    "kimberley": "Kimberley", "nelspruit": "Nelspruit", "mbombela": "Mbombela",
    "pietermaritzburg": "Pietermaritzburg", "mthatha": "Mthatha", "umtata": "Umtata",
    "gqeberha": "Gqeberha", "qonce": "Qonce", "makhanda": "Makhanda", "grahamstown": "Grahamstown",
    "knysna": "Knysna", "george": "George", "paarl": "Paarl", "worcester": "Worcester",
    "khayelitsha": "Khayelitsha", "gugulethu": "Gugulethu", "athlone": "Athlone",
    "sandton": "Sandton", "midrand": "Midrand", "centurion": "Centurion",
    "umlazi": "Umlazi", "kwamashu": "KwaMashu", "hammanskraal": "Hammanskraal",
    "mamelodi": "Mamelodi", "soshanguve": "Soshanguve", "atteridgeville": "Atteridgeville",
    "tembisa": "Tembisa", "alexandra": "Alexandra",
    # Continents, countries, major world cities & oceans
    "afrika": "Afrika", "afrikha": "Afrikha", "africa": "Africa", "african": "African",
    "africans": "Africans", "yurophu": "Yurophu", "europe": "Europe", "european": "European",
    "asia": "Asia", "asian": "Asian", "eshiya": "Eshiya", "asiya": "Asiya",
    "america": "America", "american": "American", "americans": "Americans",
    "melika": "Melika", "amerika": "Amerika",
    "australia": "Australia", "australian": "Australian", "ostreliya": "Ostreliya",
    "antarctica": "Antarctica", "arctic": "Arctic",
    "atlantic": "Atlantic", "pacific": "Pacific", "mediterranean": "Mediterranean",
    "sahara": "Sahara", "nile": "Nile", "amazon": "Amazon",
    "kenya": "Kenya", "nigeria": "Nigeria", "zimbabwe": "Zimbabwe", "namibia": "Namibia",
    "botswana": "Botswana", "lesotho": "Lesotho", "eswatini": "Eswatini", "swaziland": "Swaziland",
    "mozambique": "Mozambique", "ghana": "Ghana", "ethiopia": "Ethiopia", "tanzania": "Tanzania",
    "uganda": "Uganda", "rwanda": "Rwanda", "zambia": "Zambia", "malawi": "Malawi",
    "angola": "Angola", "congo": "Congo", "kongo": "Kongo", "cameroon": "Cameroon",
    "senegal": "Senegal", "sudan": "Sudan", "somalia": "Somalia", "morocco": "Morocco",
    "algeria": "Algeria", "tunisia": "Tunisia", "libya": "Libya", "egypt": "Egypt",
    "madagascar": "Madagascar", "mauritius": "Mauritius",
    "britain": "Britain", "british": "British", "brithani": "Brithani",
    "england": "England", "scotland": "Scotland", "wales": "Wales", "ireland": "Ireland",
    "france": "France", "germany": "Germany", "jamani": "Jamani", "spain": "Spain",
    "italy": "Italy", "portugal": "Portugal", "greece": "Greece", "netherlands": "Netherlands",
    "belgium": "Belgium", "switzerland": "Switzerland", "austria": "Austria",
    "poland": "Poland", "ukraine": "Ukraine", "russia": "Russia", "rashiya": "Rashiya",
    "sweden": "Sweden", "norway": "Norway", "finland": "Finland", "denmark": "Denmark",
    "iceland": "Iceland", "greenland": "Greenland", "hungary": "Hungary",
    "china": "China", "shayina": "Shayina", "tshayina": "Tshayina",
    "japan": "Japan", "japani": "Japani", "india": "India", "indiya": "Indiya",
    "pakistan": "Pakistan", "afghanistan": "Afghanistan", "iran": "Iran", "iraq": "Iraq",
    "israel": "Israel", "palestine": "Palestine", "syria": "Syria", "lebanon": "Lebanon",
    "jordan": "Jordan", "korea": "Korea", "vietnam": "Vietnam", "thailand": "Thailand",
    "indonesia": "Indonesia", "philippines": "Philippines", "malaysia": "Malaysia",
    "singapore": "Singapore", "taiwan": "Taiwan",
    "canada": "Canada", "khanada": "Khanada", "mexico": "Mexico", "meksiko": "Meksiko",
    "brazil": "Brazil", "brazili": "Brazili", "argentina": "Argentina", "chile": "Chile",
    "peru": "Peru", "colombia": "Colombia", "venezuela": "Venezuela", "cuba": "Cuba",
    "jamaica": "Jamaica", "haiti": "Haiti",
    "london": "London", "paris": "Paris", "pherisi": "Pherisi", "berlin": "Berlin",
    "rome": "Rome", "roma": "Roma", "madrid": "Madrid", "moscow": "Moscow",
    "tokyo": "Tokyo", "beijing": "Beijing", "shanghai": "Shanghai", "seoul": "Seoul",
    "cairo": "Cairo", "lagos": "Lagos", "nairobi": "Nairobi", "harare": "Harare",
    "maputo": "Maputo", "windhoek": "Windhoek", "gaborone": "Gaborone", "maseru": "Maseru",
    "mbabane": "Mbabane", "washington": "Washington", "california": "California",
    "texas": "Texas", "florida": "Florida", "chicago": "Chicago", "boston": "Boston",
    "sydney": "Sydney", "melbourne": "Melbourne", "toronto": "Toronto",
    "mumbai": "Mumbai", "delhi": "Delhi", "istanbul": "Istanbul", "athens": "Athens",
    "vienna": "Vienna", "dublin": "Dublin", "cambridge": "Cambridge", "oxford": "Oxford",
    # Months & days (unambiguous forms only; omits English "may" and "march" to avoid verb/modal collisions)
    "january": "January", "february": "February", "april": "April",
    "june": "June", "july": "July", "august": "August", "september": "September",
    "october": "October", "november": "November", "december": "December",
    "januwari": "Januwari", "februwari": "Februwari", "febhuwari": "Febhuwari",
    "ephreli": "Ephreli", "apreli": "Apreli", "julayi": "Julayi",
    "agasti": "Agasti", "agusti": "Agusti", "septemba": "Septemba", "septhemba": "Septhemba",
    "oktobha": "Oktobha", "okthoba": "Okthoba", "novemba": "Novemba", "disemba": "Disemba",
    "monday": "Monday", "tuesday": "Tuesday", "wednesday": "Wednesday",
    "thursday": "Thursday", "friday": "Friday", "saturday": "Saturday", "sunday": "Sunday",
    # SA brands, broadcasters, institutions, sports & tech
    "whatsapp": "WhatsApp", "youtube": "YouTube", "facebook": "Facebook",
    "tiktok": "TikTok", "instagram": "Instagram", "linkedin": "LinkedIn",
    "twitter": "Twitter", "google": "Google", "microsoft": "Microsoft",
    "android": "Android", "iphone": "iPhone", "ipad": "iPad", "netflix": "Netflix",
    "spotify": "Spotify", "eskom": "Eskom", "telkom": "Telkom", "vodacom": "Vodacom",
    "capitec": "Capitec", "nedbank": "Nedbank", "absa": "Absa", "sasol": "Sasol",
    "transnet": "Transnet", "shoprite": "Shoprite", "takealot": "Takealot",
    "woolworths": "Woolworths", "dstv": "DStv", "supersport": "SuperSport",
    "enca": "eNCA", "news24": "News24", "sowetan": "Sowetan",
    "sadilar": "SADiLaR", "masakhane": "Masakhane", "sanparks": "SANParks",
    "wits": "Wits", "thetha": "Thetha", "springboks": "Springboks",
    "mandela": "Mandela", "ramaphosa": "Ramaphosa",
}

# Unambiguous acronyms (checked against FLEURS xh/zu to avoid colliding with Nguni/English words like ngo/us/who/da/up).
ACRONYMS: dict[str, str] = {
    "sabc": "SABC", "cput": "CPUT", "uct": "UCT", "ukzn": "UKZN", "uwc": "UWC",
    "uj": "UJ", "unisa": "UNISA", "nmu": "NMU", "ufh": "UFH", "wsu": "WSU",
    "dut": "DUT", "tut": "TUT", "vut": "VUT",
    "anc": "ANC", "eff": "EFF", "ifp": "IFP", "udm": "UDM", "pac": "PAC",
    "bosa": "BOSA", "mdda": "MDDA", "pmg": "PMG", "popia": "POPIA", "paia": "PAIA",
    "sars": "SARS", "saps": "SAPS", "sandf": "SANDF", "sassa": "SASSA",
    "nsfas": "NSFAS", "nhi": "NHI", "npa": "NPA", "siu": "SIU", "iec": "IEC",
    "icasa": "ICASA", "csir": "CSIR", "nrf": "NRF", "dtic": "DTIC",
    "sarb": "SARB", "jse": "JSE", "prasa": "PRASA", "saa": "SAA", "sanral": "SANRAL",
    "kzn": "KZN", "rsa": "RSA", "zar": "ZAR", "mtn": "MTN", "fnb": "FNB",
    "hiv": "HIV", "gdp": "GDP", "un": "UN", "eu": "EU", "uk": "UK", "usa": "USA",
    "ai": "AI", "bbc": "BBC", "cnn": "CNN", "fbi": "FBI", "cia": "CIA",
    "nasa": "NASA", "nato": "NATO", "fifa": "FIFA", "nba": "NBA", "imf": "IMF",
    "pdf": "PDF", "sms": "SMS", "gps": "GPS", "usb": "USB", "dvd": "DVD", "tv": "TV",
    "ceo": "CEO", "cfo": "CFO", "mp": "MP", "mec": "MEC", "npo": "NPO", "sme": "SME",
    "vat": "VAT", "url": "URL", "api": "API", "phd": "PhD", "covid": "COVID",
    "ph": "pH",
}

# Acronyms and Nguni place stems that collide with common words when standalone (e.g., "us", "who", "id", "kapa"),
# so they ONLY become cased/hyphenated when immediately preceded by a Nguni hyphen-prefix (`e-US`, `i-WHO`, `e-Kapa`).
PREFIX_ONLY_PROPER: dict[str, str] = {
    "us": "US",
    "who": "WHO",
    "id": "ID",
    "atm": "ATM",
    "pin": "PIN",
    "sim": "SIM",
    "ngo": "NGO",
    "da": "DA",
    "mk": "MK",
    "aids": "AIDS",
    "sa": "SA",
    "kapa": "Kapa",
    "goli": "Goli",
    "thekwini": "Thekwini",
    "bhayi": "Bhayi",
    "monti": "Monti",
    "pitoli": "Pitoli",
    "rhawutini": "Rhawutini",
}

# ---------------------------------------------------------------------------
# Productive Nguni morphology: attached prefix + proper stem -> internal cap
# ---------------------------------------------------------------------------

_NGUNI_LANG_PREFIXES = (
    "njengesi", "njenge", "ngesi", "kwesi", "lwesi", "nesi", "sesi", "yesi", "lesi", "wesi", "zesi", "besi", "isi",
)
_NGUNI_LANG_STEMS: dict[str, str] = {
    "xhosa": "Xhosa", "zulu": "Zulu", "ngesi": "Ngesi", "ngisi": "Ngisi",
    "bhulu": "Bhulu", "suthu": "Suthu", "sotho": "Sotho", "swati": "Swati",
    "swazi": "Swazi", "ndebele": "Ndebele", "tswana": "Tswana", "pedi": "Pedi",
    "venda": "Venda", "tsonga": "Tsonga", "frentshi": "Frentshi", "jamani": "Jamani",
    "phuthukezi": "Phuthukezi", "arabhu": "Arabhu", "latini": "Latini",
    "ntaliyane": "Ntaliyane", "tshayina": "Tshayina", "shayina": "Shayina",
    "rashiya": "Rashiya", "spenishi": "Spenishi", "sipanishi": "Sipanishi",
    "english": "English", "spanish": "Spanish", "french": "French", "catalan": "Catalan",
}

_NGUNI_PEOPLE_PREFIXES = (
    "ngama", "kwama", "ngaba", "kwaba", "nama", "kama", "kuma", "wama", "yama",
    "zama", "lama", "sama", "naba", "kaba", "kuba", "waba", "yaba", "zaba",
    "laba", "saba", "ngum", "ama", "aba", "umu", "kum", "wom", "yom", "lom",
    "som", "zom", "um", "om",
)
_NGUNI_PEOPLE_STEMS: dict[str, str] = {
    "xhosa": "Xhosa", "zulu": "Zulu", "bhulu": "Bhulu", "ngesi": "Ngesi",
    "ngisi": "Ngisi", "suthu": "Suthu", "swati": "Swati", "swazi": "Swazi",
    "ndebele": "Ndebele", "tswana": "Tswana", "pedi": "Pedi", "venda": "Venda",
    "tsonga": "Tsonga", "juda": "Juda", "bhokobhoko": "Bhokobhoko",
    "jamani": "Jamani", "melika": "Melika", "amerika": "Amerika",
    "yurophu": "Yurophu", "afrika": "Afrika", "afrikha": "Afrikha",
    "brithani": "Brithani", "frentshi": "Frentshi", "tshayina": "Tshayina",
    "shayina": "Shayina",
}

_NGUNI_PLACE_PREFIXES = (
    "njenge", "njengo", "kwase", "ngase", "lwase", "owase", "oyase", "ezase", "abase",
    "yase", "wase", "sase", "zase", "lase", "base", "nase", "nobu", "yaku",
    "ase", "ese", "ose", "kwa", "kwe", "kwi", "nge", "ngo", "ngu",
    "ku", "ka", "ye", "we", "le", "se", "ze", "be", "ne", "e", "i", "u",
)
_NGUNI_PLACE_STEMS: dict[str, str] = {
    "afrika": "Afrika", "afrikha": "Afrikha", "africa": "Africa",
    "kapa": "Kapa", "goli": "Goli", "thekwini": "Thekwini", "bhayi": "Bhayi",
    "monti": "Monti", "pitoli": "Pitoli", "tshwane": "Tshwane", "rhawutini": "Rhawutini",
    "gauteng": "Gauteng", "limpopo": "Limpopo", "kwazulu": "KwaZulu",
    "melika": "Melika", "amerika": "Amerika", "america": "America",
    "yurophu": "Yurophu", "europe": "Europe", "eshiya": "Eshiya", "asiya": "Asiya",
    "jamani": "Jamani", "germany": "Germany", "brithani": "Brithani", "britain": "Britain",
    "frentshi": "Frentshi", "fransi": "Fransi", "france": "France",
    "pherisi": "Pherisi", "paris": "Paris", "roma": "Roma", "rome": "Rome",
    "shayina": "Shayina", "tshayina": "Tshayina", "china": "China",
    "indiya": "Indiya", "india": "India", "rashiya": "Rashiya", "russia": "Russia",
    "japani": "Japani", "japan": "Japan", "ostreliya": "Ostreliya", "australia": "Australia",
    "khanada": "Khanada", "canada": "Canada", "meksiko": "Meksiko", "mexico": "Mexico",
    "brazili": "Brazili", "brazil": "Brazil", "argentina": "Argentina", "chile": "Chile",
    "gibhithe": "Gibhithe", "yiputa": "Yiputa", "egypt": "Egypt",
    "kenya": "Kenya", "nigeria": "Nigeria", "zimbabwe": "Zimbabwe", "namibia": "Namibia",
    "botswana": "Botswana", "lesotho": "Lesotho", "eswatini": "Eswatini",
    "mozambique": "Mozambique", "ghana": "Ghana", "ethiopia": "Ethiopia",
    "tanzania": "Tanzania", "uganda": "Uganda", "zambia": "Zambia", "malawi": "Malawi",
    "angola": "Angola", "morocco": "Morocco", "madagascar": "Madagascar",
    "finland": "Finland", "greenland": "Greenland", "sweden": "Sweden",
    "norway": "Norway", "denmark": "Denmark", "ireland": "Ireland",
    "scotland": "Scotland", "wales": "Wales", "england": "England",
    "spain": "Spain", "italy": "Italy", "greece": "Greece", "poland": "Poland",
    "ukraine": "Ukraine", "california": "California", "london": "London",
    "berlin": "Berlin", "moscow": "Moscow", "tokyo": "Tokyo", "cambridge": "Cambridge",
    "oxford": "Oxford", "soweto": "Soweto", "bellville": "Bellville",
    "stellenbosch": "Stellenbosch", "durban": "Durban", "pretoria": "Pretoria",
    "johannesburg": "Johannesburg", "bloemfontein": "Bloemfontein", "kimberley": "Kimberley",
    "mthatha": "Mthatha", "gqeberha": "Gqeberha", "khayelitsha": "Khayelitsha",
    "gugulethu": "Gugulethu", "polokwane": "Polokwane", "pietermaritzburg": "Pietermaritzburg",
}

# Attached Nguni day & month prefixes (only prefixed forms for ordinal days like ngoLwesibini so bare "lwesibini" stays lowercase).
_NGUNI_DATE_PREFIXES = ("yango", "sango", "lango", "kango", "ngango", "yange", "kuka", "ngo", "nge", "ku", "ka", "u", "i")
_NGUNI_DATE_STEMS: dict[str, str] = {
    "mvulo": "Mvulo", "msombuluko": "Msombuluko",
    "lwesibini": "Lwesibini", "lwesibili": "Lwesibili",
    "lwesithathu": "Lwesithathu", "lwesine": "Lwesine", "lwesihlanu": "Lwesihlanu",
    "mgqibelo": "Mgqibelo", "cawa": "Cawa", "sonto": "Sonto",
    "januwari": "Januwari", "februwari": "Februwari", "febhuwari": "Febhuwari",
    "matshi": "Matshi", "mashi": "Mashi", "apreli": "Apreli", "ephreli": "Ephreli",
    "meyi": "Meyi", "juni": "Juni", "julayi": "Julayi",
    "agasti": "Agasti", "agusti": "Agusti", "septemba": "Septemba", "septhemba": "Septhemba",
    "oktobha": "Oktobha", "okthoba": "Okthoba", "novemba": "Novemba", "disemba": "Disemba",
}

# ---------------------------------------------------------------------------
# Split Nguni prefixes (D-0010 hyphen restoration)
# ---------------------------------------------------------------------------

# Unambiguous Nguni prefixes before numbers/years (`ka 2009` -> `ka-2009`, `ngo 2026` -> `ngo-2026`).
NGUNI_NUMBER_PREFIXES: frozenset[str] = frozenset({
    "ngo", "ka", "kuka", "kwa", "kwi", "kwe", "ku", "ko", "nge", "nga", "ngu", "ngoo",
    "ne", "le", "ye", "ze", "se", "yi", "i", "u", "e",
    "ama", "lama", "nama", "wama", "zama", "kama", "kuma", "ngama", "engama", "ezingama",
    "olungama", "elingama", "esingama", "abangama", "nelama", "ngowama",
    "eyi", "eziyi", "ayi", "liyi", "siyi", "biyi", "ziyi", "ezili", "iku",
    "angu", "engu", "ingu", "ungu", "singu", "lingu", "kungu", "bungu", "zingu",
    "abangu", "ezingu", "okungu", "kwabangu", "yawo", "zawo", "ewu", "buka", "nele",
})

# Short prefixes that collide with English words (`no`, `so`, `we`, `be`) — only hyphenate in Nguni context.
AMBIGUOUS_NGUNI_PREFIXES: frozenset[str] = frozenset({"no", "so", "we", "be"})

# Unambiguous Nguni prefixes before split proper nouns / acronyms (`e afrika` -> `e-Afrika`, `kwi anc` -> `kwi-ANC`).
NGUNI_PROPER_PREFIXES: frozenset[str] = frozenset({
    "e", "u", "ka", "kuka", "kwa", "kwi", "kwe", "ku", "ko",
    "nga", "nge", "ngo", "ngu", "ngoo", "ngama", "na", "ne", "nama",
    "wa", "wama", "ya", "ye", "yi", "yo", "la", "le", "lo", "lama",
    "sa", "se", "za", "ze", "zo", "zee", "ba", "bo", "ama", "kuma", "zama", "kama",
    "isi", "esi", "ngesi", "nesi", "wesi", "yesi", "lesi", "sesi", "zesi", "kwesi",
    "njenge", "njengo", "njenga",
    "yase", "wase", "sase", "zase", "lase", "lwase", "base", "kase", "kwase", "nase", "ngase",
    "ase", "ese", "ose", "ngokwe", "ngokwa",
})

# ---------------------------------------------------------------------------
# English vs Nguni context & `i` vs `I` disambiguation
# ---------------------------------------------------------------------------

ENGLISH_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "of", "to", "in", "it", "is", "for", "on", "at", "by", "as", "or", "an",
    "that", "this", "with", "from", "have", "has", "had", "not", "if", "up", "out", "all",
    "you", "your", "they", "their", "them", "there", "here", "he", "she", "my", "our", "his", "her", "its",
    "me", "him", "we", "so", "no", "do", "go", "well",
    "are", "was", "were", "will", "would", "could", "should", "can", "but", "about", "what",
    "when", "where", "which", "who", "why", "how", "because", "into", "over", "after", "before",
    "just", "very", "also", "still", "trying", "hello", "always", "never", "now", "then", "than",
    "really", "actually", "think", "thought", "know", "mean", "going", "want", "one", "two", "new",
    "need", "only", "more", "some", "other", "been", "being", "does", "did", "yes",
    "don't", "didn't", "haven't", "can't", "won't", "i'm", "i've", "i'll", "i'd",
    "that's", "it's", "he's", "she's", "we're", "they're", "you're", "isn't", "aren't",
})

# Strong English tokens that unambiguously mark a preceding `i` as the English pronoun `I`.
ENGLISH_I_STRONG_FOLLOWERS: frozenset[str] = frozenset({
    "am", "was", "were", "have", "had", "do", "did", "don't", "didn't", "dont", "didnt",
    "haven't", "havent", "hadn't", "can", "can't", "cant", "cannot", "could", "couldn't",
    "will", "won't", "wont", "would", "wouldn't", "shall", "should", "shouldn't",
    "may", "might", "must", "think", "thought", "know", "knew", "mean", "meant",
    "feel", "felt", "believe", "believed", "want", "wanted", "wish", "wished",
    "saw", "heard", "said", "told", "asked", "got", "went", "came", "made", "took",
    "gave", "found", "kept", "tried", "used", "worked", "lived", "looked", "called",
    "owe", "owed", "picked", "guess", "suppose", "agree", "agreed", "promise", "swear",
    "remember", "forgot", "forget", "understand", "understood", "wonder", "appreciate",
    "apologize", "apologise", "just", "really", "always", "never", "still", "also",
    "only", "even", "already", "actually", "probably", "definitely", "totally",
    "literally", "honestly", "almost", "often", "sometimes", "usually", "barely",
    "hardly", "nearly", "finally", "personally", "hate", "hated", "liked", "loved",
    "needed", "hoped", "started", "stopped", "finished", "decided", "realized", "realised",
    "sang", "ate", "drank", "slept", "spoke", "wrote", "bought", "brought", "left", "met",
})

# Words that can be English 1st-person verbs OR English loanword nouns after Nguni `i` (`ndifumane i study...`).
ENGLISH_I_CONTEXT_FOLLOWERS: frozenset[str] = frozenset({
    "need", "hope", "love", "like", "see", "hear", "say", "tell", "ask", "get", "go",
    "come", "make", "take", "give", "find", "keep", "let", "put", "try", "use", "work",
    "live", "look", "call", "study", "plan", "watch", "play", "show", "help", "drive",
    "check", "test", "change", "start", "stop", "run", "walk", "talk", "pay", "stay",
    "wait", "read", "write", "send", "buy", "hold", "leave", "bring", "move", "turn",
    "sing", "eat", "drink", "sleep", "speak", "learn", "teach", "google", "email", "message",
})

# Preceding words that introduce an English clause before `I` (safe even in code-switched speech).
ENGLISH_I_CLAUSE_PRECEDERS: frozenset[str] = frozenset({
    "and", "but", "so", "because", "when", "where", "while", "if", "though", "although",
    "that", "that's", "why", "how", "what", "which", "then", "now", "here", "there",
    "hello", "hi", "hey", "yes", "no", "yeah", "well", "okay", "ok", "sir", "man", "bro",
    "actually", "honestly", "basically", "obviously", "until", "before", "after", "since",
    "more", "think", "thought", "know", "said", "told", "hope", "wish", "mean", "guess",
    "me", "him", "her", "us", "them", "you",
    "kodwa", "kwaye", "futhi", "kanti", "kepha", "ngoba", "kuba", "ukuthi", "kuthi", "ukuba", "uba",
})

ENGLISH_I_CONTRACTIONS: dict[str, str] = {
    "i'm": "I'm", "i've": "I've", "i'll": "I'll", "i'd": "I'd",
}

# ---------------------------------------------------------------------------
# Punctuation cues (high-precision commas & questions)
# ---------------------------------------------------------------------------

# Mid-sentence words that reliably take a preceding comma (empirically verified on FLEURS xh & zu).
COMMA_BEFORE_HIGH_PRECISION: frozenset[str] = frozenset({
    "kodwa", "kepha", "ingakumbi", "ikakhulu", "ikakhulukazi", "kuquka", "kuhlanganise",
    "however", "therefore", "although", "whereas", "especially", "including",
})

# Sentence-initial discourse markers that reliably take a trailing comma when >= 3 words follow.
INITIAL_DISCOURSE_COMMA_SINGLE: frozenset[str] = frozenset({
    "okokuqala", "okwesibini", "okwesibili", "okokugqibela", "ekugcineni",
    "umzekelo", "ngokwesibonelo", "ngokufanayo", "ngelishwa", "ngeshwa",
    "eqinisweni", "nokho", "however", "therefore", "furthermore", "moreover",
    "meanwhile", "unfortunately", "fortunately", "actually", "honestly",
    "finally", "firstly", "secondly",
})
INITIAL_DISCOURSE_COMMA_MULTI: frozenset[tuple[str, ...]] = frozenset({
    ("ngoko", "ke"), ("ngakho", "ke"), ("for", "example"), ("in", "addition"),
    ("in", "fact"), ("in", "conclusion"), ("on", "the", "other", "hand"),
})

GREETING_SINGLE: frozenset[str] = frozenset({
    "molo", "molweni", "sawubona", "sanibona", "sanibonani", "hello", "hi", "hey",
})
GREETING_MULTI: frozenset[tuple[str, ...]] = frozenset({
    ("good", "morning"), ("good", "afternoon"), ("good", "evening"), ("hello", "there"),
})
GREETING_VOCATIVES: frozenset[str] = frozenset({
    "bhuti", "sisi", "mama", "tata", "baba", "mhlobo", "bahlobo", "zihlobo", "bantwana",
    "bantu", "madoda", "manene", "manenekazi", "bafowethu", "bodadewethu", "mngani",
    "everyone", "everybody", "friends", "guys", "folks", "there", "sir", "madam",
})

# Continuation starters across cue boundaries (don't split sentence on borderline pause if next cue starts with these).
CONTINUATION_STARTERS: frozenset[str] = frozenset({
    "kodwa", "kepha", "kanti", "kwaye", "futhi", "kanye", "okanye", "noma",
    "ngoba", "kuba", "ukuze", "njengoko", "njengoba", "nangona", "nakuba",
    "ingakumbi", "ikakhulu", "ikakhulukazi", "kuquka", "kuhlanganise",
    "and", "but", "or", "because", "so", "which", "that", "while", "whereas",
    "although", "to", "of", "in", "for", "with", "including", "especially",
})

# Intra-cue pause anchors (where an acoustic VAD pause aligns with a real clause/sentence boundary).
INTRA_PAUSE_CLAUSE_STARTERS: frozenset[str] = frozenset({
    "kodwa", "kepha", "kanti", "kwaye", "futhi", "nangona", "nakuba",
    "ingakumbi", "ikakhulu", "ikakhulukazi", "kuquka", "kuhlanganise",
    "okanye", "noma", "ngoba", "kuba", "njengoko", "njengoba",
    "but", "however", "although", "whereas", "because", "therefore", "so", "and", "then",
})
INTRA_PAUSE_SENTENCE_STARTERS: frozenset[str] = frozenset({
    "molo", "molweni", "sawubona", "sanibona", "sanibonani", "hello",
    "kodwa", "kepha", "kanti", "ngoko", "ngakho", "nokho", "okokuqala", "ekugcineni",
    "kutheni", "kungani", "yintoni", "unjani", "kunjani", "ngubani", "ubani",
    "however", "therefore", "meanwhile", "finally", "actually", "today", "now", "well", "so",
})

# Question detection tables
NGUNI_INDEFINITE_BEFORE_NA: frozenset[str] = frozenset({
    "nantoni", "nanini", "nabani", "naphi", "nanjani", "nawuphi", "nawubani",
    "nayiphi", "naliphi", "nasiphi", "naziphi", "nakuphi",
})
NGUNI_EMBEDDING_MARKERS: frozenset[str] = frozenset({
    "ukuba", "uba", "ukuthi", "kuthi", "sokuthi", "yokuthi", "nokuthi", "ngokuthi",
    "ukuqinisekisa", "ukujonga", "ukubona", "ukwazi", "ngiqonde", "ndiqonde",
})
NGUNI_FINAL_QUESTION_WORDS: frozenset[str] = frozenset({
    "na", "yini", "akunjalo", "angithi", "andithi", "uyavakala",
    "unjani", "ninjani", "kunjani", "kanjani", "njani",
    "kutheni", "kungani", "yintoni", "ntoni", "ngubani", "ubani",
    "nini", "phi", "kuphi", "uphi", "baphi", "iphi", "ziphi",
    "ngaphi", "mangaphi", "zingaphi", "bangaphi", "singaphi", "lingaphi",
})
NGUNI_STRONG_FINAL_TAGS: frozenset[str] = frozenset({"akunjalo", "angithi", "andithi", "uyavakala"})
NGUNI_INITIAL_QUESTION_WORDS: frozenset[str] = frozenset({
    "kutheni", "kungani", "yintoni", "yini", "ngubani", "ubani",
    "unjani", "ninjani", "kunjani", "kanjani", "njani",
    "ngaphi", "zingaphi", "mangaphi", "bangaphi", "nini",
    "kuphi", "uphi", "baphi", "iphi", "ziphi", "liphi", "siphi",
    "ngabe", "ingabe",
})
ENGLISH_WH_WORDS: frozenset[str] = frozenset({
    "what", "what's", "where", "where's", "when", "when's", "why", "why's",
    "who", "who's", "whom", "whose", "which", "how", "how's",
})
ENGLISH_AUX_AFTER_WH: frozenset[str] = frozenset({
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would",
    "should", "shall", "have", "has", "had", "much", "many", "long", "far", "old", "often",
    "about", "else", "happened", "makes", "made", "goes", "comes",
})
ENGLISH_WHO_WHAT_FINITE_VERBS: frozenset[str] = frozenset({
    "called", "came", "said", "told", "asked", "won", "left", "died", "spoke", "wrote",
    "took", "went", "happened", "changed", "worked", "helped", "started", "know", "knows",
})
ENGLISH_AUX_INVERSION_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("are", "you"), ("are", "we"), ("are", "they"), ("are", "there"),
    ("is", "it"), ("is", "there"), ("is", "this"), ("is", "that"), ("is", "he"), ("is", "she"),
    ("was", "it"), ("was", "there"), ("was", "he"), ("was", "she"),
    ("were", "you"), ("were", "they"), ("were", "we"), ("were", "there"),
    ("do", "you"), ("do", "we"), ("do", "they"), ("do", "i"),
    ("does", "it"), ("does", "he"), ("does", "she"), ("does", "this"), ("does", "that"),
    ("did", "you"), ("did", "he"), ("did", "she"), ("did", "they"), ("did", "we"), ("did", "it"), ("did", "i"),
    ("can", "you"), ("can", "i"), ("can", "we"), ("can", "they"), ("can", "it"), ("can", "he"), ("can", "she"),
    ("could", "you"), ("could", "i"), ("could", "we"), ("could", "she"), ("could", "he"), ("could", "they"), ("could", "it"),
    ("will", "you"), ("will", "it"), ("will", "they"), ("will", "we"), ("will", "he"), ("will", "she"), ("will", "i"),
    ("would", "you"), ("would", "it"), ("would", "they"), ("would", "he"), ("would", "she"), ("would", "we"), ("would", "i"),
    ("have", "you"), ("have", "we"), ("have", "they"), ("has", "it"), ("has", "he"), ("has", "she"),
    ("should", "we"), ("should", "i"), ("should", "you"), ("should", "he"), ("should", "she"), ("should", "they"), ("should", "it"),
    ("may", "i"), ("may", "we"), ("might", "it"),
    ("aren't", "you"), ("isn't", "it"), ("don't", "you"), ("didn't", "you"),
    ("won't", "you"), ("can't", "you"), ("haven't", "you"), ("couldn't", "you"), ("wouldn't", "you"),
})
ENGLISH_FINAL_TAGS: frozenset[tuple[str, ...]] = frozenset({
    ("don't", "you", "think"), ("do", "you", "think"), ("isn't", "it"),
    ("aren't", "you"), ("don't", "you"), ("didn't", "you"), ("won't", "you"),
    ("can't", "you"), ("isn't", "that", "right"),
})
ENGLISH_DET_AFTER_VERB: frozenset[str] = frozenset({
    "the", "a", "an", "it", "this", "that", "these", "those",
    "my", "your", "his", "her", "our", "their", "him", "them", "up", "for",
})
BRANDS_USABLE_AS_VERBS: frozenset[str] = frozenset({"google", "whatsapp", "email", "message"})


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _capitalize_first_letter(token: str) -> str:
    """Capitalize only the first alphabetic character, preserving internal capitals (isiXhosa -> IsiXhosa).

    Skips characters whose uppercase expands length (e.g., German 'ß' -> 'SS') so normalized spelling never changes.
    """
    for i, ch in enumerate(token):
        if ch.isalpha():
            up = ch.upper()
            if len(up) != 1:
                return token
            return token[:i] + up + token[i + 1:]
    return token


def _is_mostly_english(lower_tokens: list[str]) -> bool:
    """Lightweight language hint to avoid applying ambiguous Nguni prefixes inside pure English."""
    if not lower_tokens:
        return False
    hits = sum(1 for t in lower_tokens if t in ENGLISH_STOPWORDS)
    return hits >= 2 and (hits / len(lower_tokens)) >= 0.30


def _strip_edge_punct(tok: str) -> str:
    return tok.strip(".,?!;:\"'()[]{}")


def _split_trailing_punct(tok: str) -> tuple[str, str]:
    m = re.match(r"^(.*?)([.,?!;:]+)$", tok)
    if m and m.group(1):
        return m.group(1), m.group(2)
    return tok, ""


def _is_digit_token(tok: str) -> bool:
    return bool(re.match(r"^\d+(?:[a-z]{1,4})?$", tok))


def _apply_nguni_internal_case(lower_word: str) -> str | None:
    """Apply productive Nguni prefix + proper-stem internal capitalization (`isixhosa` -> `isiXhosa`)."""
    for pref in _NGUNI_LANG_PREFIXES:
        if lower_word.startswith(pref):
            stem = lower_word[len(pref):]
            if stem in _NGUNI_LANG_STEMS:
                return pref + _NGUNI_LANG_STEMS[stem]
    for pref in _NGUNI_PEOPLE_PREFIXES:
        if lower_word.startswith(pref):
            stem = lower_word[len(pref):]
            if stem in _NGUNI_PEOPLE_STEMS:
                return pref + _NGUNI_PEOPLE_STEMS[stem]
    for pref in _NGUNI_PLACE_PREFIXES:
        if lower_word.startswith(pref):
            stem = lower_word[len(pref):]
            if stem in _NGUNI_PLACE_STEMS:
                return pref + _NGUNI_PLACE_STEMS[stem]
    for pref in _NGUNI_DATE_PREFIXES:
        if lower_word.startswith(pref):
            stem = lower_word[len(pref):]
            if stem in _NGUNI_DATE_STEMS:
                return pref + _NGUNI_DATE_STEMS[stem]
    return None


def _case_single_word(lower_word: str, *, allow_prefix_only: bool = False) -> tuple[str, bool]:
    """Return `(cased_word, is_proper_or_acronym)` for a single lowercase token."""
    if lower_word in ENGLISH_I_CONTRACTIONS:
        return ENGLISH_I_CONTRACTIONS[lower_word], False
    if lower_word in ACRONYMS:
        return ACRONYMS[lower_word], True
    if allow_prefix_only and lower_word in PREFIX_ONLY_PROPER:
        return PREFIX_ONLY_PROPER[lower_word], True
    if lower_word in PROPER_NOUNS:
        return PROPER_NOUNS[lower_word], True
    internal = _apply_nguni_internal_case(lower_word)
    if internal is not None:
        return internal, True
    return lower_word, False


def _is_english_pronoun_i(lower_tokens: list[str], idx: int, mostly_english: bool) -> bool:
    """Disambiguate English pronoun `I` from Nguni class-9 prefix `i`."""
    nxt = lower_tokens[idx + 1] if idx + 1 < len(lower_tokens) else ""
    nxt2 = lower_tokens[idx + 2] if idx + 2 < len(lower_tokens) else ""
    prev = lower_tokens[idx - 1] if idx > 0 else ""

    # Brand/noun used as an English 1st-person transitive verb (`so i google the address`).
    if nxt in BRANDS_USABLE_AS_VERBS and nxt2 in ENGLISH_DET_AFTER_VERB:
        if mostly_english or idx == 0 or prev in ENGLISH_I_CLAUSE_PRECEDERS:
            return True

    # Never English pronoun `I` right before a digit (`i 15`, `i 70km`) or known proper noun/acronym (`i afrika`, `i anc`).
    if nxt and (_is_digit_token(nxt) or nxt in PROPER_NOUNS or nxt in ACRONYMS or nxt in PREFIX_ONLY_PROPER):
        return False

    # Strong English auxiliary/adverb/past-tense verb after `i`: almost always English `I`.
    if nxt in ENGLISH_I_STRONG_FOLLOWERS:
        return True

    # Context-dependent English verbs (e.g. "study", "work", "need", "sing"): require English/clause context
    # so Nguni `ndifumane i study body` stays lowercase `i`, while `so i need` / `they told me i sing well` becomes `I`.
    if nxt in ENGLISH_I_CONTEXT_FOLLOWERS:
        if mostly_english or idx == 0 or prev in ENGLISH_I_CLAUSE_PRECEDERS:
            return True
        return False

    # End of utterance (`you and i`, `me and i`)
    if not nxt and prev in {"and", "or", "than", "am"}:
        return True

    # Pure English sentence with `i` as subject (e.g., `and i prefer...`, `they told me i ...`)
    if mostly_english and (idx == 0 or prev in ENGLISH_I_CLAUSE_PRECEDERS):
        return True

    return False


def is_question_tokens(lower_tokens: list[str]) -> bool:
    """High-precision direct question detector for isiXhosa, isiZulu, and SA English."""
    clean = [_strip_edge_punct(t) for t in lower_tokens if _strip_edge_punct(t)]
    if not clean:
        return False

    # 1. English tag questions at end (`don't you think`, `isn't it`, ...)
    for tag in ENGLISH_FINAL_TAGS:
        if len(clean) >= len(tag) and tuple(clean[-len(tag):]) == tag:
            return True

    # 2. Nguni strong tag questions at end (`akunjalo`, `angithi`, `andithi`, `uyavakala`)
    last = clean[-1]
    prev = clean[-2] if len(clean) >= 2 else ""
    if last in NGUNI_STRONG_FINAL_TAGS:
        return True

    # 3. Nguni sentence-initial direct interrogatives
    first = clean[0]
    if first in NGUNI_INITIAL_QUESTION_WORDS:
        if first in {"ngabe", "ingabe"}:
            return len(clean) >= 2
        if prev != "noma":
            return True

    # 4. Nguni `na` / `yini` / interrogative at sentence end (with indirect & indefinite guards)
    if last in NGUNI_FINAL_QUESTION_WORDS:
        if last == "na" and prev in NGUNI_INDEFINITE_BEFORE_NA:
            return False
        if prev == "noma":
            return False
        has_embedding = any(t in NGUNI_EMBEDDING_MARKERS for t in clean[:-1])
        if not has_embedding:
            return True
        if first in {"uyazi", "uyakhumbula", "ucabanga", "uqiqa", "uyabona", "ungatsho", "ungasho"}:
            return True

    # 5. Nguni 2nd-token direct question verb + interrogative (`kuchazwa kanjani ...`, `uyenza njani ...`)
    if len(clean) >= 2 and clean[1] in {"kanjani", "njani", "phi", "kuphi", "nini", "yintoni", "ntoni", "ngubani", "ubani"}:
        if clean[0] not in NGUNI_EMBEDDING_MARKERS and clean[0] != "noma":
            return True
    if len(clean) >= 3 and clean[0] in {"ucabanga", "ucinga"} and clean[1] in {"ukuthi", "ukuba", "uba"} and clean[2] in {"yini", "yintoni", "ngubani", "kutheni", "kungani"}:
        return True

    # 6. English wh- questions & auxiliary inversion
    if first in ENGLISH_WH_WORDS:
        if len(clean) == 1:
            return True
        second = clean[1]
        # Guard against English pseudo-cleft declaratives (`what is missing is the receipt`, `what is clear is that...`)
        if first in {"what", "who", "where", "how"} and len(clean) >= 5:
            if any(t in {"is", "was", "are", "were"} for t in clean[3:]):
                if second not in {"do", "does", "did", "can", "could", "will", "would", "should", "have", "has", "had"}:
                    return False
        if first.endswith("'s") or second in ENGLISH_AUX_AFTER_WH:
            return True
        if first in {"who", "what"} and len(clean) <= 4 and second in ENGLISH_WHO_WHAT_FINITE_VERBS:
            return True
        if len(clean) >= 3 and clean[2] in ENGLISH_AUX_AFTER_WH and first in {"what", "which", "whose", "how"}:
            return True

    if len(clean) >= 2 and (clean[0], clean[1]) in ENGLISH_AUX_INVERSION_PAIRS:
        return True

    return False


def _transform_tokens(raw_tokens: list[str], *, mostly_english: bool) -> list[str]:
    """Apply multi-word proper nouns, Nguni prefix-hyphenation, `i`/`I` disambiguation, and word casing.

    Preserves existing uppercase casing and existing mid-utterance terminal punctuation on input tokens.
    """
    bare_raw = []
    trail_punct = []
    for rt in raw_tokens:
        b, p = _split_trailing_punct(rt)
        bare_raw.append(b)
        trail_punct.append(p)

    lows = [b.lower() for b in bare_raw]
    n = len(lows)
    out: list[str] = []
    proper_flags: list[bool] = []
    i = 0

    while i < n:
        # 1. Check 3-word and 2-word proper phrases (only if intervening tokens lack terminal punctuation)
        matched_phrase = False
        for span in (3, 2):
            if i + span <= n and all(not trail_punct[i + k] for k in range(span - 1)):
                key = tuple(lows[i:i + span])
                if key in MULTI_WORD_PHRASES:
                    phrase = list(MULTI_WORD_PHRASES[key])
                    phrase[-1] = phrase[-1] + trail_punct[i + span - 1]
                    out.extend(phrase)
                    proper_flags.extend([True] * len(phrase))
                    i += span
                    matched_phrase = True
                    break
        if matched_phrase:
            continue

        tok = lows[i]
        orig_tok = bare_raw[i]
        cur_punct = trail_punct[i]
        nxt = lows[i + 1] if (i + 1 < n and not cur_punct) else ""

        # 2. Split Nguni prefix + number/year (`ka 2009` -> `ka-2009`, `ngo 2026` -> `ngo-2026`, `lama 11` -> `lama-11`)
        if nxt and _is_digit_token(nxt):
            is_num_prefix = (tok in NGUNI_NUMBER_PREFIXES) or (
                not mostly_english and tok in AMBIGUOUS_NGUNI_PREFIXES
            )
            if is_num_prefix and not (mostly_english and tok in {"i", "e", "u"}):
                out.append(f"{tok}-{nxt}{trail_punct[i + 1]}")
                proper_flags.append(False)
                i += 2
                continue

        # 3. Standalone English `i` -> `I` (checked BEFORE proper-noun hyphenation so `so i google the address` -> `So I google...`)
        if tok == "i" and not cur_punct and _is_english_pronoun_i(lows, i, mostly_english):
            out.append("I")
            proper_flags.append(False)
            # If the next word is a brand used as a transitive verb after `I` (`I google the address`), keep verb lowercase
            if nxt in BRANDS_USABLE_AS_VERBS and (i + 2 < n and lows[i + 2] in ENGLISH_DET_AFTER_VERB):
                out.append(f"{nxt}{trail_punct[i + 1]}")
                proper_flags.append(False)
                i += 2
                continue
            i += 1
            continue

        # 4. Split Nguni prefix + known proper noun / acronym (`e afrika` -> `e-Afrika`, `kwi anc` -> `kwi-ANC`, `i afrika` -> `i-Afrika`)
        if nxt:
            can_prefix_proper = (
                tok in NGUNI_PROPER_PREFIXES
                or (tok == "i" and not _is_english_pronoun_i(lows, i, mostly_english))
                or (not mostly_english and tok in AMBIGUOUS_NGUNI_PREFIXES)
            )
            if can_prefix_proper and not (mostly_english and tok in {"i", "e", "u"}):
                if i + 2 < n and not trail_punct[i + 1] and (nxt, lows[i + 2]) in MULTI_WORD_PHRASES:
                    phrase = list(MULTI_WORD_PHRASES[(nxt, lows[i + 2])])
                    phrase[-1] = phrase[-1] + trail_punct[i + 2]
                    out.append(f"{tok}-{phrase[0]}")
                    proper_flags.append(True)
                    out.extend(phrase[1:])
                    proper_flags.extend([True] * (len(phrase) - 1))
                    i += 3
                    continue

                # Skip hyphenating if `nxt` already carries an attached Nguni prefix (`isiXhosa`, `eKapa`, `waseYurophu`)
                already_prefixed = (
                    _apply_nguni_internal_case(nxt) is not None
                    and nxt not in PROPER_NOUNS
                    and nxt not in ACRONYMS
                    and nxt not in PREFIX_ONLY_PROPER
                )
                if not already_prefixed:
                    cased_nxt, is_prop = _case_single_word(nxt, allow_prefix_only=True)
                    if is_prop:
                        out.append(f"{tok}-{cased_nxt}{trail_punct[i + 1]}")
                        proper_flags.append(True)
                        i += 2
                        continue

        # 5. Remaining standalone `i` (Nguni class-9 prefix or sentence-end `you and I`)
        if tok == "i":
            cased_i = "I" if (_is_english_pronoun_i(lows, i, mostly_english) or orig_tok == "I") else "i"
            out.append(f"{cased_i}{cur_punct}")
            proper_flags.append(False)
            i += 1
            continue

        # 6. Single-word casing (acronyms, proper nouns, Nguni internal caps, contractions, or preserve existing uppercase)
        cased, is_prop = _case_single_word(tok, allow_prefix_only=False)
        if not is_prop and cased == tok and any(ch.isupper() for ch in orig_tok):
            cased = orig_tok
            is_prop = orig_tok[0].isupper()
        out.append(f"{cased}{cur_punct}")
        proper_flags.append(is_prop)
        i += 1

    # Post-pass A: `<ProperNoun> university` (`George Washington University`, `Stellenbosch University`)
    # and `university of <ProperNoun>` (`University of Pretoria`, `University of Cape Town`).
    for j, tok_out in enumerate(out):
        b, p = _split_trailing_punct(tok_out)
        if b == "university":
            prev_is_prop = j > 0 and proper_flags[j - 1] and not out[j - 1].endswith((".", "?", "!"))
            next_of_prop = (
                j + 2 < len(out)
                and _split_trailing_punct(out[j + 1])[0].lower() == "of"
                and proper_flags[j + 2]
            )
            if prev_is_prop or next_of_prop:
                out[j] = f"University{p}"
                proper_flags[j] = True

    # Post-pass B: Preserve sentence-initial capitalization after pre-existing mid-utterance `.`, `?`, `!`
    for j in range(1, len(out)):
        if out[j - 1].endswith((".", "?", "!")):
            out[j] = _capitalize_first_letter(out[j])

    return out


def _insert_commas(tokens: list[str], *, sentence_start: bool) -> list[str]:
    """Insert high-precision clause and greeting commas without changing word tokens."""
    if len(tokens) < 2:
        return tokens
    out = list(tokens)
    lows = [_strip_edge_punct(t).lower() for t in out]

    # 1. Sentence-initial greetings (`Molweni, ...`, `Molo bhuti, ...`, `Hello there, ...`)
    if sentence_start:
        greet_end = -1
        if len(lows) >= 3 and (lows[0], lows[1]) in GREETING_MULTI:
            greet_end = 1
        elif len(lows) >= 2 and lows[0] in GREETING_SINGLE:
            if len(lows) >= 3 and lows[1] in GREETING_VOCATIVES:
                greet_end = 1
            elif lows[1] not in GREETING_VOCATIVES:
                greet_end = 0
        if greet_end >= 0 and greet_end + 1 < len(out):
            if not out[greet_end].endswith((",", ".", "?", "!")):
                out[greet_end] = out[greet_end] + ","

        # 2. Sentence-initial discourse markers (`Okokuqala, ...`, `Umzekelo, ...`, `Ngoko ke, ...`)
        if greet_end < 0:
            disc_end = -1
            for span in (4, 3, 2):
                if len(lows) >= span + 3 and tuple(lows[:span]) in INITIAL_DISCOURSE_COMMA_MULTI:
                    disc_end = span - 1
                    break
            if disc_end < 0 and len(lows) >= 4 and lows[0] in INITIAL_DISCOURSE_COMMA_SINGLE:
                disc_end = 0
            if disc_end >= 0 and not out[disc_end].endswith((",", ".", "?", "!")):
                out[disc_end] = out[disc_end] + ","

    # 3. Mid-sentence high-precision clause commas before adversatives/elaboratives (never before a trailing word)
    for idx in range(3, len(out) - 1):
        w = lows[idx]
        if w in COMMA_BEFORE_HIGH_PRECISION:
            if not out[idx - 1].endswith((",", ".", "?", "!", ":")):
                out[idx - 1] = out[idx - 1] + ","
        elif w == "kanti" and idx >= 4 and lows[idx - 1] != "kanti":
            if not out[idx - 1].endswith((",", ".", "?", "!", ":")):
                out[idx - 1] = out[idx - 1] + ","
        elif w == "but" and idx >= 5:
            if lows[idx + 1] in {"i", "we", "you", "they", "he", "she", "it", "there", "this", "that", "the", "my", "our"}:
                if not out[idx - 1].endswith((",", ".", "?", "!", ":")):
                    out[idx - 1] = out[idx - 1] + ","

    return out


def _apply_intra_cue_vad_pauses(
    tokens: list[str],
    *,
    spans: list[dict] | None,
    cue_start: float | None,
    cue_end: float | None,
) -> tuple[list[str], int]:
    """Use intra-cue Silero VAD sub-span pauses to rescue sentence/clause breaks in long cues (e.g. fast 30s mode).

    Only inserts punctuation when an acoustic pause aligns with a real lexical boundary near that
    proportional time position. Resets question context after each internal sentence break and
    returns `(tokens_out, last_sentence_start_idx)`.
    """
    if not spans or len(spans) < 2 or len(tokens) < 6:
        return tokens, 0
    if cue_start is None or cue_end is None or cue_end <= cue_start:
        return tokens, 0

    dur = cue_end - cue_start
    out = list(tokens)
    lows = [_strip_edge_punct(t).lower() for t in out]
    last_sent_start = 0

    for k in range(len(spans) - 1):
        s_prev = spans[k]
        s_next = spans[k + 1]
        gap = float(s_next["start"]) - float(s_prev["end"])
        if gap < 0.55:
            continue
        pause_mid = 0.5 * (float(s_prev["end"]) + float(s_next["start"]))
        frac = (pause_mid - cue_start) / dur
        if frac <= 0.12 or frac >= 0.88:
            continue

        est_idx = int(round(frac * len(out)))
        radius = max(2, int(round(0.22 * len(out))))
        lo = max(max(2, last_sent_start + 1), est_idx - radius)
        hi = min(len(out) - 2, est_idx + radius)
        if lo > hi:
            continue

        best_idx = None
        best_dist = 10**9
        is_strong_pause = gap >= 1.2

        for j in range(lo, hi + 1):
            w = lows[j]
            prev_w = lows[j - 1]
            if is_strong_pause and (w in INTRA_PAUSE_SENTENCE_STARTERS or prev_w in NGUNI_STRONG_FINAL_TAGS):
                d = abs(j - est_idx)
                if d < best_dist:
                    best_dist = d
                    best_idx = j
            elif (not is_strong_pause) and w in INTRA_PAUSE_CLAUSE_STARTERS:
                d = abs(j - est_idx)
                if d < best_dist:
                    best_dist = d
                    best_idx = j

        if best_idx is not None and not out[best_idx - 1].endswith((".", "?", "!")):
            if is_strong_pause:
                sub_q = is_question_tokens(lows[last_sent_start:best_idx])
                out[best_idx - 1] = out[best_idx - 1].rstrip(",") + ("?" if sub_q else ".")
                out[best_idx] = _capitalize_first_letter(out[best_idx])
                last_sent_start = best_idx
            elif not out[best_idx - 1].endswith(","):
                out[best_idx - 1] = out[best_idx - 1] + ","

    return out, last_sent_start


# ---------------------------------------------------------------------------
# Public formatting entry points
# ---------------------------------------------------------------------------

def _format_utterance_core(
    text: str,
    *,
    language: str = "sw",
    sentence_start: bool = True,
    sentence_end: bool = True,
    spans: list[dict] | None = None,
    cue_start: float | None = None,
    cue_end: float | None = None,
    sentence_context_tokens: list[str] | None = None,
    trailing_comma: bool = False,
) -> tuple[str, bool]:
    """Internal helper returning `(formatted_text, used_integrity_fallback)`."""
    raw = " ".join(str(text).split())
    if not raw:
        return "", False

    raw_tokens = raw.split(" ")
    lows = [_strip_edge_punct(t).lower() for t in raw_tokens]
    mostly_english = (language == "en") or _is_mostly_english(lows)

    tokens = _transform_tokens(raw_tokens, mostly_english=mostly_english)
    tokens = _insert_commas(tokens, sentence_start=sentence_start)
    tokens, last_internal_break = _apply_intra_cue_vad_pauses(
        tokens, spans=spans, cue_start=cue_start, cue_end=cue_end
    )

    # Also detect pre-existing internal sentence breaks in the input text
    last_preexisting_break = 0
    for idx_t in range(len(tokens) - 1):
        if tokens[idx_t].endswith((".", "?", "!")):
            last_preexisting_break = idx_t + 1
    tail_start = max(last_internal_break, last_preexisting_break)

    if sentence_start and tokens:
        tokens[0] = _capitalize_first_letter(tokens[0])

    if sentence_end and tokens:
        if not tokens[-1].endswith((".", "?", "!")):
            if tail_start > 0:
                q_tokens = [_strip_edge_punct(t).lower() for t in tokens[tail_start:]]
            elif sentence_context_tokens is not None:
                q_tokens = sentence_context_tokens
            else:
                q_tokens = [_strip_edge_punct(t).lower() for t in tokens]
            punct = "?" if is_question_tokens(q_tokens) else "."
            tokens[-1] = tokens[-1].rstrip(",") + punct
    elif trailing_comma and tokens:
        if not tokens[-1].endswith((",", ".", "?", "!", ":")):
            tokens[-1] = tokens[-1] + ","

    formatted = " ".join(tokens)

    # Runtime Word-Integrity Guard: never allow any word drop/substitution
    if not verify_word_integrity(raw, formatted):
        return raw, True
    return formatted, False


def format_utterance(
    text: str,
    *,
    language: str = "sw",
    sentence_start: bool = True,
    sentence_end: bool = True,
    spans: list[dict] | None = None,
    cue_start: float | None = None,
    cue_end: float | None = None,
    sentence_context_tokens: list[str] | None = None,
    trailing_comma: bool = False,
) -> str:
    """Format a single utterance or caption cue with strict word-integrity enforcement."""
    formatted, _ = _format_utterance_core(
        text,
        language=language,
        sentence_start=sentence_start,
        sentence_end=sentence_end,
        spans=spans,
        cue_start=cue_start,
        cue_end=cue_end,
        sentence_context_tokens=sentence_context_tokens,
        trailing_comma=trailing_comma,
    )
    return formatted


def _bounded_sentence_context(head: list[str], tail: list[str], total_count: int) -> list[str]:
    """Compact O(1) sentence context preserving opener tokens, embedding markers, and closing tokens."""
    if total_count <= len(head) + len(tail):
        # Merge without overlap when small
        if total_count <= len(head):
            return list(head[:total_count])
        overlap = len(head) + len(tail) - total_count
        return list(head) + list(tail[max(0, overlap):])
    return list(head) + list(tail)


def format_segments(
    segments: list[dict],
    *,
    language: str = "sw",
    format_mode: str = "captions",
    spans_by_index: dict[int, list[dict]] | None = None,
    sentence_pause_s: float = 0.70,
    continue_pause_s: float = 0.45,
) -> list[dict]:
    """Format a sequence of Studio caption segments using inter-cue and intra-cue VAD timing.

    Always computes and attaches BOTH `raw_text` and `formatted_text` on every returned segment
    (setting `text` to the selected `format_mode`) so Studio editors and API clients can switch
    between `raw` and `captions` instantaneously in either direction without re-decoding or
    losing human edits. Also attaches `format_fallback: bool` if the word-integrity guard fired.
    """
    mode = normalize_format_mode(format_mode)
    if not segments:
        return []

    cleaned = []
    for seg in segments:
        raw_txt = " ".join(str(seg.get("raw_text", seg.get("text", ""))).split())
        item = dict(seg)
        item["raw_text"] = raw_txt
        cleaned.append(item)

    n = len(cleaned)
    raw_token_lists = [
        [_strip_edge_punct(t).lower() for t in item["raw_text"].split() if _strip_edge_punct(t)]
        for item in cleaned
    ]

    # Pass 1: Determine sentence boundaries in O(N) time and memory
    ends_sentence = [False] * n
    starts_sentence = [False] * n
    trailing_comma = [False] * n
    sentence_ctx: list[list[str]] = [[] for _ in range(n)]

    head_words: list[str] = []
    tail_words: list[str] = []
    has_embed = False
    word_count = 0

    for i in range(n):
        starts_sentence[i] = (i == 0) or ends_sentence[i - 1]
        toks = raw_token_lists[i]
        if starts_sentence[i]:
            head_words = toks[:4]
            tail_words = toks[-16:]
            has_embed = any(t in NGUNI_EMBEDDING_MARKERS for t in toks)
            word_count = len(toks)
        else:
            if len(head_words) < 4:
                need = 4 - len(head_words)
                head_words = head_words + toks[:need]
            tail_words = (tail_words + toks)[-16:]
            has_embed = has_embed or any(t in NGUNI_EMBEDDING_MARKERS for t in toks)
            word_count += len(toks)

        ctx = _bounded_sentence_context(head_words, tail_words, word_count)
        if has_embed and not any(t in NGUNI_EMBEDDING_MARKERS for t in ctx[:-1]):
            # Preserve indirect-clause embedding signal even on very long multi-cue sentences
            ctx = ctx[:3] + ["ukuba"] + ctx[3:]
        sentence_ctx[i] = ctx

        if not toks:
            ends_sentence[i] = (i == n - 1)
            continue

        if i == n - 1:
            ends_sentence[i] = True
            continue

        cur_end = cleaned[i].get("end")
        nxt_start = cleaned[i + 1].get("start")
        gap = (float(nxt_start) - float(cur_end)) if (cur_end is not None and nxt_start is not None) else None
        nxt_first = raw_token_lists[i + 1][0] if raw_token_lists[i + 1] else ""

        if gap is None or gap >= sentence_pause_s:
            ends_sentence[i] = True
        elif gap <= continue_pause_s:
            # Guard against fixed non-VAD zero-gap chunking producing infinite run-on text:
            if word_count >= 28 or (word_count >= 18 and nxt_first not in CONTINUATION_STARTERS):
                ends_sentence[i] = True
            else:
                ends_sentence[i] = False
        else:
            if is_question_tokens(ctx):
                ends_sentence[i] = True
            elif nxt_first in CONTINUATION_STARTERS:
                ends_sentence[i] = False
            elif word_count >= 10:
                ends_sentence[i] = True
            else:
                ends_sentence[i] = False

        if not ends_sentence[i] and nxt_first in COMMA_BEFORE_HIGH_PRECISION and word_count >= 3:
            trailing_comma[i] = True

    # Pass 2: Format every segment so both `raw_text` and `formatted_text` are always available
    out: list[dict] = []
    for i, item in enumerate(cleaned):
        spans = None
        if spans_by_index is not None:
            spans = spans_by_index.get(i)
        if spans is None:
            spans = item.get("spans")

        formatted, used_fallback = _format_utterance_core(
            item["raw_text"],
            language=language,
            sentence_start=starts_sentence[i],
            sentence_end=ends_sentence[i],
            spans=spans,
            cue_start=item.get("start"),
            cue_end=item.get("end"),
            sentence_context_tokens=sentence_ctx[i],
            trailing_comma=trailing_comma[i],
        )
        res = {k: v for k, v in item.items() if k != "spans"}
        res["raw_text"] = item["raw_text"]
        res["formatted_text"] = formatted
        res["text"] = item["raw_text"] if mode == "raw" else formatted
        if used_fallback:
            res["format_fallback"] = True
        out.append(res)

    return out
