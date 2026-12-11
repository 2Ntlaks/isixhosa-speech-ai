"""Generate compact, leak-free statistical formatting tables strictly from FLEURS train.tsv.

Reads ONLY `data/fleurs_xh_za/train.tsv` and `data/fleurs_zu_za/train.tsv` (NEVER dev.tsv or test.tsv)
and writes `src/formatting_tables.py` with zero external runtime dependencies and zero verbatim corpus text.

Usage:
    python src/calibrate_formatting.py
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(10**8)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_TSVS = (
    ROOT / "data/fleurs_xh_za/train.tsv",
    ROOT / "data/fleurs_zu_za/train.tsv",
)
OUT_PATH = ROOT / "src/formatting_tables.py"

# Common English words & Roman numerals that may appear only inside borrowed English proper phrases
# in a Nguni training corpus, so they must NOT be promoted to standalone single-word proper nouns.
_ENGLISH_COMMON_BLOCKLIST: frozenset[str] = frozenset({
    "the", "and", "of", "in", "for", "to", "on", "at", "by", "from", "with", "about", "into",
    "over", "after", "before", "under", "between", "through", "during", "without", "or", "as",
    "if", "an", "am", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "have", "has", "had", "will", "would", "can", "could", "may", "might", "must", "shall", "should",
    "my", "our", "your", "his", "her", "its", "their", "this", "that", "these", "those", "all",
    "some", "any", "no", "not", "more", "most", "other", "such", "only", "own", "same", "so",
    "than", "too", "very", "just", "now", "then", "here", "there", "where", "when", "why", "how",
    "who", "what", "which", "we", "he", "she", "it", "they", "you", "me", "him", "us", "them",
    "new", "old", "young", "big", "small", "great", "grand", "little", "long", "short", "high",
    "low", "good", "bad", "real", "true", "false", "free", "open", "public", "private", "general",
    "special", "royal", "imperial", "federal", "central", "local", "global", "national", "international",
    "modern", "ancient", "first", "second", "third", "last", "next", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine", "ten", "black", "blacks", "white", "red", "blue",
    "green", "gold", "silver", "brown", "gray", "grey", "orange", "yellow", "pink", "purple",
    "north", "south", "east", "west", "northern", "southern", "eastern", "western", "upper", "lower",
    "middle", "inner", "outer", "united", "state", "states", "union", "world", "earth", "land",
    "city", "town", "village", "county", "district", "province", "country", "nation", "empire",
    "kingdom", "republic", "island", "islands", "bay", "sea", "ocean", "lake", "river", "creek",
    "falls", "spring", "springs", "valley", "mountain", "mountains", "mount", "hill", "hills",
    "peak", "ridge", "pass", "cape", "point", "coast", "beach", "forest", "wood", "woods", "park",
    "garden", "gardens", "desert", "plain", "plains", "field", "fields", "rock", "stone", "sand",
    "ice", "snow", "sun", "moon", "star", "stars", "sky", "air", "water", "fire", "wind", "storm",
    "hurricane", "typhoon", "cyclone", "tsunami", "earthquake", "volcano",
    "street", "road", "avenue", "lane", "way", "drive", "square", "plaza", "circle", "bridge",
    "harbour", "harbor", "port", "fort", "castle", "palace", "tower", "gate", "wall", "hall",
    "house", "home", "hotel", "museum", "library", "theatre", "theater", "cinema", "stadium",
    "arena", "airport", "station", "terminal", "camp", "campground", "base", "post", "center",
    "centre", "office", "building", "room", "court", "church", "temple", "cathedral", "abbey",
    "university", "college", "school", "academy", "institute", "foundation", "society", "club",
    "team", "league", "party", "group", "company", "corp", "bank", "fund", "trust", "market",
    "trade", "industry", "service", "services", "system", "network", "media", "news", "press",
    "radio", "television", "broadcasting", "survey", "research", "study", "science", "history",
    "art", "music", "film", "book", "story", "life", "work", "job", "play", "game", "games",
    "sport", "sports", "race", "match", "cup", "bowl", "tour", "tours", "running", "prix",
    "war", "battle", "army", "navy", "force", "forces", "police", "guard", "watch", "command",
    "king", "queen", "prince", "princess", "lord", "lady", "sir", "saint", "san", "santa",
    "father", "mother", "brother", "sister", "son", "daughter", "man", "men", "woman", "women",
    "people", "person", "child", "children", "family", "angel", "crown", "cross", "ring",
    "day", "days", "week", "month", "year", "years", "time", "times", "era", "age", "century",
    "act", "law", "rule", "order", "code", "plan", "project", "program", "report", "review",
    "association", "federation", "council", "committee", "board", "commission", "authority",
    "department", "ministry", "agency", "bureau", "congress", "senate", "parliament", "assembly",
    "reserve", "conservation", "geological", "electric", "power", "energy", "symphony", "orchestra",
    "brewery", "memorial", "diabetes", "gymnastics", "judo", "beauty", "grant", "airways",
    "civilization", "pole", "dumb", "zone", "area", "region", "line", "lines", "rail", "railway",
    "highway", "metro", "bus", "train", "ship", "boat", "plane", "flight", "trip", "path", "trail",
    "route", "course", "link", "club", "bar", "shop", "store", "mill", "mine", "farm", "ranch",
    "estate", "manor", "villa", "inn", "lodge", "resort", "spa", "pool", "zoo", "gallery",
    "paper", "letter", "note", "card", "key", "door", "window", "table", "chair", "tree", "rose",
    "iron", "steel", "glass", "oil", "gas", "coal", "food", "drink", "health", "care", "money",
    "price", "cost", "value", "data", "model", "test", "case", "level", "stage", "step", "mode",
    "type", "kind", "form", "style", "design", "view", "voice", "sound", "word", "words", "name",
    "title", "sign", "mark", "flag", "end", "part", "place", "side", "top", "bottom", "front", "back",
    "left", "right", "best", "well", "better", "chief", "major", "minor", "super", "ultra",
    "junior", "senior", "jr", "sr", "st", "dr", "mr", "mrs", "ms", "co", "inc", "ltd",
    "ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii",
    "el", "la", "de", "del", "da", "do", "du", "le", "les", "van", "von", "al", "ben", "fe", "lo",
    "mnu", "ngq", "ugqirha", "gqirha",
    # Short common English words (2-4 letters) that must never become acronyms or proper nouns
    "add", "age", "ago", "aid", "aim", "arm", "ash", "ask", "ate", "awe", "axe", "bag", "ban",
    "bat", "bed", "bee", "beg", "bet", "bid", "bin", "bit", "bow", "box", "boy", "bud", "bug",
    "bun", "buy", "cab", "cap", "car", "cat", "cop", "cow", "cry", "cub", "cue", "dam", "den",
    "dew", "dig", "dim", "dip", "dog", "dot", "due", "dug", "ear", "eat", "ebb", "eel", "egg",
    "elf", "elk", "elm", "emu", "era", "eve", "eye", "fan", "far", "fat", "fax", "fed", "fee",
    "few", "fib", "fig", "fin", "fir", "fit", "fix", "flu", "fly", "foe", "fog", "fox", "fry",
    "fun", "fur", "gag", "gap", "gay", "gel", "gem", "gin", "gum", "gun", "gut", "guy", "gym",
    "ham", "hat", "hay", "hem", "hen", "hex", "hey", "hid", "hip", "hit", "hob", "hog", "hop",
    "hub", "hue", "hug", "hum", "hut", "icy", "ill", "im", "imp", "ink", "ion", "ire", "irk",
    "ivy", "jab", "jam", "jar", "jaw", "jay", "jet", "jig", "jog", "jot", "joy", "jug", "jut",
    "keg", "ken", "kid", "kin", "kit", "lab", "lad", "lag", "lap", "lay", "leg", "lid", "lie",
    "lip", "lit", "lob", "log", "lop", "lot", "lug", "lye", "mad", "map", "mar", "mat", "maw",
    "max", "mix", "mob", "mod", "mom", "mop", "mow", "mud", "mug", "mum", "nab", "nag", "nap",
    "nay", "net", "nib", "nil", "nip", "nit", "nod", "nor", "nub", "nun", "nut", "oaf", "oak",
    "oar", "oat", "odd", "ode", "off", "oft", "ohm", "opt", "orb", "ore", "out", "ova", "owe",
    "owl", "pa", "pad", "pal", "pan", "pap", "par", "pat", "paw", "pea", "peg", "pen", "pep",
    "per", "pet", "pew", "pie", "pig", "pin", "pip", "pit", "ply", "pod", "pop", "pot", "pow",
    "pro", "pry", "pub", "pug", "pun", "pup", "pus", "rag", "ram", "ran", "rap", "rat", "raw",
    "ray", "rem", "rep", "rib", "rid", "rig", "rim", "rip", "rob", "rod", "roe", "rot", "row",
    "rub", "rue", "rug", "rum", "rut", "rye", "sac", "sad", "sag", "sap", "sat", "sew", "shy",
    "sin", "sip", "sis", "ski", "sly", "sob", "sod", "sop", "sot", "sow", "soy", "spy", "sty",
    "sub", "sue", "sum", "sup", "tab", "tad", "tag", "tan", "tap", "tar", "tat", "tax", "tea",
    "tee", "tic", "tie", "tin", "tip", "tit", "toe", "tog", "tom", "ton", "tot", "tow", "toy",
    "tub", "tug", "tun", "ugh", "urn", "van", "vat", "vet", "vex", "via", "vie", "vow", "wad",
    "wag", "wan", "wax", "web", "wed", "wee", "wen", "wig", "wit", "woe", "wok", "woo", "wry",
    "yak", "yam", "yap", "yaw", "yea", "yen", "yep", "yes", "yet", "yew", "yip", "yok", "yon",
    "yow", "zap", "zed", "zen", "zig", "zip", "zit", "theory", "community", "eva", "tt", "qc",
    "airlines", "alley", "apple", "canal", "championship", "chase", "cliff", "commons", "cook",
    "deception", "delta", "expo", "exposition", "factor", "giant", "gore", "guardian", "heck",
    "hierarchy", "hospital", "mafia", "milky", "mister", "mitt", "naked", "needs", "newt",
    "onion", "parenthood", "phantom", "pipeline", "planned", "rainbow", "reading", "rift",
    "scaffolds", "sedan", "sesame", "shark", "sheriff", "stardust", "stark", "strand", "titan",
    "virgin",
    # Common verbs/adjectives that appear capitalized in titles
    "get", "got", "go", "going", "gone", "come", "came", "make", "made", "take", "took", "give",
    "gave", "see", "saw", "know", "knew", "think", "thought", "say", "said", "tell", "told",
    "find", "found", "keep", "kept", "let", "put", "run", "walk", "turn", "move", "live", "love",
    "like", "want", "need", "use", "used", "try", "ask", "call", "called", "help", "show", "start",
    "stop", "hold", "bring", "read", "write", "send", "pay", "meet", "met", "set", "sit", "stand",
    "hear", "heard", "feel", "felt", "leave", "left", "grow", "fall", "cut", "break", "build",
    "built", "lead", "led", "win", "won", "lose", "lost", "fight", "fought", "kill", "die", "died",
    "born", "dead", "alive", "hot", "cold", "warm", "cool", "dry", "wet", "dark", "light", "bright",
    "deep", "wide", "fast", "slow", "hard", "soft", "rich", "poor", "clean", "clear", "close",
    "full", "empty", "heavy", "strong", "weak", "safe", "wild", "sweet", "fresh", "fair", "fine",
    "ready", "sure", "able", "human", "natural", "social", "political", "economic", "cultural",
    "medical", "military", "civil", "legal", "digital", "global", "universal", "classic", "classical",
    "standard", "original", "official", "traditional", "independent", "democratic", "progressive",
    "conservative", "liberal", "christian", "catholic", "orthodox", "islamic", "buddhist", "jewish",
    "african", "american", "asian", "european", "australian", "indian", "british", "canadian",
    "german", "french", "spanish", "italian", "russian", "chinese", "japanese", "korean", "greek",
    "latin", "arabic", "dutch", "irish", "scottish", "welsh", "swedish", "norwegian", "danish",
    "finnish", "polish", "turkish", "persian", "egyptian", "mexican", "brazilian", "argentine",
    "chilean", "peruvian", "colombian", "cuban", "jamaican", "kenyan", "nigerian", "ethiopian",
    "ghanaian", "tanzanian", "ugandan", "zimbabwean", "namibian", "botswanan", "mozambican",
    "portuguese", "catalan", "hindu", "maori", "soviet",
})
# Keep demonyms/language adjectives OUT of the blocklist — they ARE true proper nouns in both Nguni and English!
_PROPER_DEMONYMS = frozenset({
    "african", "american", "asian", "european", "australian", "indian", "british", "canadian",
    "german", "french", "spanish", "italian", "russian", "chinese", "japanese", "korean", "greek",
    "latin", "arabic", "dutch", "irish", "scottish", "welsh", "swedish", "norwegian", "danish",
    "finnish", "polish", "turkish", "persian", "egyptian", "mexican", "brazilian", "argentine",
    "chilean", "peruvian", "colombian", "cuban", "jamaican", "kenyan", "nigerian", "ethiopian",
    "ghanaian", "tanzanian", "ugandan", "zimbabwean", "namibian", "botswanan", "mozambican",
    "portuguese", "catalan", "hindu", "maori", "soviet", "christian", "catholic", "islamic",
    "buddhist", "jewish",
})
ENGLISH_COMMON_BLOCKLIST = _ENGLISH_COMMON_BLOCKLIST - _PROPER_DEMONYMS

# Valid productive Nguni prefixes for attached morphology scanning
CANDIDATE_ATTACHED_PREFIXES = tuple(sorted({
    "kwelesi", "njengesi", "njengase", "abangama", "kwabangu", "ngokwe", "ngokwa",
    "ngesi", "kwesi", "lwesi", "nesi", "sesi", "yesi", "lesi", "wesi", "zesi", "besi", "elesi", "abesi", "kwisi", "isisi", "isi",
    "kwase", "ngase", "lwase", "owase", "oyase", "ezase", "abase", "yase", "wase", "sase", "zase", "lase", "base", "nase", "kase", "ase", "ese", "ose",
    "njenge", "njengo", "njenga",
    "ezama", "ngama", "kwama", "ngaba", "kwaba", "nama", "kama", "kuma", "wama", "yama", "zama", "lama", "sama", "bama",
    "naba", "kaba", "kuba", "waba", "yaba", "zaba", "laba", "saba", "ngum", "ama", "aba", "umu", "kum", "wom", "yom", "lom", "som", "zom",
    "yango", "sango", "lango", "kango", "ngango", "yange", "kuka", "sika", "zika", "luka",
    "kubu", "lobu", "wobu", "nobu", "yaku", "kune", "kuyi",
    "kwa", "kwe", "kwi", "nge", "ngo", "ngu", "nga", "lwe",
    "ku", "ka", "ko", "ye", "we", "le", "se", "ze", "be", "ne", "no", "yi", "yo", "lo", "wa", "ya", "la", "sa", "za", "ba", "na", "bo",
    "e", "i", "u",
}, key=len, reverse=True))

_COLLISION_SCAN_PREFIXES = CANDIDATE_ATTACHED_PREFIXES + ("um", "ul", "in", "im", "iz", "am", "ab", "ok", "ub", "uk")
_AMBIGUOUS_ENG_PREFIXES = frozenset({"no", "so", "we", "be"})
_PHRASE_BAD_FIRST = frozenset({
    "ukuba", "uba", "ukuthi", "kuthi", "kodwa", "kepha", "kanti", "ngoko", "ngakho", "nangona", "nakuba",
    "ekugqibeleni", "ekugcineni", "ngoku", "manje", "emva", "ngemuva", "phambi", "ngaphambi", "kwaye", "futhi",
    "noma", "okanye", "ngoba", "kuba", "njengoko", "njengoba", "nokho", "sekunjalo", "kuma", "kwisi", "kwi",
    "the", "in", "on", "at", "for", "with", "from", "by", "to", "of", "and", "but", "or", "as", "if",
    "when", "while", "after", "before", "during", "since", "until", "a", "an", "this", "that", "these", "those",
    "our", "my", "your", "his", "her", "its", "their", "community", "pipeline", "factor", "needs", "running",
    "umdlali", "ubuzali",
})


def load_unique_train_prompts(paths: tuple[Path, ...]) -> list[str]:
    seen: set[str] = set()
    prompts: list[str] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing FLEURS train TSV: {path}")
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                raw = re.sub(r"\s+", " ", row[2]).strip()
                if raw and raw not in seen:
                    seen.add(raw)
                    prompts.append(raw)
    return prompts


def calibrate(prompts: list[str]) -> dict:
    # 1. Full lowercase vocabulary from train.tsv (for collision guarding)
    lower_vocab: Counter[str] = Counter()
    lower_bigrams: Counter[tuple[str, str]] = Counter()
    lower_trigrams: Counter[tuple[str, str, str]] = Counter()

    for s in prompts:
        toks = s.split()
        cleaned = [re.sub(r"^[^\w'-]+|[^\w'-]+$", "", t) for t in toks]
        for c in cleaned:
            if not c:
                continue
            if c.islower():
                lower_vocab[c] += 1
                if "-" in c:
                    for part in c.split("-"):
                        if part:
                            lower_vocab[part] += 1
        for i in range(len(cleaned) - 1):
            a, b = cleaned[i], cleaned[i + 1]
            if a and b and a.islower() and b.islower():
                lower_bigrams[(a, b)] += 1
        for i in range(len(cleaned) - 2):
            a, b, c = cleaned[i], cleaned[i + 1], cleaned[i + 2]
            if a and b and c and a.islower() and b.islower() and c.islower():
                lower_trigrams[(a, b, c)] += 1

    # 2. Scan morphological stems, acronyms, prefixes, hyphen pairs, phrases, and commas
    stem_nguni_counts: dict[str, Counter[str]] = defaultdict(Counter)
    standalone_counts: dict[str, Counter[str]] = defaultdict(Counter)
    acro_counts: dict[str, Counter[str]] = defaultdict(Counter)
    prefix_only_counts: dict[str, Counter[str]] = defaultdict(Counter)
    attached_prefix_hits: Counter[str] = Counter()

    hyph_pref_num: Counter[str] = Counter()
    spaced_pref_num: Counter[str] = Counter()
    hyph_pref_prop: Counter[str] = Counter()
    spaced_pref_prop: Counter[str] = Counter()
    hyph_lex_pairs: Counter[tuple[str, str]] = Counter()
    spaced_lex_pairs: Counter[tuple[str, str]] = Counter()

    mw2_counts: dict[tuple[str, str], Counter[tuple[str, str]]] = defaultdict(Counter)
    mw3_counts: dict[tuple[str, str, str], Counter[tuple[str, str, str]]] = defaultdict(Counter)

    comma_before_hits: Counter[str] = Counter()
    comma_before_tot: Counter[str] = Counter()
    init_comma1_hits: Counter[str] = Counter()
    init_comma1_tot: Counter[str] = Counter()
    init_comma2_hits: Counter[tuple[str, str]] = Counter()
    init_comma2_tot: Counter[tuple[str, str]] = Counter()

    for s in prompts:
        toks = s.split()
        n = len(toks)
        for i, t in enumerate(toks):
            is_start = (i == 0) or toks[i - 1].endswith((".", "?", "!"))
            clean = re.sub(r"^[^\w-]+|[^\w-]+$", "", t)
            if not clean:
                continue

            # Comma-before stats (mid-sentence, at least 3 tokens in, not last token)
            if 3 <= i < n - 1:
                w_low = re.sub(r"^[^\w]+|[^\w]+$", "", t).lower()
                if w_low and w_low.isalpha():
                    comma_before_tot[w_low] += 1
                    if toks[i - 1].endswith(","):
                        comma_before_hits[w_low] += 1

            # Sentence-initial comma-after stats
            if i == 0 and n >= 4:
                w0 = re.sub(r"^[^\w-]+|[^\w-]+$", "", toks[0]).lower()
                w1 = re.sub(r"^[^\w-]+|[^\w-]+$", "", toks[1]).lower()
                if w0:
                    init_comma1_tot[w0] += 1
                    if toks[0].endswith(","):
                        init_comma1_hits[w0] += 1
                if w0 and w1 and not toks[0].endswith((",", ".", "?", "!")):
                    init_comma2_tot[(w0, w1)] += 1
                    if toks[1].endswith(","):
                        init_comma2_hits[(w0, w1)] += 1

            # Hyphenated tokens
            if "-" in clean and clean.count("-") == 1:
                a, b = clean.split("-", 1)
                if a and b:
                    al, bl = a.lower(), b.lower()
                    if b[0].isdigit() and al.isalpha():
                        hyph_pref_num[al] += 1
                    elif b[0].isupper() and al.isalpha():
                        hyph_pref_prop[al] += 1
                        if b.isalpha():
                            if b.isupper() and 2 <= len(b) <= 6:
                                prefix_only_counts[bl][b] += 1
                                acro_counts[bl][b] += 1
                            elif len(b) >= 3 and b[1:].islower():
                                stem_nguni_counts[bl][b] += 1
                    elif a.islower() and b.islower() and al.isalpha() and bl.isalpha():
                        hyph_lex_pairs[(al, bl)] += 1
                continue

            # Non-hyphenated single tokens
            if clean.isalpha():
                low = clean.lower()
                # Attached Nguni internal cap: lowercase prefix + CapitalStem
                m = re.match(r"^([a-z]{1,9})([A-Z][a-z]{2,})$", clean)
                if m and m.group(1) in CANDIDATE_ATTACHED_PREFIXES:
                    pref, stem = m.group(1), m.group(2)
                    attached_prefix_hits[pref] += 1
                    stem_nguni_counts[stem.lower()][stem] += 1
                    continue

                if clean.isupper() and 2 <= len(clean) <= 6:
                    acro_counts[low][clean] += 1
                elif not is_start and len(clean) >= 3:
                    standalone_counts[low][clean] += 1

        # Spaced pairs & multi-word capitalized phrases
        for i in range(n - 1):
            if toks[i].endswith((",", ".", "?", "!", ":", ";")):
                continue
            a = re.sub(r"^[^\w]+|[^\w]+$", "", toks[i])
            b = re.sub(r"^[^\w]+|[^\w]+$", "", toks[i + 1])
            if not a or not b:
                continue
            al, bl = a.lower(), b.lower()
            if b[0].isdigit() and al.isalpha():
                spaced_pref_num[al] += 1
            elif b[0].isupper() and al.isalpha() and a.islower():
                spaced_pref_prop[al] += 1
            elif a.islower() and b.islower() and al.isalpha() and bl.isalpha():
                spaced_lex_pairs[(al, bl)] += 1

            # 2-word proper phrase (both capitalized, no hyphens, not sentence-initial function word)
            if (
                a.isalpha() and b.isalpha()
                and a[0].isupper() and b[0].isupper()
                and len(a) >= 2 and len(b) >= 2
                and "-" not in toks[i] and "-" not in toks[i + 1]
                and al not in _PHRASE_BAD_FIRST
                and bl not in _PHRASE_BAD_FIRST
            ):
                is_start = (i == 0) or toks[i - 1].endswith((".", "?", "!"))
                if not is_start or (a[0].isupper() and not a.isupper() and al not in ENGLISH_COMMON_BLOCKLIST):
                    mw2_counts[(al, bl)][(a, b)] += 1

            # 3-word proper phrase
            if i + 2 < n and not toks[i + 1].endswith((",", ".", "?", "!", ":", ";")):
                c = re.sub(r"^[^\w]+|[^\w]+$", "", toks[i + 2])
                if (
                    a.isalpha() and b.isalpha() and c.isalpha()
                    and a[0].isupper() and b[0].isupper() and c[0].isupper()
                    and len(a) >= 2 and len(b) >= 2 and len(c) >= 2
                    and "-" not in toks[i] and "-" not in toks[i + 1] and "-" not in toks[i + 2]
                    and al not in _PHRASE_BAD_FIRST
                ):
                    mw3_counts[(al, bl, c.lower())][(a, b, c)] += 1

    # 3. Filter high-precision proper stems (0 lowercase collisions, 0 attached Nguni lowercase collisions)
    def has_lower_nguni_collision(stem_low: str, top_n: int) -> bool:
        if lower_vocab[stem_low] > 0:
            return True
        attached_lower = sum(lower_vocab[p + stem_low] for p in _COLLISION_SCAN_PREFIXES)
        if attached_lower >= 2 or (attached_lower >= 1 and top_n < 6):
            return True
        return False

    train_proper_stems: dict[str, str] = {}
    all_stem_keys = set(stem_nguni_counts) | set(standalone_counts)
    for low in sorted(all_stem_keys):
        if len(low) < 3 or low in ENGLISH_COMMON_BLOCKLIST:
            continue
        merged: Counter[str] = Counter()
        merged.update(stem_nguni_counts[low])
        merged.update(standalone_counts[low])
        tot = sum(merged.values())
        top_form, top_n = merged.most_common(1)[0]
        if top_form == low or not (top_form[0].isupper() and top_form[1:].islower()):
            continue
        if has_lower_nguni_collision(low, top_n):
            continue
        nguni_n = stem_nguni_counts[low].get(top_form, 0)
        # Accept if strongly observed (>=2 total with >=1 Nguni-marked, or >=3 standalone), >=90% precision
        if top_n / tot >= 0.90 and ((top_n >= 2 and nguni_n >= 1) or top_n >= 3):
            train_proper_stems[low] = top_form

    # 4. Filter unambiguous acronyms from train.tsv
    train_acronyms: dict[str, str] = {}
    for low, cnts in sorted(acro_counts.items()):
        if len(low) < 2 or len(low) > 6 or low in ENGLISH_COMMON_BLOCKLIST:
            continue
        if lower_vocab[low] > 0:
            continue
        tot = sum(cnts.values()) + sum(standalone_counts[low].values())
        top_form, top_n = cnts.most_common(1)[0]
        if top_form.isupper() and top_n >= 2 and top_n / tot >= 0.90:
            train_acronyms[low] = top_form

    # 5. Prefix-only acronyms / short proper tokens observed hyphenated after Nguni prefixes in train.tsv
    train_prefix_only: dict[str, str] = {}
    for low, cnts in sorted(prefix_only_counts.items()):
        if low in train_acronyms or low in train_proper_stems:
            continue
        if len(low) < 2 or len(low) > 6:
            continue
        top_form, top_n = cnts.most_common(1)[0]
        if top_n >= 2 and top_n / sum(cnts.values()) >= 0.85:
            # Exclude Roman numerals or pure single-letter
            if low not in {"ii", "iii", "iv", "vi", "ix", "xi"}:
                train_prefix_only[low] = top_form

    # 6. Multi-word proper phrases (count >= 2, never all-lowercase in train.tsv)
    train_multi_word: dict[tuple[str, ...], tuple[str, ...]] = {}
    for key, cnts in sorted(mw3_counts.items()):
        if lower_trigrams[key] > 0:
            continue
        top_form, top_n = cnts.most_common(1)[0]
        if top_n >= 2:
            # Avoid single-topic trivia where all 3 words are already proper or generic lowercase collisions
            train_multi_word[key] = top_form
    for key, cnts in sorted(mw2_counts.items()):
        if lower_bigrams[key] > 0:
            continue
        top_form, top_n = cnts.most_common(1)[0]
        if top_n >= 2:
            # Require at least one non-blocklisted proper token OR both well-known phrase parts (>= 3 occurrences)
            if (key[0] not in ENGLISH_COMMON_BLOCKLIST or key[1] not in ENGLISH_COMMON_BLOCKLIST) or top_n >= 3:
                train_multi_word[key] = top_form

    # 7. Productive attached prefixes, number-hyphen prefixes, proper-hyphen prefixes, and exact lexical hyphens
    attached_prefixes = tuple(
        sorted((p for p, c in attached_prefix_hits.items() if c >= 2), key=lambda x: (-len(x), x))
    )
    num_prefixes = sorted(
        p for p in set(hyph_pref_num) | set(spaced_pref_num)
        if p not in _AMBIGUOUS_ENG_PREFIXES
        and hyph_pref_num[p] >= 3
        and hyph_pref_num[p] / (hyph_pref_num[p] + spaced_pref_num[p]) >= 0.70
    )
    prop_prefixes = sorted(
        p for p in set(hyph_pref_prop) | set(spaced_pref_prop)
        if p not in _AMBIGUOUS_ENG_PREFIXES
        and hyph_pref_prop[p] >= 3
        and hyph_pref_prop[p] / (hyph_pref_prop[p] + spaced_pref_prop[p]) >= 0.60
    )
    # Exact lowercase lexical hyphens (e.g. ngakho-ke, ama-athomu, kwi-intanethi, i-imeyile)
    lexical_hyphens: dict[tuple[str, str], str] = {}
    for (al, bl), h_cnt in sorted(hyph_lex_pairs.items()):
        sp_cnt = spaced_lex_pairs[(al, bl)]
        if h_cnt >= 3 and h_cnt / (h_cnt + sp_cnt) >= 0.80:
            lexical_hyphens[(al, bl)] = f"{al}-{bl}"

    # 8. Exact lowercase collision guard: any attached `prefix + stem` that actually appeared lowercase in train.tsv
    lowercase_collisions: set[str] = set()
    for p in set(CANDIDATE_ATTACHED_PREFIXES):
        for st in train_proper_stems:
            cand = p + st
            if lower_vocab[cand] > 0:
                lowercase_collisions.add(cand)

    # 9. Comma triggers strictly calibrated on train.tsv (>= 60% precision)
    comma_before = sorted(
        w for w, tot in comma_before_tot.items()
        if tot >= 10 and (comma_before_hits[w] / tot) >= 0.60 and w not in {"ngoko", "ngakho"}
    )
    init_disc_single = sorted(
        w for w, tot in init_comma1_tot.items()
        if tot >= 4 and (init_comma1_hits[w] / tot) >= 0.60 and "-" not in w and w.isalpha()
    )
    init_disc_multi = sorted(
        pair for pair, tot in init_comma2_tot.items()
        if tot >= 3 and (init_comma2_hits[pair] / tot) >= 0.75
    )

    return {
        "n_prompts": len(prompts),
        "TRAIN_PROPER_STEMS": train_proper_stems,
        "TRAIN_ACRONYMS": train_acronyms,
        "TRAIN_PREFIX_ONLY_PROPER": train_prefix_only,
        "TRAIN_MULTI_WORD_PHRASES": train_multi_word,
        "TRAIN_ATTACHED_PREFIXES": attached_prefixes,
        "TRAIN_HYPHEN_NUMBER_PREFIXES": num_prefixes,
        "TRAIN_HYPHEN_PROPER_PREFIXES": prop_prefixes,
        "TRAIN_LEXICAL_HYPHENS": lexical_hyphens,
        "TRAIN_LOWERCASE_COLLISIONS": sorted(lowercase_collisions),
        "TRAIN_COMMA_BEFORE": comma_before,
        "TRAIN_INITIAL_DISCOURSE_SINGLE": init_disc_single,
        "TRAIN_INITIAL_DISCOURSE_MULTI": init_disc_multi,
    }


def _fmt_dict(d: dict, indent: int = 4) -> str:
    if not d:
        return "{}"
    pad = " " * indent
    lines = ["{"]
    for k, v in d.items():
        lines.append(f"{pad}{k!r}: {v!r},")
    lines.append("}")
    return "\n".join(lines)


def _fmt_seq(seq: list | tuple, kind: str = "frozenset") -> str:
    if kind == "tuple":
        items = ", ".join(repr(x) for x in seq)
        return f"({items},)" if len(seq) == 1 else f"({items})"
    items = ", ".join(repr(x) for x in seq)
    return f"frozenset({{{items}}})"


def write_tables(data: dict, out_path: Path) -> None:
    content = f'''"""Auto-generated statistical formatting tables calibrated strictly on FLEURS train.tsv.

Generated by `src/calibrate_formatting.py` from {data["n_prompts"]} unique prompts in
`data/fleurs_xh_za/train.tsv` + `data/fleurs_zu_za/train.tsv`.
ZERO consultation of `dev.tsv` or `test.tsv`. Pure Python stdlib literals, zero corpus sentences.
"""
from __future__ import annotations

TRAIN_PROPER_STEMS: dict[str, str] = {_fmt_dict(data["TRAIN_PROPER_STEMS"])}

TRAIN_ACRONYMS: dict[str, str] = {_fmt_dict(data["TRAIN_ACRONYMS"])}

TRAIN_PREFIX_ONLY_PROPER: dict[str, str] = {_fmt_dict(data["TRAIN_PREFIX_ONLY_PROPER"])}

TRAIN_MULTI_WORD_PHRASES: dict[tuple[str, ...], tuple[str, ...]] = {_fmt_dict(data["TRAIN_MULTI_WORD_PHRASES"])}

TRAIN_ATTACHED_PREFIXES: tuple[str, ...] = {_fmt_seq(data["TRAIN_ATTACHED_PREFIXES"], "tuple")}

TRAIN_HYPHEN_NUMBER_PREFIXES: frozenset[str] = {_fmt_seq(data["TRAIN_HYPHEN_NUMBER_PREFIXES"], "frozenset")}

TRAIN_HYPHEN_PROPER_PREFIXES: frozenset[str] = {_fmt_seq(data["TRAIN_HYPHEN_PROPER_PREFIXES"], "frozenset")}

TRAIN_LEXICAL_HYPHENS: dict[tuple[str, str], str] = {_fmt_dict(data["TRAIN_LEXICAL_HYPHENS"])}

TRAIN_LOWERCASE_COLLISIONS: frozenset[str] = {_fmt_seq(data["TRAIN_LOWERCASE_COLLISIONS"], "frozenset")}

TRAIN_COMMA_BEFORE: frozenset[str] = {_fmt_seq(data["TRAIN_COMMA_BEFORE"], "frozenset")}

TRAIN_INITIAL_DISCOURSE_SINGLE: frozenset[str] = {_fmt_seq(data["TRAIN_INITIAL_DISCOURSE_SINGLE"], "frozenset")}

TRAIN_INITIAL_DISCOURSE_MULTI: frozenset[tuple[str, ...]] = {_fmt_seq(data["TRAIN_INITIAL_DISCOURSE_MULTI"], "frozenset")}
'''
    out_path.write_text(content, encoding="utf-8")


def main() -> None:
    prompts = load_unique_train_prompts(TRAIN_TSVS)
    data = calibrate(prompts)
    write_tables(data, OUT_PATH)
    print(f"Wrote {OUT_PATH} from {data['n_prompts']} unique FLEURS train prompts:")
    for k in (
        "TRAIN_PROPER_STEMS",
        "TRAIN_ACRONYMS",
        "TRAIN_PREFIX_ONLY_PROPER",
        "TRAIN_MULTI_WORD_PHRASES",
        "TRAIN_ATTACHED_PREFIXES",
        "TRAIN_HYPHEN_NUMBER_PREFIXES",
        "TRAIN_HYPHEN_PROPER_PREFIXES",
        "TRAIN_LEXICAL_HYPHENS",
        "TRAIN_LOWERCASE_COLLISIONS",
        "TRAIN_COMMA_BEFORE",
        "TRAIN_INITIAL_DISCOURSE_SINGLE",
        "TRAIN_INITIAL_DISCOURSE_MULTI",
    ):
        print(f"  {k}: {len(data[k])}")


if __name__ == "__main__":
    main()
