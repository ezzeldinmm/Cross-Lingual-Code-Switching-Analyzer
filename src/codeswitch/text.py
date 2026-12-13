"""One original-token coordinate system for both text views."""
from collections import defaultdict
import unicodedata

import regex

LID = ("AR", "EN", "NE", "OTHER")
SENTIMENT = ("POS", "NEG", "NEU")
IGNORE = -100
TOKEN = regex.compile(
    r"https?://[^\s!?؟،]+(?<![.])|[@#][\p{L}\p{M}\p{N}_]+|"
    r"[\p{L}\p{M}\p{N}_]+(?:['’][\p{L}\p{M}\p{N}_]+)*|(?=\S)\X",
    regex.VERSION1,
)
BOUNDARIES = set(".!?؟…。！")
SEED_EXAMPLE = "el movie كانت gamda gedan"

def nfc(value):
    return unicodedata.normalize("NFC", value)

def script(value):
    arabic = bool(regex.search(r"[\p{L}&&\p{Script=Arabic}]", value, regex.VERSION1))
    latin = bool(regex.search(r"[\p{L}&&\p{Script=Latin}]", value, regex.VERSION1))
    if arabic and latin:
        return "mixed"
    return "arabic" if arabic else "latin" if latin else "other"

def tokenize(raw):
    tokens = []
    sentence = 0
    ended = False
    for match in TOKEN.finditer(raw):
        value = match.group()
        if ended and not all(c in BOUNDARIES for c in value):
            sentence += 1
            ended = False
        tokens.append(dict(surface=value, start=match.start(), end=match.end(),
                           sentence_id=sentence, script=script(value), lid=None))
        ended = ended or all(c in BOUNDARIES for c in value)
    return tokens

def make_lexicon(posts):
    common = defaultdict(set)
    contextual = set()
    for post in posts:
        if post["split"] != "train" or post["source"] != "team":
            continue
        tokens = post["tokens"]
        words = [nfc(token["surface"]).casefold() for token in tokens]
        for i, token in enumerate(tokens):
            accepted = token.get("gold_normalization") or []
            if len(accepted) == 1:
                key = words[i]
                if token.get("normalization_contextual"):
                    contextual.add(key)
                    previous = words[i - 1] if i else ""
                    following = words[i + 1] if i + 1 < len(words) else ""
                    key = f"{previous}|{key}|{following}"
                common[key].add(nfc(accepted[0]))
    return {key: next(iter(values)) for key, values in sorted(common.items())
            if len(values) == 1 and key not in contextual}

def view(tokens, lexicon, normalized):
    values = [nfc(t["surface"]) for t in tokens]
    if not normalized:
        return values
    result = []
    for index, value in enumerate(values):
        previous = values[index - 1].casefold() if index else ""
        following = values[index + 1].casefold() if index + 1 < len(values) else ""
        key = value.casefold()
        result.append(lexicon.get(f"{previous}|{key}|{following}", lexicon.get(key, value)))
    return result

def render(raw, tokens, values):
    pieces = []
    end = 0
    for token, value in zip(tokens, values, strict=True):
        pieces.extend((raw[end:token["start"]], value))
        end = token["end"]
    return "".join(pieces) + raw[end:]
