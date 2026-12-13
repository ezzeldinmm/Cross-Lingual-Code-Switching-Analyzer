"""Metrics at the original annotation unit and reproducible error slices."""
from collections import defaultdict
from .text import LID, SENTIMENT, nfc

def classification(truth, predicted, labels):
    matrix = [[0 for _ in labels] for _ in labels]
    indexes = {label: i for i, label in enumerate(labels)}
    for gold, actual in zip(truth, predicted, strict=True):
        matrix[indexes[gold]][indexes[actual]] += 1
    support = [sum(row) for row in matrix]
    by_class = {}
    for i, label in enumerate(labels):
        retrieved = sum(row[i] for row in matrix)
        true = matrix[i][i]
        by_class[label] = dict(support=support[i], precision=true / retrieved if retrieved else 0,
                               recall=true / support[i] if support[i] else 0,
                               f1=2 * true / (retrieved + support[i]) if retrieved + support[i] else 0)
    total = sum(support)
    return dict(count=total, labels=list(labels), confusion=matrix, per_class=by_class,
                macro_f1=sum(x["f1"] for x in by_class.values()) / len(labels) if total else None,
                micro_f1=sum(matrix[i][i] for i in range(len(labels))) / total if total else None)

def evaluate_lid(rows):
    combined = defaultdict(list)
    for row in rows:
        tokens = row["tokens"]
        switches = defaultdict(set)
        lexical = [i for i, token in enumerate(tokens) if token["lid"] in ("AR", "EN")]
        for i, j in zip(lexical, lexical[1:]):
            if tokens[i]["lid"] != tokens[j]["lid"]:
                kind = "within" if tokens[i]["sentence_id"] == tokens[j]["sentence_id"] else "between"
                switches[i].add(kind)
                switches[j].add(kind)
        for i, (token, guess) in enumerate(zip(tokens, row["lid_predictions"], strict=True)):
            label = token["lid"]
            if label is None:
                continue
            categories = ["all", f"source/{row['source']}", f"script/{token['script']}"]
            if any(c.isalpha() for c in token["surface"]):
                categories += ["lexical"]
            if label == "AR" and token["script"] == "latin":
                categories += ["script/franco"]
            if label == "EN" and token["script"] == "arabic":
                categories += ["script/english_in_arabic"]
            if row.get("dialect", "unknown") != "unknown":
                categories += [f"dialect/{row['dialect']}"]
            categories += [f"switch/{x}" for x in sorted(switches[i] or {"none"})]
            for category in categories:
                combined[category].append((label, guess))
    return _score_slices(combined, LID)

def evaluate_sentiment(rows):
    combined = defaultdict(list)
    for row in rows:
        if row["sentiment"] in SENTIMENT:
            pair = (row["sentiment"], row["sentiment_prediction"])
            combined["all"].append(pair)
            combined[f"source/{row['source']}"].append(pair)
            if row.get("dialect", "unknown") != "unknown":
                combined[f"dialect/{row['dialect']}"].append(pair)
    return _score_slices(combined, SENTIMENT)

def _score_slices(combined, labels):
    return {name: classification(*zip(*pairs), labels) for name, pairs in sorted(combined.items())}

def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        cur = [i]
        for j, expected in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (char != expected)))
        prev = cur
    return prev[-1]

def evaluate_normalization(rows):
    count = hits = changed = errors = correct_inputs = bad_rewrites = chars = 0
    for row in rows:
        for token, value in zip(row["tokens"], row["normalized_values"], strict=True):
            alternatives = [nfc(x) for x in token.get("gold_normalization") or []]
            if not alternatives:
                continue
            raw = nfc(token["surface"])
            count += 1
            hits += value in alternatives
            changed += value != raw
            correct_inputs += raw in alternatives
            bad_rewrites += raw in alternatives and value not in alternatives
            reference = min(alternatives, key=lambda x: (distance(value, x), x))
            errors += distance(value, reference)
            chars += len(reference)
    return dict(count=count, exact_match=hits / count if count else None,
                coverage=changed / count if count else None,
                character_error_rate=errors / chars if chars else None,
                correct_inputs=correct_inputs, incorrect_changes_to_correct_inputs=bad_rewrites)
