"""Text diagnostics for one demo run (run.json from run_mission.py), shown by demo/dashboard.py.

POST HOC: these diagnostics were designed on 2026-12-03, after the three demo videos had been run and scored
(E3). They are presentation aids for reading a report, not evaluations; no threshold below was validated, and no
number they produce belongs in docs/evaluation.md or the paper. Standard library only.

For each run:
- Event words: the spans of each caption that the frozen event list (run_mission.EVENTS, read from its source
  so the two cannot drift) matched, so a viewer sees exactly which word raised a "notable event".
- Caption language: words per caption, distinct-1 and distinct-2 over all captions (unique / total uni- and
  bigrams), and windows whose caption is a near-copy of the previous one (Jaccard similarity of content-word
  sets >= 0.8).
- Summary attribution (lexical): each summary sentence is linked to the caption with the highest content-word
  overlap, and its content words that appear in no caption are listed as "not in any caption". This is a
  word-overlap proxy, not entailment: a paraphrase is flagged and a contradiction using caption words is not.
- Repetition: the share of the raw summary's word 4-grams that occur more than once (0 = no repeats). Greedy
  decoding loops show up here.
- Redundancy across captions: novelty (the share of a caption's content words that no earlier caption used),
  the most frequent content words, phrases that recur in two or more captions (maximal repeats; see
  recurring_phrases), and the caption-by-caption Jaccard matrix.
- Summary anatomy: each summary word is labelled "copied" (part of a word bigram that also occurs in a caption),
  "caption word" (a content word some caption uses, in a new combination), "new" (a content word no caption
  uses) or "function" (a stop word); plus the share of summary bigrams and trigrams found in the captions
  (extractiveness), the compression ratio (caption words / summary words) and how many content words each
  window contributes to the summary (coverage).
"""

import ast
import re
from collections import Counter
from pathlib import Path

RUN_MISSION = Path(__file__).resolve().parent / "run_mission.py"
NEAR_COPY = 0.8
STOP = set("""a an the and or but of in on at to from by with for as into onto over under near through across along
around between behind beside above below up down out off is are was were be been being it its this that these those
there here some several many few one two three other another also while which who whom whose what where when then
than very can could may might will would has have had do does did not no yes they them their he she his her we our
you your i me my all both each more most such only just about can video shows show shown showing seen visible see
appears appear like area scene image frames frame
begins begin first then later final finally segment part progresses shifts continues including"""
            .split())  # last line: narration words a summary uses about the video itself


def load_events() -> list[tuple[str, re.Pattern]]:
    """The frozen EVENTS list, read from run_mission.py without importing it (it needs PyAV and torch)."""
    tree = ast.parse(RUN_MISSION.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "EVENTS" for t in node.targets):
            return [(label, re.compile(rf"\b(?:{rx})\b")) for label, rx in ast.literal_eval(node.value)]
    raise RuntimeError("EVENTS not found in run_mission.py")


EVENT_RES = load_events()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def content(text: str) -> set[str]:
    return {w for w in words(text) if w not in STOP and len(w) > 2}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def ngrams(ws: list[str], n: int) -> list[tuple]:
    return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def event_spans(caption: str) -> list[dict]:
    low = caption.lower()
    spans = [{"start": m.start(), "end": m.end(), "event": label}
             for label, rx in EVENT_RES for m in rx.finditer(low)]
    return sorted(spans, key=lambda s: s["start"])


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def distinct(ws_lists: list[list[str]], n: int) -> float | None:
    grams = [g for ws in ws_lists for g in ngrams(ws, n)]
    return round(len(set(grams)) / len(grams), 3) if grams else None


def repeated_4gram_share(text: str) -> float | None:
    grams = ngrams(words(text), 4)
    if not grams:
        return None
    counts = Counter(grams)
    return round(sum(c for c in counts.values() if c > 1) / len(grams), 3)


def recurring_phrases(word_lists: list[list[str]], top: int = 10) -> list[dict]:
    """Maximal repeats: phrases of 3+ words in 2+ captions that no one-word-longer phrase covers in as many
    captions, with at least two content words, ranked by captions x words; a phrase sharing a 3-word run with
    a higher-ranked one is dropped as a variant of it."""
    where: dict[tuple, set] = {}
    for k, ws in enumerate(word_lists):
        for n in range(3, len(ws) + 1):
            for g in ngrams(ws, n):
                where.setdefault(g, set()).add(k)
    rep = {g: ks for g, ks in where.items() if len(ks) >= 2}
    maximal = []
    for g, ks in rep.items():
        longer = [h for h in rep if len(h) == len(g) + 1 and (h[1:] == g or h[:-1] == g)]
        if any(len(rep[h]) == len(ks) for h in longer):
            continue
        if sum(w not in STOP and len(w) > 2 for w in g) < 2:
            continue
        maximal.append((g, ks))
    maximal.sort(key=lambda x: (-len(x[1]) * len(x[0]), -len(x[0])))
    kept, used = [], set()  # a phrase sharing any 3-word run with a higher-ranked one is a variant of it
    for g, ks in maximal:
        tri = set(ngrams(list(g), 3))
        if tri & used:
            continue
        kept.append((g, ks))
        used |= tri
    return [{"phrase": " ".join(g), "words": len(g), "captions": len(ks), "windows": sorted(ks)}
            for g, ks in kept[:top]]


def summary_anatomy(summary: str, word_lists: list[list[str]], caption_vocab: set) -> dict:
    cap_bi = {g for ws in word_lists for g in ngrams(ws, 2)}
    cap_tri = {g for ws in word_lists for g in ngrams(ws, 3)}
    pieces = [m.group(0) for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z]+", summary)]
    wi = [i for i, p in enumerate(pieces) if p[0].isalpha()]
    seq = [pieces[i].lower() for i in wi]
    kinds = {}
    for j, i in enumerate(wi):
        w = seq[j]
        copied = (j > 0 and (seq[j - 1], w) in cap_bi) or (j + 1 < len(seq) and (w, seq[j + 1]) in cap_bi)
        kinds[i] = ("copied" if copied else "function" if w in STOP or len(w) <= 2
                    else "caption_word" if w in caption_vocab else "new")
    bi, tri = ngrams(seq, 2), ngrams(seq, 3)
    caption_words = sum(len(ws) for ws in word_lists)
    return {
        "pieces": [{"text": p, "kind": kinds.get(i, "space")} for i, p in enumerate(pieces)],
        "kind_counts": dict(Counter(kinds.values())),
        "bigrams_in_captions": round(sum(g in cap_bi for g in bi) / len(bi), 3) if bi else None,
        "trigrams_in_captions": round(sum(g in cap_tri for g in tri) / len(tri), 3) if tri else None,
        "summary_words": len(seq),
        "caption_words": caption_words,
        "compression": round(caption_words / len(seq), 1) if seq else None,
    }


def analyse(run: dict) -> dict:
    wins = [w for w in run["windows"] if "caption" in w]
    cw = [content(w["caption"]) for w in wins]
    word_lists = [words(w["caption"]) for w in wins]

    timeline = []
    for k, w in enumerate(wins):
        sim = round(jaccard(cw[k], cw[k - 1]), 2) if k else None
        timeline.append({"index": w["index"], "start_s": w["start_s"], "end_s": w["end_s"], "caption": w["caption"],
                         "mean_logprob": w["mean_logprob"], "uncertain": w["uncertain"],
                         "truncated": w.get("truncated", False), "words": len(word_lists[k]),
                         "events": event_spans(w["caption"]), "sim_prev": sim,
                         "near_copy": sim is not None and sim >= NEAR_COPY})

    caption_vocab = set().union(*cw) if cw else set()
    summary = run["summary"]["text"] if isinstance(run["summary"], dict) else run["summary"]
    raw = run["summary"].get("raw", summary) if isinstance(run["summary"], dict) else summary
    # How the report's summary differs from the raw output. run_mission.trim_summary joins whitespace, then, if
    # the token limit was hit, cuts back to the last sentence end or, when there is none, appends " ...".
    flat = " ".join(raw.split())
    trim = None if flat == summary.strip() else "ellipsis" if summary.strip() == flat + " ..." else "cut"
    attributed = []
    for s in sentences(summary):
        sc = content(s)
        best = max(range(len(wins)), key=lambda k: len(sc & cw[k]), default=None)
        overlap = len(sc & cw[best]) if best is not None else 0
        attributed.append({"sentence": s,
                           "best_window": wins[best]["index"] if best is not None and overlap else None,
                           "overlap": overlap,
                           "unsupported": sorted(sc - caption_vocab)})

    n_words = [len(ws) for ws in word_lists]
    seen: set = set()
    for k, t in enumerate(timeline):
        t["novelty"] = round(len(cw[k] - seen) / len(cw[k]), 2) if cw[k] else None
        t["new_words"] = sorted(cw[k] - seen)
        t["content_words"] = len(cw[k])
        t["new_tokens"] = wins[k].get("new_tokens")
        t["frame_times_s"] = wins[k].get("frame_times_s", [])
        seen |= cw[k]
    summary_content = content(summary)
    for k, t in enumerate(timeline):
        t["in_summary"] = sorted(cw[k] & summary_content)
    freq = Counter(w for ws in word_lists for w in ws if w not in STOP and len(w) > 2)
    return {
        "post_hoc": True,
        "cutoff": run["uncertainty"]["cutoff"],
        "timeline": timeline,
        "failed": [{"index": w["index"], "start_s": w["start_s"], "end_s": w["end_s"], "error": w.get("error", "")}
                   for w in run["windows"] if "caption" not in w],
        "language": {
            "captions": len(wins),
            "failed": len(run["windows"]) - len(wins),
            "mean_words": round(sum(n_words) / len(n_words), 1) if n_words else None,
            "distinct_1": distinct(word_lists, 1),
            "distinct_2": distinct(word_lists, 2),
            "near_copies": sum(t["near_copy"] for t in timeline),
            "uncertain": sum(t["uncertain"] for t in timeline),
            "truncated": sum(t["truncated"] for t in timeline),
            "event_word_counts": Counter(s["event"] for t in timeline for s in t["events"]).most_common(),
            "total_words": sum(n_words),
            "vocabulary": len({w for ws in word_lists for w in ws}),
            "top_words": freq.most_common(15),
            "recurring_phrases": recurring_phrases(word_lists),
            "similarity": [[round(jaccard(a, b), 2) for b in cw] for a in cw],
        },
        "summary": {
            "text": summary,
            "raw": raw,
            "trimmed": trim is not None,
            "trim": trim,  # None, "cut" (back to the last full sentence) or "ellipsis" (no sentence end: " ..." added)
            "sentences": attributed,
            "repeated_4gram_share": repeated_4gram_share(raw),
            "unsupported_words": sorted({u for a in attributed for u in a["unsupported"]}),
            "anatomy": summary_anatomy(summary, word_lists, caption_vocab),
        },
        "notable": run["notable"],
    }
