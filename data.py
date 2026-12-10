"""Dataset loading.

load_dataset(name, ...) returns a pandas DataFrame with columns
    text, label, register, split

Supported names
  20newsgroups : the real benchmark (needs internet the first time; scikit-learn
                 caches it in ~/scikit_learn_data). Official train/test split,
                 headers/footers/quotes removed to avoid trivial leakage.
  csv          : your own annotated data (--csv path --text-col --label-col,
                 optional --register-col for news / academic / social ...).
  demo         : a synthetic multi-register corpus (news / academic / social)
                 generated offline. It exists to exercise and test the pipeline
                 without a download. Scores on it are NOT benchmark results.
"""
import random

import pandas as pd

# ----------------------------------------------------------------------------
# synthetic demo corpus
# ----------------------------------------------------------------------------
TOPICS = {
    "sports": dict(
        N="match season coach striker tournament goal league championship referee stadium penalty "
          "defender playoff transfer trophy midfielder fixture medal athlete squad".split(),
        V="defeat score train sign dominate celebrate injure clinch outscore qualify".split(),
        A="unbeaten dominant young injured decisive thrilling veteran undefeated".split(),
        E="Barcelona Lakers Yankees Bayern Juventus Celtic".split()),
    "politics": dict(
        N="election parliament senator ballot coalition policy minister campaign referendum legislation "
          "voter treaty opposition cabinet governor mandate debate sanction reform amendment".split(),
        V="vote propose reject approve negotiate resign debate pass veto endorse".split(),
        A="conservative liberal controversial bipartisan proposed divisive national federal".split(),
        E="Senate Congress Kremlin Brussels Whitehall Bundestag".split()),
    "technology": dict(
        N="software algorithm processor startup network encryption database smartphone cloud developer chip "
          "platform robot firmware browser server bandwidth interface prototype framework".split(),
        V="deploy compile upgrade release optimize launch install stream automate patch".split(),
        A="scalable wireless opensource digital faster secure automated virtual".split(),
        E="Google Apple Microsoft Intel Nvidia Linux".split()),
    "health": dict(
        N="patient vaccine symptom clinic therapy diagnosis virus surgeon medication hospital infection dose "
          "nutrition disease cardiology trial outbreak nurse recovery immunity".split(),
        V="treat diagnose infect recover vaccinate prescribe monitor cure prevent operate".split(),
        A="chronic clinical contagious healthy severe mild infectious preventive".split(),
        E="WHO Mayo NHS Pfizer Moderna Hopkins".split()),
    "finance": dict(
        N="stock market investor inflation bond dividend portfolio earnings interest merger currency "
          "recession bank equity revenue budget loan hedge shareholder deficit".split(),
        V="invest trade borrow lend raise plunge surge hedge merge profit".split(),
        A="bullish bearish volatile fiscal profitable quarterly global speculative".split(),
        E="Goldman Nasdaq Fed Barclays Citi Dow".split()),
}
GENERIC_N = "report year group level change effect result time case way part number".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday".split()
SOURCES = "a spokesperson,sources close to the matter,a statement,local media".split(",")

TEMPLATES = {
    "news": [
        "{E} {V}s the {A} {N} on {day}, according to {src}.",
        "The {N} {V}ed after {E} announced a {A} {N2}.",
        "Analysts said the {A} {N} could {V} the {N2} in the coming weeks.",
        "{E} officials confirmed that {N}s and {N2}s remain {A}.",
        "{src} said the {N} was {A} and the {N2} would {V} next {day}.",
    ],
    "academic": [
        "In this paper, we study the {A} {N} and its effect on {N2}.",
        "We propose a novel {N} that {V}s the {N2} under {A} conditions.",
        "Experimental results show that the {A} {N} significantly {V}s the {N2} compared with baselines.",
        "Our analysis of {N} suggests implications for {N2} and {N3}.",
        "Previous work on {N} has {V}ed {A} {N2}; we extend this {N3} to a larger setting.",
    ],
    "social": [
        "omg {A} {N} today lol {N2} is so {A}",
        "cant believe {E} just {V}ed the {N} #{N2} #{N3}",
        "who else thinks the {N} is {A}?? {V} it already http://t.co/{rid}",
        "@{user} this {N} is {A} tbh",
        "{E} fans be like {N} {N2} {A} #{N3}",
    ],
}
NOISE = {"news": 0.15, "academic": 0.20, "social": 0.35}  # prob. a slot uses another topic
SENTS = {"news": (3, 5), "academic": (3, 5), "social": (1, 2)}


def _plural(w):
    if w.endswith("y") and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + ("es" if w.endswith(("s", "x", "ch", "sh")) else "s")


def _verb(v, suffix):
    if suffix == "s":
        return _plural(v)
    if v.endswith("e"):
        return v + "d"
    if v.endswith("y") and v[-2] not in "aeiou":
        return v[:-1] + "ied"
    return v + "ed"


def _fill(tpl, topic, register, rng):
    topics = list(TOPICS)

    def pick(slot):
        t = topic
        if rng.random() < NOISE[register]:
            t = rng.choice([x for x in topics if x != topic])
        return rng.choice(TOPICS[t][slot])

    def noun():
        return rng.choice(GENERIC_N) if rng.random() < 0.2 else pick("N")

    out = tpl
    for key in ("N", "N2", "N3"):
        while "{" + key + "}s" in out:
            out = out.replace("{" + key + "}s", _plural(noun()), 1)
        while "{" + key + "}" in out:
            out = out.replace("{" + key + "}", noun(), 1)
    while "{V}s" in out:
        out = out.replace("{V}s", _verb(pick("V"), "s"), 1)
    while "{V}ed" in out:
        out = out.replace("{V}ed", _verb(pick("V"), "ed"), 1)
    while "{V}" in out:
        out = out.replace("{V}", pick("V"), 1)
    while "{A}" in out:
        out = out.replace("{A}", pick("A"), 1)
    while "{E}" in out:
        out = out.replace("{E}", pick("E"), 1)
    out = out.replace("{day}", rng.choice(DAYS)).replace("{src}", rng.choice(SOURCES))
    out = out.replace("{rid}", "".join(rng.choices("abcdefgh12345", k=7)))
    out = out.replace("{user}", "user%d" % rng.randint(1, 999))
    return out


def make_demo_corpus(per_cell=400, seed=0):
    """per_cell documents for every (topic, register) pair."""
    rng = random.Random(seed)
    rows = []
    for topic in TOPICS:
        for register, tpls in TEMPLATES.items():
            lo, hi = SENTS[register]
            for _ in range(per_cell):
                k = rng.randint(lo, hi)
                text = " ".join(_fill(rng.choice(tpls), topic, register, rng) for _ in range(k))
                rows.append((text, topic, register))
    df = pd.DataFrame(rows, columns=["text", "label", "register"])
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------------
# loaders
# ----------------------------------------------------------------------------
def _split_stratified(df, test_size, seed):
    from sklearn.model_selection import train_test_split

    strat = df["label"].astype(str) + "|" + df["register"].astype(str)
    tr, te = train_test_split(df.index, test_size=test_size, random_state=seed, stratify=strat)
    df = df.copy()
    df["split"] = "train"
    df.loc[te, "split"] = "test"
    return df


def load_dataset(name, csv=None, text_col="text", label_col="label", register_col=None,
                 per_cell=400, test_size=0.25, seed=0):
    if name == "demo":
        return _split_stratified(make_demo_corpus(per_cell, seed), test_size, seed)

    if name == "20newsgroups":
        from sklearn.datasets import fetch_20newsgroups

        parts = []
        for subset in ("train", "test"):
            d = fetch_20newsgroups(subset=subset, remove=("headers", "footers", "quotes"),
                                   random_state=seed)
            parts.append(pd.DataFrame({
                "text": d.data,
                "label": [d.target_names[i] for i in d.target],
                "register": "newsgroup",
                "split": subset}))
        df = pd.concat(parts, ignore_index=True)
        return df[df["text"].str.strip().str.len() > 0].reset_index(drop=True)

    if name == "csv":
        if not csv:
            raise SystemExit("--csv PATH is required for --dataset csv")
        raw = pd.read_csv(csv)
        df = pd.DataFrame({"text": raw[text_col].astype(str), "label": raw[label_col].astype(str)})
        df["register"] = raw[register_col].astype(str) if register_col else "csv"
        return _split_stratified(df, test_size, seed)

    raise SystemExit(f"unknown dataset {name!r}")
