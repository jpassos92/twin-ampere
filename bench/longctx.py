"""
Synthetic long-context prompts, built locally and reproducibly from a seed.

Filler text: sentences of random words drawn from the vocabulary of bench/corpus_help.txt. The words
are real but the sentences carry no meaning and never repeat, so the model cannot shortcut by
memorised text and prompt-lookup drafting gets no free matches. Prompt length is set in tokens using
a tokens-per-character ratio measured once against the server's /tokenize endpoint
(results/calib.json).

Two task kinds:

needle  (suite v1)  5 "secret code" sentences at 10/30/50/70/90 % depth; the model must list them.
                    Then a 300-word essay, so decode speed at depth is measured over a real answer.

ledger  (suite v2)  20 delivery records for 10 fictional warehouses, two per warehouse, spread from
                    5 % to 95 % of the prompt. The model must report the TOTAL crates per warehouse,
                    so it has to find every record across the whole context and add pairs. This is a
                    retrieval + aggregation test that a model only passes by using the full window.
"""
import random

CITIES = ['Lisbon', 'Osaka', 'Nairobi', 'Quito', 'Tromso']
WAREHOUSES = ['Amberfield', 'Brightwater', 'Coldbrook', 'Dunmore', 'Eastvale',
              'Fairhaven', 'Glenrock', 'Highmoor', 'Ironwood', 'Juniper']


def _filler(rnd, words):
    w = [rnd.choice(words) for _ in range(rnd.randint(8, 20))]
    s = ' '.join(w).capitalize() + '. '
    if rnd.random() < 0.08:
        s += '\n\n'
    return s


def _build(target_tokens, tok_per_char, rnd, words, inserts):
    """inserts: list of (fraction_of_length, sentence), sorted by fraction."""
    n_chars = int(target_tokens / tok_per_char)
    parts, total, i = [], 0, 0
    while total < n_chars:
        if i < len(inserts) and total >= inserts[i][0] * n_chars:
            s = inserts[i][1]
            i += 1
        else:
            s = _filler(rnd, words)
        parts.append(s)
        total += len(s)
    return ''.join(parts)


def needle_prompt(target_tokens, seed, tok_per_char, words):
    """Returns (prompt, {city: code})."""
    rnd = random.Random(seed)
    codes = [str(rnd.randint(100000, 999999)) for _ in CITIES]
    inserts = [(f, f'Important record: the secret code for {c} is {k}. ')
               for f, c, k in zip([0.1, 0.3, 0.5, 0.7, 0.9], CITIES, codes)]
    text = _build(target_tokens, tok_per_char, rnd, words, inserts)
    q = ('\n\n---\nQuestion: list the secret code for each city mentioned in the records above, as "City: code" '
         'lines. Then write a 300-word essay about how long documents are processed by language models.')
    return text + q, dict(zip(CITIES, codes))


def ledger_prompt(target_tokens, seed, tok_per_char, words):
    """Returns (prompt, {warehouse: total_crates})."""
    rnd = random.Random(seed)
    records = []
    for w in WAREHOUSES:
        for _ in range(2):
            records.append((w, rnd.randint(11, 499)))
    rnd.shuffle(records)
    fracs = [0.05 + 0.9 * i / (len(records) - 1) for i in range(len(records))]
    inserts = [(f, f'Delivery log: warehouse {w} received {n} crates. ') for f, (w, n) in zip(fracs, records)]
    totals = {}
    for w, n in records:
        totals[w] = totals.get(w, 0) + n
    text = _build(target_tokens, tok_per_char, rnd, words, inserts)
    q = ('\n\n---\nTask: the text above contains delivery log sentences for 10 warehouses, each appearing more '
         'than once. For every warehouse, add up all the crates it received. Answer with one line per warehouse '
         'in the form "Warehouse: total", sorted alphabetically, then one sentence on where in the text the '
         'records were.')
    return text + q, totals
