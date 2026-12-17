"""
Task suite v2: 23 shareable test prompts for benchmarking an OpenAI-compatible llama-server.

Design rules
------------
* Every prompt and every input text in this file was written for this benchmark. Names, companies,
  products and numbers are fictional. No personal data, no copyrighted text.
* The only external text is the llama-server --help output (bench/corpus_help.txt, MIT licensed,
  part of llama.cpp / llamAmpere), used where a long technical document is needed.
* Tasks cover the workloads that stress different parts of the server:
    - code generation, bug fixing, refactoring, "copy-heavy" edits (prompt-lookup / copy drafting)
    - prose, summarising a long document, rewriting
    - math and logic, with and without the model's thinking mode
    - structured output: free JSON, JSON-schema-constrained output (grammar), tool / function calls
    - translation into Portuguese and Chinese (non-Latin script exercises the drafter's vocabulary map)
    - short chat, multi-turn chat, markdown tables
* Each task has an automatic `check` (see bench/checks.py) so a run reports not only speed but also
  whether the server still produced a usable answer. Checks are deliberately lenient: they catch a
  broken feature (no tool call, invalid JSON, wrong language, truncated code), not subtle quality.

Task fields
-----------
id          unique name, used as the `task` column in results/requests.csv
category    code | writing | math | reasoning | structured | language | chat
max_tokens  generation cap for the request
think       True turns the model's thinking mode on (chat_template_kwargs.enable_thinking)
messages    OpenAI chat messages; corpus(a, b) returns a slice of the llama-server help text, where a
            and b are character offsets or marker strings (the slice runs from marker a to marker b)
extra       extra request fields merged into the payload (tools, response_format, ...)
check       dict consumed by bench/checks.py
exercises   one line saying what server capability the task stresses
"""

SUITE = 'v2'

# ----------------------------------------------------------------------------------------------
# Inputs written for this suite
# ----------------------------------------------------------------------------------------------
BUGGY_PY = '''def find_index(sorted_items, target, seen=[]):
    """Return the index of target in sorted_items, or -1. Remember every target looked up."""
    seen.append(target)
    lo, hi = 0, len(sorted_items)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_items[mid] == target:
            return mid
        if sorted_items[mid] < target:
            lo = mid
        else:
            hi = mid - 1
    return -1
'''

CALLBACK_JS = '''function loadDashboard(userId, done) {
  getUser(userId, function (err, user) {
    if (err) return done(err);
    getOrders(user.id, function (err, orders) {
      if (err) return done(err);
      getInvoices(orders.map(o => o.id), function (err, invoices) {
        if (err) return done(err);
        getShipping(orders, function (err, shipping) {
          if (err) return done(err);
          done(null, { user, orders, invoices, shipping });
        });
      });
    });
  });
}
'''

RECORDS_MODULE = '''import csv
import datetime
import statistics


DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y"]


def parse_date(text):
    for fmt in DATE_FORMATS:
        try:
            return datetime.datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    return None


def clean_amount(text):
    text = text.replace("$", "").replace(",", "").strip()
    if not text:
        return 0.0
    return round(float(text), 2)


def process_records(rows):
    """Turn raw CSV rows into clean dicts, skipping rows without a valid date."""
    out = []
    for row in rows:
        day = parse_date(row.get("date", ""))
        if day is None:
            continue
        out.append({
            "date": day,
            "store": row.get("store", "").strip().title(),
            "amount": clean_amount(row.get("amount", "")),
            "items": int(row.get("items", "0") or 0),
        })
    return out


def summarize(records):
    by_store = {}
    for r in records:
        by_store.setdefault(r["store"], []).append(r["amount"])
    return {
        store: {
            "total": round(sum(v), 2),
            "mean": round(statistics.mean(v), 2),
            "count": len(v),
        }
        for store, v in by_store.items()
    }


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return process_records(csv.DictReader(f))


if __name__ == "__main__":
    import sys
    data = load(sys.argv[1])
    for store, stats in sorted(summarize(data).items()):
        print(f"{store:20} {stats['count']:5} {stats['total']:12.2f} {stats['mean']:10.2f}")
'''

INVOICE_TEXT = '''INVOICE  No. NW-2026-0457
Northwind Office Supply Ltd., 14 Harbor Road, Port Elmswick
Date: 2026-03-14
Bill to: Example Co-op Bakery

  3 x Ergonomic office chair        @ 189.90   =   569.70
  2 x Standing desk frame           @ 249.00   =   498.00
  5 x Monitor arm                   @  34.50   =   172.50
                                        Subtotal  1240.20
                                        Shipping    25.00
                                        Tax 8%      99.22
                                        TOTAL     1364.42
Payment due within 30 days.'''

REVIEWS = [
    'Arrived early and works exactly as described.', 'Stopped charging after two days.',
    'It is a kettle. It boils water.', 'Best headphones I have owned, the battery lasts forever.',
    'The left strap tore the first time I used it.', 'Colour is slightly different from the photo, otherwise fine.',
    'Support replaced it within a week, very happy.', 'Instructions were missing and two screws did not fit.',
    'Does the job, nothing special.', 'Comfortable, light and the fabric feels great.',
    'Smells of plastic and the smell did not go away.', 'Average sound, average price.',
    'My kids love it and use it every day.', 'Broke when it fell from the table, very fragile.',
    'Delivery took the expected time.', 'Exceeded my expectations for the price.',
    'The app keeps crashing and the device will not pair.', 'Size runs as expected.',
    'Absolutely worth it, I bought a second one.', 'Lid does not close properly, leaks everywhere.',
]

ZH_SOURCE = ('Community libraries do far more than lend books. In many small towns they are the only place '
             'where anyone can use a computer, print a form, join a reading club or simply sit somewhere warm '
             'without paying. Librarians help older residents fill in online applications, teach teenagers how '
             'to judge whether a website is trustworthy, and organise weekend workshops on repairing bicycles or '
             'growing vegetables. When a library extends its opening hours, visits from families with young '
             'children usually rise first, followed by students preparing for exams. Funding these services is '
             'cheaper than most people expect, and the return in skills and social connection is hard to match.')

DENSE_PARAGRAPH = ('Speculative decoding accelerates autoregressive inference by employing a computationally '
                   'inexpensive draft mechanism to propose a contiguous sequence of candidate tokens, which the '
                   'target model subsequently verifies in a single batched forward pass; tokens are accepted up to '
                   'the first divergence under a rejection-sampling criterion that preserves the target '
                   'distribution, thereby amortising memory-bandwidth-bound weight reads across multiple emitted '
                   'tokens without altering output semantics.')

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'get_weather', 'description': 'Current weather for a city.',
        'parameters': {'type': 'object', 'properties': {
            'city': {'type': 'string'}, 'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']}},
            'required': ['city']}}},
    {'type': 'function', 'function': {
        'name': 'convert_currency', 'description': 'Convert an amount between two ISO currency codes.',
        'parameters': {'type': 'object', 'properties': {
            'amount': {'type': 'number'}, 'from': {'type': 'string'}, 'to': {'type': 'string'}},
            'required': ['amount', 'from', 'to']}}},
]

INVOICE_SCHEMA = {
    'type': 'object',
    'properties': {
        'invoice_number': {'type': 'string'},
        'vendor': {'type': 'string'},
        'date': {'type': 'string'},
        'items': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'description': {'type': 'string'}, 'quantity': {'type': 'integer'}, 'unit_price': {'type': 'number'}},
            'required': ['description', 'quantity', 'unit_price']}},
        'subtotal': {'type': 'number'},
        'total': {'type': 'number'},
    },
    'required': ['invoice_number', 'vendor', 'date', 'items', 'subtotal', 'total'],
}

PUZZLE = ('Five neighbours, Ana, Ben, Caio, Dora and Eva, live in houses 1 to 5 in a row (house 1 is the leftmost). '
          'Each owns a different pet: cat, dog, fish, parrot or rabbit.\n'
          '1. Ben lives in house 1.\n2. The fish lives in house 3.\n'
          '3. The parrot owner lives directly to the right of the dog owner.\n'
          '4. Caio lives in house 4 or house 5.\n5. Ana lives next to the fish owner.\n6. Dora owns the cat.\n'
          '7. Eva does not live at either end of the row.\n8. Eva lives somewhere to the left of Dora.\n'
          '9. The rabbit owner lives next to the cat owner.\n10. The cat is not in house 5.\n'
          'Give the house number, person and pet for every house, then explain the deduction briefly.')
# Unique solution (verified by brute force over all 14,400 assignments):
# 1 Ben dog, 2 Ana parrot, 3 Eva fish, 4 Dora cat, 5 Caio rabbit


def u(text):
    return [{'role': 'user', 'content': text}]


# ----------------------------------------------------------------------------------------------
# The suite. `corpus(a, b)` placeholders are resolved by the harness (bench/sweep.py).
# ----------------------------------------------------------------------------------------------
def tasks(corpus):
    return [
        # ---------------- code
        dict(id='code_lru_ttl', category='code', max_tokens=2048, think=False,
             messages=u('Write a complete Python module implementing a thread-safe LRU cache with a per-entry TTL, '
                        'type hints and docstrings, followed by a pytest test suite. Output only code in one '
                        'python code block.'),
             check=dict(type='python_syntax', regex=[r'class\s+\w+', r'def test_']),
             exercises='long structured code output; MTP drafting on predictable syntax'),
        dict(id='code_sql', category='code', max_tokens=700, think=False,
             messages=u('A bookstore database has tables authors(id, name), books(id, author_id, title, price), '
                        'orders(id, customer_email, created_at) and order_items(order_id, book_id, quantity). '
                        'Write PostgreSQL queries for: (1) revenue per author in 2025, highest first; '
                        '(2) the 5 best-selling books by quantity; (3) customers with more than 3 orders; '
                        '(4) books never ordered. One code block per query with a one-line explanation.'),
             check=dict(type='regex', regex=[r'SELECT', r'JOIN', r'GROUP BY', r'HAVING|NOT EXISTS|LEFT JOIN']),
             exercises='code with a fixed vocabulary'),
        dict(id='code_bugfix', category='code', max_tokens=800, think=False,
             messages=u('This Python function has bugs. Explain each bug in one sentence, then give the corrected '
                        'function in one python code block.\n\n```python\n' + BUGGY_PY + '```'),
             check=dict(type='python_syntax', regex=[r'mid \+ 1|mid\+1', r'None']),
             exercises='reading input code and reproducing most of it (copy drafting)'),
        dict(id='code_refactor_js', category='code', max_tokens=700, think=False,
             messages=u('Refactor this callback-style JavaScript to async/await, keeping the same behaviour and '
                        'error handling. Assume each get* function has a promise-returning version. Output the code '
                        'and a two-sentence note on what changed.\n\n```javascript\n' + CALLBACK_JS + '```'),
             check=dict(type='regex', regex=[r'async\s+function|async\s*\(', r'await']),
             exercises='code transformation'),
        dict(id='code_copy_edit', category='code', max_tokens=1400, think=False,
             messages=u('Make exactly these edits to the module below and return the whole updated file in one '
                        'python code block, nothing else: rename process_records to normalize_records everywhere, '
                        'and add type hints to every function signature.\n\n```python\n' + RECORDS_MODULE + '```'),
             check=dict(type='python_syntax', regex=[r'def normalize_records\('], not_regex=[r'process_records']),
             exercises='output mostly copies the prompt: n-gram relay, copy mode, prompt lookup'),
        # ---------------- writing
        dict(id='prose_story', category='writing', max_tokens=1024, think=False,
             messages=u('Write an engaging 700-word short story about a lighthouse keeper who discovers that the '
                        'light is being used to send messages to someone across the sea.'),
             check=dict(type='words', min=350),
             exercises='free prose: the hardest case for draft acceptance'),
        dict(id='prose_email', category='writing', max_tokens=500, think=False,
             messages=u('Write a polite, firm email from Maria Costa, operations lead at Example Co-op Bakery, '
                        'declining a renewal proposal from Northwind Office Supply because of a 30% price increase, '
                        'while leaving the door open for a revised offer. Under 220 words.'),
             check=dict(type='regex', regex=[r'Northwind', r'30\s*%|thirty percent']),
             exercises='short business writing'),
        dict(id='summarize_doc', category='writing', max_tokens=700, think=False,
             messages=u('Summarise the following command-line documentation for a new user in at most 12 bullet '
                        'points, grouping related options.\n\n' + corpus(0, 24000)),
             check=dict(type='regex', regex=[r'(?im)^\s*[-*•]|^\s*\d+\.'], words_min=80),
             exercises='~6K-token prompt: prefill speed plus summarising'),
        dict(id='rewrite_simple', category='writing', max_tokens=300, think=False,
             messages=u('Rewrite this for a curious 12-year-old, in under 120 words:\n\n' + DENSE_PARAGRAPH),
             check=dict(type='words', min=40, max=200),
             exercises='short rewrite'),
        # ---------------- math
        dict(id='math_tank', category='math', max_tokens=1024, think=False,
             messages=u('Solve step by step: a tank is filled by pipe A in 6 hours and by pipe B in 4 hours, and '
                        'drained by pipe C in 12 hours. All three open at 8:00 with the tank empty; pipe B is '
                        'closed at 9:30. At what time is the tank full? Give the final answer as HH:MM.'),
             check=dict(type='regex', regex=[r'15:30|3:30\s*(p\.?m\.?|PM)']),
             exercises='arithmetic chain with a checkable answer'),
        dict(id='math_induction', category='math', max_tokens=900, think=False,
             messages=u('Prove by induction that the sum of the first n odd numbers is n^2. Then use it to compute '
                        'the sum of the first 250 odd numbers, and the sum of the odd numbers from 101 to 499.'),
             # 250^2 = 62,500 and 250^2 - 50^2 = 60,000; numbers may be written 62,500 / 62 500 / 62{,}500
             check=dict(type='regex', regex=[r'62(?:\{,\}|[,\s.])?500', r'60(?:\{,\}|[,\s.])?000']),
             exercises='proof writing with checkable numbers'),
        dict(id='reasoning_think_puzzle', category='reasoning', max_tokens=2048, think=True,
             messages=u(PUZZLE),
             check=dict(type='regex', regex=[r'Eva[^\n]{0,40}fish|fish[^\n]{0,40}Eva',
                                             r'Caio[^\n]{0,40}rabbit|rabbit[^\n]{0,40}Caio',
                                             r'Dora[^\n]{0,40}cat|cat[^\n]{0,40}Dora']),
             exercises='thinking mode: reasoning tokens, answer reserve'),
        dict(id='reasoning_think_crt', category='reasoning', max_tokens=2048, think=True,
             messages=u('Find the smallest positive integer n such that n leaves remainder 2 when divided by 3, '
                        'remainder 3 when divided by 5, and remainder 2 when divided by 7. Show the method.'),
             check=dict(type='regex', regex=[r'\b23\b']),
             exercises='thinking mode, short answer after a long hidden reasoning'),
        # ---------------- structured output
        dict(id='extract_json_docs', category='structured', max_tokens=1536, think=False,
             messages=u('Below is the speculative-decoding section of a command-line reference. Extract the first '
                        '15 options into a JSON array of objects {"flag": string, "default": string, '
                        '"summary": string}, summary under 15 words. '
                        'Output only the JSON.\n\n'
                        + corpus('----- speculative params -----', '----- example-specific params -----')),
             check=dict(type='json', min_items=10),
             exercises='long prompt + JSON output'),
        dict(id='json_schema_invoice', category='structured', max_tokens=600, think=False,
             messages=u('Extract this invoice into JSON.\n\n' + INVOICE_TEXT),
             extra={'response_format': {'type': 'json_schema',
                                        'json_schema': {'name': 'invoice', 'strict': True, 'schema': INVOICE_SCHEMA}}},
             check=dict(type='json', required=['invoice_number', 'vendor', 'date', 'items', 'subtotal', 'total'],
                        equals={'total': 1364.42}, items_len={'items': 3}),
             exercises='grammar-constrained decoding (json_schema) with speculative drafts'),
        dict(id='tool_call', category='structured', max_tokens=400, think=False,
             messages=u('What is the weather in Lisbon right now in celsius? Use the tools.'),
             extra={'tools': TOOLS, 'tool_choice': 'auto'},
             check=dict(type='tool_call', name='get_weather', args=['city']),
             exercises='function calling through the chat template and tool-call parser'),
        dict(id='classify_csv', category='structured', max_tokens=400, think=False,
             messages=u('Classify each product review as positive, negative or neutral. Output only CSV lines '
                        '"id,label" with no header, one per review.\n\n'
                        + '\n'.join(f'{i + 1}. {r}' for i, r in enumerate(REVIEWS))),
             check=dict(type='lines', pattern=r'^\s*\d+\s*,\s*(positive|negative|neutral)\s*$', min=18),
             exercises='many short structured lines'),
        # ---------------- language
        dict(id='translate_pt', category='language', max_tokens=768, think=False,
             messages=u('Translate the following technical text into Brazilian Portuguese, preserving formatting:'
                        '\n\n' + corpus(0, 5000)),
             check=dict(type='regex', regex=[r'\b(para|de|do|da|que|não)\b']),
             exercises='translation of a technical text (Latin script)'),
        dict(id='translate_zh', category='language', max_tokens=600, think=False,
             messages=u('Translate into Simplified Chinese. Output only the translation.\n\n' + ZH_SOURCE),
             check=dict(type='cjk', min_ratio=0.3),
             exercises='non-Latin output: tests the MTP draft vocabulary shortlist and its bypass'),
        dict(id='answer_es', category='language', max_tokens=400, think=False,
             messages=u('Responde en español, en unas 120 palabras: ¿por qué el cielo es azul '
                        'durante el día y rojizo al atardecer?'),
             check=dict(type='regex', regex=[r'\b(la|el|de|que|luz)\b']),
             exercises='answering in another language'),
        # ---------------- chat
        dict(id='chat_short', category='chat', max_tokens=200, think=False,
             messages=u('In three sentences, what is the difference between a mixture-of-experts model and a '
                        'dense model?'),
             check=dict(type='words', min=20, max=160),
             exercises='short answer: latency-bound, little room for drafting'),
        dict(id='chat_multiturn', category='chat', max_tokens=400, think=False,
             messages=[
                 {'role': 'user', 'content': 'I want to start a small vegetable garden on a sunny balcony.'},
                 {'role': 'assistant', 'content': 'Great idea. How much space do you have, and which vegetables '
                                                  'do you like to eat?'},
                 {'role': 'user', 'content': 'About 3 square metres. I mostly eat tomatoes, lettuce and peppers.'},
                 {'role': 'assistant', 'content': 'That is enough for a few large containers. Tomatoes and peppers '
                                                  'like full sun; lettuce prefers some shade in summer.'},
                 {'role': 'user', 'content': 'Give me a planting plan for those three vegetables as a short list, '
                                             'with container sizes.'}],
             check=dict(type='regex', regex=[r'(?i)tomato', r'(?i)lettuce', r'(?i)pepper']),
             exercises='multi-turn history through the chat template'),
        dict(id='chat_table', category='chat', max_tokens=500, think=False,
             messages=u('Compare quicksort, mergesort and heapsort in a markdown table with columns: average time, '
                        'worst case, extra memory, stable, typical use. Then add two sentences of advice.'),
             check=dict(type='regex', regex=[r'\|.*\|.*\|', r'(?i)heapsort']),
             exercises='markdown table output'),
    ]
