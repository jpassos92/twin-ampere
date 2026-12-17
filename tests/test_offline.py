"""
Offline tests: no GPU and no server needed. They check that the suites build, that every check
accepts a correct answer and rejects a broken one, and that the long-context generators are
deterministic and place the expected data.

  python -m pytest tests            (or: python tests/test_offline.py)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bench'))

import checks  # noqa: E402
import longctx  # noqa: E402
from suites import suite_v1, suite_v2  # noqa: E402

CORPUS = open(os.path.join(os.path.dirname(__file__), '..', 'bench', 'corpus_help.txt'), encoding='utf-8').read()
WORDS = sorted(set(w.lower() for w in __import__('re').findall(r'[A-Za-z]{3,12}', CORPUS)))


def corpus(a, b):
    a = CORPUS.index(a) if isinstance(a, str) else a
    b = CORPUS.index(b) if isinstance(b, str) else b
    return CORPUS[a:b]


def test_suites_build():
    v1 = suite_v1.tasks(corpus)
    v2 = suite_v2.tasks(corpus)
    assert len(v1) == 7
    assert len(v2) >= 20
    ids = [t['id'] for t in v2]
    assert len(ids) == len(set(ids))
    for t in v2:
        assert t['check'] and t['messages'] and t['max_tokens'] > 0 and t['exercises']


def test_python_check():
    chk = dict(type='python_syntax', regex=[r'def normalize_records\('], not_regex=[r'process_records'])
    good = '```python\ndef normalize_records(rows: list) -> list:\n    return rows\n```'
    bad = '```python\ndef normalize_records(rows:\n```'
    assert checks.run_check(chk, good, {})[0]
    assert not checks.run_check(chk, bad, {})[0]
    assert not checks.run_check(chk, good.replace('normalize', 'process'), {})[0]


def test_json_check():
    t = [x for x in suite_v2.tasks(corpus) if x['id'] == 'json_schema_invoice'][0]
    good = ('{"invoice_number":"NW-2026-0457","vendor":"Northwind","date":"2026-03-14","items":[{},{},{}],'
            '"subtotal":1240.2,"total":1364.42}')
    assert checks.run_check(t['check'], good, {})[0]
    assert not checks.run_check(t['check'], good.replace('1364.42', '1364.00'), {})[0]
    assert not checks.run_check(t['check'], 'not json', {})[0]


def test_tool_call_check():
    chk = dict(type='tool_call', name='get_weather', args=['city'])
    msg = {'tool_calls': [{'function': {'name': 'get_weather', 'arguments': '{"city": "Lisbon", "unit": "celsius"}'}}]}
    assert checks.run_check(chk, '', msg)[0]
    assert not checks.run_check(chk, 'It is sunny.', {})[0]


def test_lines_cjk_words():
    assert checks.run_check(dict(type='lines', pattern=r'^\d+,(positive|negative)$', min=2), '1,positive\n2,negative', {})[0]
    assert checks.run_check(dict(type='cjk', min_ratio=0.3), '社区图书馆不仅仅是借书的地方。', {})[0]
    assert not checks.run_check(dict(type='cjk', min_ratio=0.3), 'Community libraries', {})[0]
    assert checks.run_check(dict(type='words', min=3, max=5), 'one two three four', {})[0]


def test_puzzle_answer_check():
    t = [x for x in suite_v2.tasks(corpus) if x['id'] == 'reasoning_think_puzzle'][0]
    ans = 'House 1: Ben - dog\nHouse 2: Ana - parrot\nHouse 3: Eva - fish\nHouse 4: Dora - cat\nHouse 5: Caio - rabbit'
    assert checks.run_check(t['check'], ans, {})[0]
    assert not checks.run_check(t['check'], ans.replace('Dora - cat', 'Dora - dog'), {})[0]


def test_puzzle_has_one_solution():
    from itertools import permutations
    people, pets = ['Ana', 'Ben', 'Caio', 'Dora', 'Eva'], ['cat', 'dog', 'fish', 'parrot', 'rabbit']
    sols = []
    for H in permutations(range(1, 6)):
        h = dict(zip(people, H))
        for P in permutations(pets):
            p = dict(zip(people, P))
            o = {v: k for k, v in p.items()}
            hp = {h[x]: p[x] for x in people}
            if (h['Ben'] == 1 and hp[3] == 'fish' and h[o['parrot']] == h[o['dog']] + 1 and h['Caio'] in (4, 5)
                    and abs(h['Ana'] - h[o['fish']]) == 1 and p['Dora'] == 'cat' and h['Eva'] not in (1, 5)
                    and h['Eva'] < h['Dora'] and abs(h[o['rabbit']] - h[o['cat']]) == 1 and hp[5] != 'cat'):
                sols.append(sorted((h[x], x, p[x]) for x in people))
    assert sols == [[(1, 'Ben', 'dog'), (2, 'Ana', 'parrot'), (3, 'Eva', 'fish'), (4, 'Dora', 'cat'), (5, 'Caio', 'rabbit')]]


def test_math_answers_and_truncated_code():
    t = {x['id']: x for x in suite_v2.tasks(corpus)}
    latex = 'first: $\\boxed{62{,}500}$ ... second: $\\boxed{60{,}000}$'
    assert checks.run_check(t['math_induction']['check'], latex, {})[0]
    assert checks.run_check(t['math_induction']['check'], '62,500 and 60 000', {})[0]
    assert not checks.run_check(t['math_induction']['check'], '62,500 and 59,900', {})[0]
    assert checks.run_check(t['math_tank']['check'], 'The tank is full at 15:30.', {})[0]
    truncated = '```python\nclass Cache:\n    pass\n\ndef test_x(:\n'
    assert checks.run_check(t['code_lru_ttl']['check'], truncated, {})[1].startswith('syntax error line 4')


def test_extract_section_has_enough_options():
    doc = corpus('----- speculative params -----', '----- example-specific params -----')
    assert doc.count('\n--spec') >= 15


def test_ledger():
    p1, tot1 = longctx.ledger_prompt(20000, 5, 0.2, WORDS)
    p2, tot2 = longctx.ledger_prompt(20000, 5, 0.2, WORDS)
    assert p1 == p2 and tot1 == tot2                     # deterministic
    assert len(tot1) == 10
    assert p1.count('Delivery log:') == 20
    for w, n in tot1.items():                            # totals match the records in the text
        import re
        assert sum(int(x) for x in re.findall(rf'warehouse {w} received (\d+) crates', p1)) == n
    good = '\n'.join(f'{w}: {n}' for w, n in sorted(tot1.items()))
    assert checks.run_check({'type': 'ledger'}, good, {}, tot1) == (True, '10/10 totals correct')
    wrong = good.replace(str(tot1['Amberfield']), str(tot1['Amberfield'] + 1))
    assert checks.run_check({'type': 'ledger'}, wrong, {}, tot1)[0] is False


def test_needle():
    p, codes = longctx.needle_prompt(20000, 3, 0.2, WORDS)
    assert all(f'secret code for {c} is {k}' in p for c, k in codes.items())


def test_vision_tasks():
    import vision
    good = {'vision_shapes_text': 'A red circle and a blue square, with the text "TWIN 42".',
            'vision_bar_chart': 'South = 31',
            'vision_receipt_ocr': 'Espresso 3.40, Almond croissant 4.15, Orange juice 2.95. Total: 10.50',
            'vision_count_dots': '7', 'vision_table_lookup': '38'}
    bad = {'vision_shapes_text': 'A green triangle.', 'vision_bar_chart': 'East = 22',
           'vision_receipt_ocr': 'Total 10.05', 'vision_count_dots': '11', 'vision_table_lookup': '45'}
    ts = vision.tasks()
    assert len(ts) == 5
    for t in ts:
        url = t['messages'][0]['content'][0]['image_url']['url']
        assert url.startswith('data:image/png;base64,') and len(url) > 5000
        assert checks.run_check(t['check'], good[t['id']], {}, None)[0] is True, t['id']
        assert checks.run_check(t['check'], bad[t['id']], {}, None)[0] is False, t['id']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
