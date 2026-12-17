"""
Automatic answer checks for the task suites.

A check answers one question: did the server still produce a usable answer of the requested kind?
It is not a quality score. Each check returns (ok: bool, detail: str); the harness writes both to
results/requests.csv (columns check_ok, check_detail).

Check types (the `check` dict of a task in bench/suites/*.py):
  regex          every pattern in `regex` must match the answer; no pattern in `not_regex` may match;
                 optional `words_min`
  python_syntax  the first ```python block (or the whole answer) must compile; then as `regex`
  words          word count within [min, max]
  json           the answer (fences stripped) must parse as JSON; optional `min_items` (array length),
                 `required` keys, `equals` {key: value} (numbers compared to 0.01), `items_len` {key: n}
  tool_call      the response must contain a tool call named `name` whose JSON arguments hold `args`
  lines          at least `min` lines match `pattern`
  cjk            at least `min_ratio` of the non-space characters are CJK ideographs
  ledger         long-context aggregation: the per-warehouse totals in the answer must match `expected`
"""
import json
import re


def _strip_fences(text):
    """Content of the first ``` block; an unclosed block (truncated answer) runs to the end."""
    m = re.search(r'```(?:\w+)?[ \t]*\n(.*?)(?:```|\Z)', text, re.S)
    return m.group(1) if m else text


def _regex(text, chk):
    for p in chk.get('regex', []):
        if not re.search(p, text):
            return False, f'missing /{p}/'
    for p in chk.get('not_regex', []):
        if re.search(p, text):
            return False, f'unexpected /{p}/'
    if 'words_min' in chk and len(text.split()) < chk['words_min']:
        return False, f'only {len(text.split())} words'
    return True, 'ok'


def _json(text, chk):
    raw = _strip_fences(text).strip()
    try:
        obj = json.loads(raw)
    except Exception:
        # tolerate prose around a JSON value: take the outermost [...] or {...}
        m = re.search(r'(\[.*\]|\{.*\})', raw, re.S)
        if not m:
            return False, 'no JSON found'
        try:
            obj = json.loads(m.group(1))
        except Exception as e:
            return False, f'invalid JSON: {e}'[:120]
    if 'min_items' in chk and (not isinstance(obj, list) or len(obj) < chk['min_items']):
        return False, f'expected an array of >= {chk["min_items"]} items'
    for k in chk.get('required', []):
        if not isinstance(obj, dict) or k not in obj:
            return False, f'missing key {k}'
    for k, v in chk.get('equals', {}).items():
        try:
            if abs(float(obj[k]) - float(v)) > 0.01:
                return False, f'{k}={obj[k]} expected {v}'
        except Exception:
            return False, f'{k} not numeric'
    for k, n in chk.get('items_len', {}).items():
        if len(obj.get(k, [])) != n:
            return False, f'{k} has {len(obj.get(k, []))} items, expected {n}'
    return True, 'ok'


def run_check(chk, content, message, expected=None):
    """chk: the task's check dict; content: answer text; message: full OpenAI message dict
    (for tool calls); expected: per-request data such as the ledger totals."""
    if not chk:
        return None, ''
    t = chk['type']
    if t == 'regex':
        return _regex(content, chk)
    if t == 'python_syntax':
        code = _strip_fences(content)
        try:
            compile(code, '<answer>', 'exec')
        except SyntaxError as e:
            return False, f'syntax error line {e.lineno}'
        return _regex(content, chk)
    if t == 'words':
        n = len(content.split())
        ok = n >= chk.get('min', 0) and n <= chk.get('max', 10 ** 9)
        return ok, f'{n} words'
    if t == 'json':
        return _json(content, chk)
    if t == 'tool_call':
        calls = (message or {}).get('tool_calls') or []
        for c in calls:
            fn = c.get('function', {})
            if fn.get('name') == chk['name']:
                try:
                    args = json.loads(fn.get('arguments') or '{}')
                except Exception:
                    return False, 'tool arguments are not JSON'
                missing = [a for a in chk.get('args', []) if a not in args]
                return (not missing), ('ok' if not missing else f'missing args {missing}')
        return False, f'no {chk["name"]} tool call ({len(calls)} calls)'
    if t == 'lines':
        n = sum(1 for l in content.splitlines() if re.match(chk['pattern'], l))
        return n >= chk['min'], f'{n} matching lines'
    if t == 'cjk':
        chars = [c for c in content if not c.isspace()]
        cjk = sum(1 for c in chars if '一' <= c <= '鿿')
        r = cjk / max(1, len(chars))
        return r >= chk['min_ratio'], f'cjk ratio {r:.2f}'
    if t == 'ledger':
        exp = expected or {}
        right = 0
        for name, total in exp.items():
            if re.search(rf'{name}\W[^\n]{{0,60}}?\b{total}\b', content):
                right += 1
        return right == len(exp), f'{right}/{len(exp)} totals correct'
    return None, f'unknown check {t}'
