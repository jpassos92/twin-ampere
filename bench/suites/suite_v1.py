"""
Task suite v1: the 7 tasks used for the overnight sweep (groups A to F).

Kept unchanged so groups A-F stay reproducible and comparable with each other. These tasks carry no
automatic checks; the answers are saved under results/samples/ for inspection. Suite v2
(suite_v2.py) supersedes it with 23 tasks and checks.

The extract_json and translate tasks read the llama-server --help text (bench/corpus_help.txt,
MIT licensed) as their input document.
"""

SUITE = 'v1'


def u(text):
    return [{'role': 'user', 'content': text}]


def tasks(corpus):
    doc = corpus(0, 24000)  # ~6K tokens of real CLI documentation
    return [
        dict(id='code', max_tokens=1024, think=False,
             messages=u('Write a complete, production-quality Python module implementing a thread-safe LRU cache '
                        'with per-entry TTL, type hints, docstrings, and a pytest test suite. Output only code.')),
        dict(id='prose', max_tokens=1024, think=False,
             messages=u('Write an engaging 800-word short story about a lighthouse keeper who discovers that the '
                        'light is being used to send messages to someone across the sea.')),
        dict(id='math', max_tokens=1024, think=False,
             messages=u('Solve step by step, showing all work: A tank is filled by pipe A in 6 hours and by pipe B '
                        'in 4 hours, and drained by pipe C in 12 hours. All three open at 8:00, pipe B closes at '
                        '9:30. When is the tank full? Then generalize the method and solve two more variations of '
                        'your own.')),
        dict(id='reasoning_think', max_tokens=2048, think=True,
             messages=u('Five friends (Ana, Bruno, Carla, Diego, Elisa) each own a different pet (cat, dog, fish, '
                        'parrot, rabbit) and live in houses 1-5 in a row. Ana lives next to the dog owner. The fish '
                        'lives in house 3. Bruno lives in house 1. Carla owns the parrot and lives right of Diego. '
                        'Elisa does not live at an end. The rabbit owner lives in house 5. Determine who owns which '
                        'pet and lives where, and explain.')),
        dict(id='extract_json', max_tokens=1024, think=False,
             messages=u('Below is CLI documentation. Extract every flag related to speculative decoding or KV cache '
                        'into a JSON array of objects {"flag": str, "aliases": [str], "default": str, "summary": '
                        'str}. Output only JSON.\n\n' + doc)),
        dict(id='translate', max_tokens=768, think=False,
             messages=u('Translate the following technical text into Brazilian Portuguese, preserving formatting:'
                        '\n\n' + doc[:5000])),
        dict(id='chat_short', max_tokens=200, think=False,
             messages=u('In three sentences, what is the difference between a mixture-of-experts model and a dense '
                        'model?')),
    ]
