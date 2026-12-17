"""
Image tasks for the vision projector (group K).

Every image is drawn here with matplotlib from fixed values, so the right answer is known and the
test needs no downloaded pictures. Each task returns OpenAI-style chat messages with the image as a
base64 PNG data URL, plus a check for bench/checks.py.

  shapes_text    two coloured shapes and a large label: recognise shapes, colours, read text
  bar_chart      read the tallest bar and its value from a labelled chart
  receipt_ocr    read three receipt lines and give the total
  count_dots     count scattered dots of one colour among dots of another
  table_lookup   look up one cell in a small rendered table
"""
import base64
import io
import random


def _png(draw, w=6.4, h=4.8, dpi=100):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w, h), dpi=dpi)
    draw(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def _msg(text, url):
    return [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}},
                                         {'type': 'text', 'text': text}]}]


def _shapes(fig):
    import matplotlib.patches as mp
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 7.5); ax.axis('off')
    ax.add_patch(mp.Circle((2.5, 4.5), 1.6, color='red'))
    ax.add_patch(mp.Rectangle((6, 3), 3, 3, color='blue'))
    ax.text(5, 1.0, 'TWIN 42', ha='center', va='center', fontsize=40, weight='bold')


def _bars(fig):
    ax = fig.add_subplot(111)
    names, vals = ['North', 'South', 'East', 'West'], [14, 31, 22, 9]
    b = ax.bar(names, vals, color=['#4c72b0', '#dd8452', '#55a868', '#c44e52'])
    ax.bar_label(b, fontsize=14)
    ax.set_title('Crates delivered per region', fontsize=14)


def _receipt(fig):
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    lines = ['CORNER CAFE', '', 'Espresso          3.40', 'Almond croissant  4.15', 'Orange juice      2.95',
             '------------------------', 'TOTAL            10.50']
    for i, l in enumerate(lines):
        ax.text(0.12, 0.9 - i * 0.11, l, family='monospace', fontsize=20, transform=ax.transAxes)


def _dots(fig):
    rng = random.Random(7)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 7.5); ax.axis('off')
    pts = []
    while len(pts) < 11:
        p = (rng.uniform(0.8, 9.2), rng.uniform(0.8, 6.7))
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 1.6 for q in pts):
            pts.append(p)
    for i, (x, y) in enumerate(pts):
        ax.scatter([x], [y], s=900, color='green' if i < 7 else 'orange')


def _table(fig):
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    rows = [['Amberfield', '120', '45'], ['Birchwood', '87', '63'], ['Cedar Point', '154', '38'],
            ['Driftwood', '99', '71']]
    t = ax.table(cellText=rows, colLabels=['Warehouse', 'Crates in', 'Crates out'], loc='center', cellLoc='center')
    t.set_fontsize(16); t.scale(1, 2.6)


def tasks():
    """The five image tasks. Each has id, messages, max_tokens and check (see bench/checks.py)."""
    return [
        dict(id='vision_shapes_text', max_tokens=200, messages=_msg(
            'Describe the image in one short sentence: name each shape with its colour, then give the exact text.',
            _png(_shapes)),
            check=dict(type='regex', regex=[r'(?is)red.{0,40}circle|circle.{0,40}red',
                                            r'(?is)blue.{0,40}(square|rectangle)|(square|rectangle).{0,40}blue',
                                            r'(?is)twin.{0,30}?42'])),
        dict(id='vision_bar_chart', max_tokens=120, messages=_msg(
            'Which region has the tallest bar, and what is its value? Answer as "Region = value".', _png(_bars)),
            check=dict(type='regex', regex=[r'(?i)south\W{0,5}=?\W{0,3}31'])),
        dict(id='vision_receipt_ocr', max_tokens=200, messages=_msg(
            'List the three items on this receipt with their prices, then give the total.', _png(_receipt)),
            check=dict(type='regex', regex=[r'(?i)espresso', r'(?i)croissant', r'2\.95', r'10\.50'])),
        dict(id='vision_count_dots', max_tokens=60, messages=_msg(
            'How many green dots are in the image? Answer with a number only.', _png(_dots)),
            check=dict(type='regex', regex=[r'^\W*(7|seven)\b'])),
        dict(id='vision_table_lookup', max_tokens=80, messages=_msg(
            'How many crates went out of Cedar Point? Answer with a number only.', _png(_table)),
            check=dict(type='regex', regex=[r'^\W*38\b'])),
    ]
