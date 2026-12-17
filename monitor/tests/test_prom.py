import math

from monitor import prom

SAMPLE = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 1234
# HELP llamacpp:tokens_predicted_total Number of generation tokens processed.
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 5.678e3
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds 187.25
llamacpp:requests_deferred 3
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 100
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 40
llamacpp:prompt_cache_disk_skips_total{reason="lora",model="a \\"b\\""} 2 1700000000000
llamacpp:weird NaN
this line is garbage
llamacpp:no_value
"""


def test_parse_types_help_and_values():
    m = prom.parse(SAMPLE)
    assert m["llamacpp:prompt_tokens_total"].type == "counter"
    assert m["llamacpp:prompt_tokens_total"].help.startswith("Number of prompt")
    assert m["llamacpp:prompt_tokens_total"].value == 1234
    assert m["llamacpp:tokens_predicted_total"].value == 5678
    assert m["llamacpp:predicted_tokens_seconds"].type == "gauge"
    assert m["llamacpp:requests_deferred"].type == "untyped"
    assert math.isnan(m["llamacpp:weird"].value)
    assert "llamacpp:no_value" not in m


def test_labels_and_sum():
    m = prom.parse(SAMPLE)
    per_pos = m["llamacpp:spec_decode_num_accepted_tokens_per_pos_total"]
    assert per_pos.samples[(("position", "0"),)] == 100
    assert per_pos.value == 140  # labelled samples are summed
    skips = m["llamacpp:prompt_cache_disk_skips_total"]
    assert skips.samples[(("model", 'a "b"'), ("reason", "lora"))] == 2


def test_values_strips_prefix():
    v = prom.values(prom.parse(SAMPLE))
    assert v["requests_deferred"] == 3
    assert v["prompt_tokens_total"] == 1234
    assert "llamacpp:requests_deferred" not in v


def test_empty_and_comment_only():
    assert prom.parse("") == {}
    m = prom.parse("# HELP x a metric\n# TYPE x counter\n")
    assert m["x"].value is None
    assert prom.values(m) == {}


def test_counter_rate():
    assert prom.counter_rate(100, 400, 3.0) == 100
    assert prom.counter_rate(100, 100, 3.0) == 0
    assert prom.counter_rate(400, 100, 3.0) is None  # restart
    assert prom.counter_rate(None, 100, 3.0) is None
    assert prom.counter_rate(1, 2, 0) is None
    assert prom.counter_rate(math.nan, 2, 1) is None
