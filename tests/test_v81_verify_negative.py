"""Garden v8.1 negative verification (sentinel.garden.v81.verify_negative): accepted only when the safeguard
governs the exact value the sink receives. The adversarial cases are superficially plausible safeguards that a
pattern matcher would accept."""
import textwrap

import pytest

from sentinel.garden.v81.verify_negative import verify_inline_text, verify_python


def _v(src, sink, sink_line, guard, guard_line):
    return verify_python(textwrap.dedent(src), sink, sink_line, guard, guard_line)


ACCEPTED = [
    ("""
def read(base, name):
    path = os.path.realpath(os.path.join(base, name))
    if not path.startswith(base + os.sep):
        raise ValueError("outside")
    return open(path)
""", "open", 6, "startswith", 4, "exit"),
    ("""
def show(text):
    safe = html.escape(text)
    return render(safe)
""", "render", 4, "escape", 3, "assigned"),
    ("""
def serve(root, name):
    return send_file(safe_join(root, name))
""", "send_file", 3, "safe_join", 3, "inline"),
    ("""
def go(request, target):
    if is_safe_url(target, allowed_hosts={request.host}):
        return redirect(target)
    return redirect("/")
""", "redirect", 4, "is_safe_url", 3, "nested"),
]


@pytest.mark.parametrize("src, sink, sl, guard, gl, relation", ACCEPTED)
def test_genuine_protection_is_accepted(src, sink, sl, guard, gl, relation):
    r = _v(src, sink, sl, guard, gl)
    assert r == {"verified": True, "relation": relation}


REJECTED = [
    ("result discarded", """
def read(p):
    os.path.realpath(p)
    return open(p)
""", "open", 4, "realpath", 3, "no_governing_safeguard"),
    ("checks one value, uses another", """
def read(a, b):
    if not is_safe(a):
        raise ValueError()
    return open(b)
""", "open", 5, "is_safe", 3, "no_governing_safeguard"),
    ("rebound after the check", """
def read(base, p):
    p = os.path.realpath(p)
    if not p.startswith(base):
        raise ValueError()
    p = p + "/../etc"
    return open(p)
""", "open", 7, "startswith", 4, "protected_value_rebound_before_sink"),
    ("failure branch does not terminate", """
def read(p):
    if not is_safe(p):
        log("unsafe")
    return open(p)
""", "open", 5, "is_safe", 3, "no_governing_safeguard"),
    ("prefix check without normalization", """
def read(base, p):
    if not p.startswith(base):
        raise ValueError()
    return open(p)
""", "open", 5, "startswith", 3, "containment_without_normalization"),
    ("prefix check against a literal", """
def read(p):
    p = os.path.realpath(p)
    if not p.startswith("/srv"):
        raise ValueError()
    return open(p)
""", "open", 6, "startswith", 4, "containment_against_a_literal"),
    ("escaped copy, raw value used", """
def show(x):
    s = html.escape(x)
    return render(x)
""", "render", 4, "escape", 3, "no_governing_safeguard"),
    ("sink in the else branch", """
def go(t):
    if is_safe_url(t):
        return redirect("/home")
    else:
        return redirect(t)
""", "redirect", 6, "is_safe_url", 3, "no_governing_safeguard"),
    ("boolean check used as the value", """
def read(base, p):
    return open(is_relative_to(p, base))
""", "open", 3, "is_relative_to", 3, "boolean_check_used_as_value"),
    ("rebound in a loop", """
def read(base, paths):
    p = safe_join(base, paths[0])
    for p in paths:
        pass
    return open(p)
""", "open", 6, "safe_join", 3, "protected_value_rebound_before_sink"),
    ("sink argument is a derived expression", """
def read(base, p):
    p = safe_join(base, p)
    return open(p + ".bak")
""", "open", 4, "safe_join", 3, "sink_argument_is_not_the_protected_value"),
    ("sink inside a nested function", """
def outer(p):
    p = safe_join("/srv", p)
    def inner(q):
        return open(q)
    return inner(p)
""", "open", 5, "safe_join", 3, "sink_in_nested_function"),
]


@pytest.mark.parametrize("label, src, sink, sl, guard, gl, reason", REJECTED, ids=[r[0] for r in REJECTED])
def test_misleading_safeguards_are_rejected(label, src, sink, sl, guard, gl, reason):
    r = _v(src, sink, sl, guard, gl)
    assert r["verified"] is False and r["reason"] == reason


def test_unparsable_and_missing_sink_are_rejected():
    assert _v("def f(:\n", "open", 1, "x", 1)["reason"] == "unparsable"
    assert _v("def f(p):\n    return p\n", "open", 2, "x", 2)["reason"] == "sink_not_found"


@pytest.mark.parametrize("arguments, guard, ok", [
    ("(util.EscapeHTML(line.Value(source)))", "EscapeHTML", True),
    ("(w, html.EscapeString(data))", "EscapeString", True),
    ("(fmt.Sprintf(\"%s\", html.EscapeString(x)) + raw)", "EscapeString", False),  # escaped, then concatenated raw
    ("(path)", "Clean", False),
    ("(filepath.Clean(path))", "Clean", True),
])
def test_go_and_javascript_accept_only_a_whole_wrapped_argument(arguments, guard, ok):
    assert verify_inline_text(arguments, guard)["verified"] is ok
