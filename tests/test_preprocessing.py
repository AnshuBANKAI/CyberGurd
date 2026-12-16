from cyberguard.preprocessing import normalize_text


def test_urls_mentions_and_rt_are_normalised():
    out = normalize_text("RT @bob: look http://x.co/abc #Nice")
    assert "http" not in out and "@bob" not in out and out.startswith("<user>")
    assert "nice" in out


def test_repeated_chars_collapsed():
    assert normalize_text("sooooooo bad") == "soo bad"


def test_slang_expansion_does_not_add_profanity():
    assert "idk" not in normalize_text("idk what to do")
    assert "f" not in normalize_text("wtf").replace("wtf", "")   # untouched, not expanded


def test_non_string_is_safe():
    assert normalize_text(None) == ""
    assert normalize_text(123) == ""
