"""Turn ASR output and target sentences into comparable word lists."""
import re

_ONES = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN".split()
_TENS = "_ _ TWENTY THIRTY FORTY FIFTY SIXTY SEVENTY EIGHTY NINETY".split()


def number_words(n: int) -> list[str]:
    """Spell out 0..9999 the way speechocean762 targets write numbers."""
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        t, o = divmod(n, 10)
        return [_TENS[t]] + ([_ONES[o]] if o else [])
    if n < 1000:
        h, r = divmod(n, 100)
        return [_ONES[h], "HUNDRED"] + (number_words(r) if r else [])
    th, r = divmod(n, 1000)
    return number_words(th) + ["THOUSAND"] + (number_words(r) if r else [])


def normalize(text: str) -> list[str]:
    """Uppercase, drop punctuation, spell digits.

    A run of digits such as "2648" is read digit by digit when it has more
    than 4 digits or starts with 0; otherwise as a number.
    """
    text = text.upper().replace("-", " ")
    text = re.sub(r"[^A-Z0-9' ]+", " ", text)
    out = []
    for tok in text.split():
        tok = tok.strip("'")
        if not tok:
            continue
        if tok.isdigit():
            if len(tok) > 4 or tok.startswith("0"):
                out += [_ONES[int(c)] for c in tok]
            else:
                out += number_words(int(tok))
        else:
            out.append(tok)
    return out
