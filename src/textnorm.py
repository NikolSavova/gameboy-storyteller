"""Normalize TinyStories text to plain printable ASCII + newline."""
import re

_MAP = {
    '\u201c': '"', '\u201d': '"', '\u2018': "'", '\u2019': "'", '\u2013': '-', '\u2014': '-',
    '\u2026': '...', '\u00e9': 'e', '\u00e8': 'e', '\u00ea': 'e', '\u00e1': 'a', '\u00e0': 'a',
    '\u00f1': 'n', '\u00f6': 'o', '\u00fc': 'u', '\u00ef': 'i', '\u00e7': 'c', '\x92': "'",
    '\x93': '"', '\x94': '"', '\x91': "'", '\x96': '-', '\x97': '-', '\t': ' ', '\r': '',
}
_TRANS = str.maketrans(_MAP)
_BAD = re.compile(r'[^\x20-\x7e\n]')
_SPACES = re.compile(r' {2,}')
_NL = re.compile(r'\n{2,}')
_TRAIL = re.compile(r' +\n')


def normalize(story: str) -> str:
    s = story.translate(_TRANS)
    s = _BAD.sub('', s)
    s = _TRAIL.sub('\n', s)
    s = _SPACES.sub(' ', s)
    s = _NL.sub('\n', s)
    return s.strip()


def iter_stories(path, limit=None):
    """Yield normalized stories from a TinyStories txt file (separated by <|endoftext|>)."""
    buf = []
    n = 0
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            if '<|endoftext|>' in line:
                head, _, tail = line.partition('<|endoftext|>')
                buf.append(head)
                s = normalize(''.join(buf))
                if s:
                    yield s
                    n += 1
                    if limit and n >= limit:
                        return
                buf = [tail]
            else:
                buf.append(line)
    s = normalize(''.join(buf))
    if s:
        yield s
