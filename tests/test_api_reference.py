"""docs/user/api.md matches the code: every public name is listed, the signatures and defaults agree with
`inspect.signature`, the Detection fields are all there, the examples run, and no public function lacks a docstring."""
import ast
import inspect
import re
from pathlib import Path

import saddletag as st
from saddletag import gen, layout, lens

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "user" / "api.md"
TUNING = ROOT / "docs" / "user" / "tuning.md"

# Public-looking names that are deliberately not in the page. Each needs a reason; the page lists them in its last section.
EXCLUDED = {
    "saddletag.build_dictionary": "builds CODES at import time; CODES is the result",
    "saddletag.gen.Sheet": "the return value of gen.sheet_layout; its attributes are described there",
    "saddletag.gen.text_width": "internal helper of the PDF writer",
    "saddletag.gen.parse_ids": "internal helper of the command line",
    "saddletag.gen.label": "internal helper of the sheet",
    "saddletag.gen.sheet_ops": "internal helper of sheet_pdf and render_sheet",
    "saddletag.gen.main": "the command line; documented as a command",
    "saddletag.lens.check": "internal validation used by detect",
    "saddletag.lens.view": "internal part of the second look through a lens",
    "saddletag.lens.to_image": "internal part of the second look through a lens",
    "saddletag.lens.render_view": "internal part of the second look through a lens",
    "saddletag.lens.relook": "internal part of the second look through a lens",
}


# ------------------------------------------------------------------ the page
def _lines():
    return PAGE.read_text(encoding="utf-8").split("\n")


def _blocks():
    """[(lang, code)] of every fenced block, in order."""
    out, cur, lang = [], None, None
    for ln in _lines():
        if ln.strip().startswith("```"):
            if cur is None:
                cur, lang = [], ln.strip()[3:].strip()
            else:
                out.append((lang, "\n".join(cur)))
                cur = None
        elif cur is not None:
            cur.append(ln)
    return out


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _signature(code):
    """(dotted name, [(param, default or _REQ)]) when the block is one call written as a signature, else None."""
    try:
        node = ast.parse(code.strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call) or _dotted(node.func) is None:
        return None
    if not all(isinstance(a, ast.Name) for a in node.args):
        return None
    if not all(k.arg is not None and isinstance(k.value, (ast.Constant, ast.UnaryOp)) for k in node.keywords):
        return None
    params = [(a.id, _REQ) for a in node.args] + [(k.arg, ast.literal_eval(k.value)) for k in node.keywords]
    return _dotted(node.func), params


_REQ = object()


def _resolve(dotted):
    parts = dotted.split(".")
    base = st
    if parts[0] == "st":
        parts = parts[1:]
    elif parts[0] == "gen":
        base, parts = gen, parts[1:]
    obj = base
    for p in parts:
        obj = getattr(obj, p)
    return obj


def _key(obj):
    return f"{obj.__module__}.{obj.__qualname__}"


def _tables():
    """[(header cells, [row cells], preceding signature blocks)]; a heading resets the pending signatures."""
    out, pending = [], []
    lines, i, in_code, code = _lines(), 0, False, []
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            if not in_code:
                in_code, code = True, []
            else:
                in_code = False
                sig = _signature("\n".join(code))
                if sig:
                    pending.append(sig)
            i += 1
            continue
        if in_code:
            code.append(ln)
            i += 1
            continue
        if ln.startswith("#"):
            pending = []
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(_cells(lines[i]))
                i += 1
            out.append((rows[0], rows[2:], pending, len(rows[0])))
            pending = []
            continue
        i += 1
    return out


def _cells(line):
    return [c.strip() for c in line.strip()[1:-1].split("|")]


def _documented():
    """{key: (object, params)} for every signature block of the page."""
    out = {}
    for lang, code in _blocks():
        sig = _signature(code) if lang == "python" else None
        if sig:
            obj = _resolve(sig[0])
            assert _key(obj) not in out, f"{sig[0]} is written twice"
            out[_key(obj)] = (obj, sig[1], sig[0])
    return out


# ------------------------------------------------------------------ the code
def _public_callables():
    """{key: object}: the public functions, classes and methods that a user can call."""
    found = {}

    def add_class(cls):
        found[_key(cls)] = cls
        for name, f in vars(cls).items():
            if name.startswith("_"):
                continue
            if isinstance(f, classmethod):
                f = f.__func__
            if inspect.isfunction(f):
                found[_key(f)] = f

    for mod in (st, lens, gen, layout):
        for name, o in vars(mod).items():
            if name.startswith("_") or getattr(o, "__module__", None) != mod.__name__:
                continue
            if inspect.isfunction(o):
                found[_key(o)] = o
            elif inspect.isclass(o):
                add_class(o)
    return found


def _params(obj):
    sig = inspect.signature(obj)
    return [p for n, p in sig.parameters.items() if n != "self" and not n.startswith("_")]


# ------------------------------------------------------------------ (a) every public name is listed
def test_every_public_name_is_listed():
    documented = _documented()
    for key in EXCLUDED:
        assert key not in documented, f"{key} is excluded but also documented"
    missing = []
    for key, obj in _public_callables().items():
        if key in EXCLUDED or obj in (st.Detection, st.LayoutPose):      # listed by their fields, see the tests of the fields
            continue
        if key not in documented:
            missing.append(key)
    assert not missing, f"public names missing from docs/user/api.md (add them, or list them in EXCLUDED with a reason): {missing}"
    stale = [k for k in EXCLUDED if k not in _public_callables()]
    assert not stale, f"EXCLUDED names that no longer exist: {stale}"


def test_every_documented_name_exists():
    # _documented() resolves each signature block with getattr, so a renamed function fails here
    assert len(_documented()) >= 20


def test_constants_of_the_usage_page_are_listed():
    text = PAGE.read_text(encoding="utf-8")
    tuning = TUNING.read_text(encoding="utf-8").split("## 調整用の定数")[1].split("\n## ")[0]
    names = set(re.findall(r"`st\.([A-Za-z_][A-Za-z_0-9.]*)`", tuning))
    names |= {"CODES", "M", "N", "NBITS", "WORK_MIN", "WORK_MAX", "CURVED"}
    assert len(names) > 30
    missing = [n for n in sorted(names) if f"`st.{n}`" not in text]
    assert not missing, f"constants missing from docs/user/api.md: {missing}"


# ------------------------------------------------------------------ (b) signatures and tables
def test_signature_blocks_match_inspect():
    for key, (obj, params, dotted) in _documented().items():
        want = _params(obj)
        assert [n for n, _ in params] == [p.name for p in want], f"{dotted}: names or order differ from the code"
        for (n, shown), p in zip(params, want):
            if p.default is inspect.Parameter.empty:
                assert shown is _REQ, f"{dotted}: {n} is required in the code but has a default on the page"
            else:
                assert shown is not _REQ, f"{dotted}: {n} has the default {p.default!r} in the code, none on the page"
                assert shown == p.default and type(shown) is type(p.default), \
                    f"{dotted}: default of {n} is {shown!r} on the page, {p.default!r} in the code"


def test_argument_tables_match_inspect():
    checked = 0
    for header, rows, pending, _ in _tables():
        if header != ["引数", "型", "既定", "意味"]:
            continue
        assert pending, "an argument table with no signature block before it"
        for dotted, params in pending:
            want = _params(_resolve(dotted))
            names = [r[0].strip("`") for r in rows]
            assert names == [p.name for p in want], f"{dotted}: the table lists {names}"
            for r, p in zip(rows, want):
                cell = r[2]
                if p.default is inspect.Parameter.empty:
                    assert cell == "必須", f"{dotted}: {p.name} is required, the table says {cell!r}"
                else:
                    assert cell.startswith("`") and cell.endswith("`"), f"{dotted}: {p.name} default must be in backticks"
                    shown = ast.literal_eval(cell.strip("`"))
                    assert shown == p.default and type(shown) is type(p.default), \
                        f"{dotted}: default of {p.name} is {cell} in the table, {p.default!r} in the code"
            checked += 1
    assert checked >= 20


def test_tables_have_the_same_number_of_cells_in_every_row():
    lines = _lines()
    in_code, header_n = False, None
    for i, ln in enumerate(lines, 1):
        if ln.strip().startswith("```"):
            in_code = not in_code
        if in_code:
            continue
        if ln.startswith("|"):
            n = len(_cells(ln))
            if header_n is None:
                header_n = n
            assert n == header_n, f"line {i}: {n} cells, the header has {header_n} (a '|' inside a cell?)"
        else:
            header_n = None


def test_constant_defaults_match_the_code():
    n = 0
    for header, rows, _, _ in _tables():
        if header[:2] != ["名前", "既定"]:
            continue
        for r in rows:
            m = re.fullmatch(r"`st\.([A-Za-z_.0-9]+)`", r[0])
            if not m or not (r[1].startswith("`") and r[1].endswith("`")):
                continue
            try:
                shown = ast.literal_eval(r[1].strip("`"))
            except (ValueError, SyntaxError):
                continue
            actual = _resolve("st." + m.group(1))
            assert actual == shown, f"{m.group(1)}: {shown!r} on the page, {actual!r} in the code"
            n += 1
    assert n > 30


# ------------------------------------------------------------------ (c) Detection fields
def test_detection_fields_are_listed():
    text = PAGE.read_text(encoding="utf-8")
    assert "## st.Detection" in text
    fields = [f for f in st.Detection.__slots__ if not f.startswith("_")]
    assert fields
    listed = []
    for header, rows, _, _ in _tables():
        if header[0] == "フィールド":
            listed += [r[0].strip("`") for r in rows]
    missing = [f for f in fields if f not in listed]
    assert not missing, f"Detection fields missing from docs/user/api.md: {missing}"
    assert sorted(listed) == sorted(fields), "the page lists fields that Detection does not have"


def test_layout_pose_attributes_are_listed():
    attrs = list(st.LayoutPose.__slots__)
    assert attrs
    listed = []
    for header, rows, _, _ in _tables():
        if header[0] == "属性" and "`rms`" in [r[0] for r in rows]:
            listed += [r[0].strip("`") for r in rows]
    assert sorted(listed) == sorted(attrs), f"LayoutPose has {attrs}, the page lists {listed}"


def test_layout_public_names():
    """The class has the one public attribute `ids` besides `grid` and `pose` (it is documented in the page)."""
    public = sorted(n for n in dir(st.Layout) if not n.startswith("_"))
    assert public == ["grid", "ids", "pose"]
    assert "属性: `ids`" in PAGE.read_text(encoding="utf-8")


# ------------------------------------------------------------------ (d) the examples run
def test_examples_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ns = {}
    n = 0
    try:
        for lang, code in _blocks():
            if lang != "python" or _signature(code):
                continue
            exec(compile(code, "api.md", "exec"), ns)
            n += 1
    finally:
        st.set_gamma(None)
    assert n >= 20
    assert [d.id for d in ns["dets"]] == [3]
    assert (tmp_path / "tag3.png").exists()


# ------------------------------------------------------------------ (e) no empty docstring
def test_public_functions_have_docstrings():
    bad = []
    for key, obj in _public_callables().items():
        if key in EXCLUDED:
            continue
        if not (inspect.getdoc(obj) or "").strip():
            bad.append(key)
    assert not bad, f"public names without a docstring: {bad}"


def test_excluded_names_have_a_reason():
    assert all(len(r) > 10 for r in EXCLUDED.values())


def test_page_mentions_the_excluded_names():
    text = PAGE.read_text(encoding="utf-8").split("## 対象外")[1]
    for key in EXCLUDED:
        name = key.split(".")[-1]
        assert f"`{name}`" in text, f"{name} is excluded in the test but not named in the last section of the page"
