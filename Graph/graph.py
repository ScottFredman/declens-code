#!/home/host/Script/GNN/Graph/.venv/bin/python
import argparse
import bisect
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import tree_sitter_c as tsc
import tree_sitter_cpp as tscpp
from tree_sitter import Language, Parser

LANGS = {"c": Language(tsc.language()), "cpp": Language(tscpp.language())}
DECLARATOR_TYPES = {"identifier", "init_declarator", "pointer_declarator", "array_declarator",
                    "function_declarator", "abstract_function_declarator", "parenthesized_declarator",
                    "attributed_declarator", "reference_declarator"}
LVALUE_TYPES = {"identifier", "field_expression", "subscript_expression", "parenthesized_expression"}
LITERAL_TYPES = {"number_literal", "string_literal", "char_literal", "concatenated_string", "true", "false",
                 "null", "nullptr", "this", "raw_string_literal", "system_lib_string", "comment",
                 "type_descriptor", "sizeof_expression", "alignof_expression", "offsetof_expression",
                 "primitive_type", "type_identifier", "field_identifier", "statement_identifier",
                 "namespace_identifier", "qualified_identifier", "user_defined_literal", "template_function",
                 "field_designator", "sized_type_specifier"}
NOP_TYPES = {"comment", "type_definition", "struct_specifier", "union_specifier", "enum_specifier",
             "class_specifier", "using_declaration", "alias_declaration",
             "static_assert_declaration", "namespace_alias_definition", "preproc_include", "preproc_def",
             "preproc_function_def", "preproc_call", "template_declaration"}
NORETURN = {"exit", "_exit", "_Exit", "abort", "quick_exit"}
NOT_VARIABLES = {"true", "false", "NULL", "nullptr", "this", "__func__", "__FUNCTION__"}
ALLOC_RE = re.compile(r"(?:^|_)(?:alloc|[mcz]alloc|realloc|k[mcz]?alloc|krealloc|v[mz]alloc|x[mcz]alloc|"
                      r"xrealloc|alloca|x?strn?dup|k?memdup|aligned_alloc)(?:_\w+)?$")
CONST_RE = re.compile(r"[A-Z_][A-Z0-9_]+")


AUDIT = []
STRICT = True
SOFT = set()


class Fail(Exception):
    pass


def txt(n):
    return n.text.decode("utf8", errors="replace")


def count_errors(tree):
    count, stack = 0, [tree.root_node]
    while stack:
        x = stack.pop()
        if x.type == "ERROR" or x.is_missing:
            count += 1
        stack.extend(x.children)
    return count


def parse(source):
    trees = {lang: Parser(LANGS[lang]).parse(source) for lang in LANGS}
    lang = "cpp" if count_errors(trees["cpp"]) < count_errors(trees["c"]) else "c"
    return lang, trees[lang]


def find_functions(n, out):
    if n.type == "function_definition":
        out.append(n)
        return
    for c in n.children:
        find_functions(c, out)


MEMBER_ARGS = {"container_of": (1, 2), "offsetof": (0, 1), "list_entry": (1, 2), "list_first_entry": (1, 2),
               "list_last_entry": (1, 2), "list_next_entry": (1, 2), "list_prev_entry": (1, 2),
               "hlist_entry": (1, 2), "rb_entry": (1, 2), "container_of_const": (1, 2)}
SPEC_PARENTS = {"attribute_declaration", "attribute", "attribute_specifier", "trailing_return_type",
                "lambda_specifier", "virtual_specifier", "noexcept", "type_qualifier", "type_descriptor"}
STRUCTURAL = {"{", "}", "(", ")", ";", ",", "else", "do", "try", "for", "[", "]", "namespace"}
ATOMIC = {"string_literal", "char_literal", "raw_string_literal", "number_literal", "system_lib_string",
          "concatenated_string", "user_defined_literal", "comment"}
PREFIX_PARENTS = {"unary_expression", "pointer_expression", "update_expression", "sizeof_expression",
                  "alignof_expression", "delete_expression", "co_await_expression", "new_expression"}
CALL_LIKE = {"argument_list", "parameter_list", "preproc_params", "subscript_expression", "array_declarator",
             "subscript_argument_list"}
TEMPLATE_LISTS = {"template_argument_list", "template_parameter_list"}
POINTER_DECL = {"pointer_declarator", "abstract_pointer_declarator", "reference_declarator",
                "abstract_reference_declarator"}


def collect_tokens(n, out, bad):
    if n.type == "ERROR" or n.is_missing:
        bad.append(n)
        return
    if n.child_count == 0 or n.type in ATOMIC:
        p = n.parent
        first = p is not None and p.children[0].id == n.id
        out.append({"start": n.start_byte, "end": n.end_byte, "text": txt(n), "type": n.type,
                    "ptype": p.type if p is not None else "", "first": first})
        return
    for c in n.children:
        collect_tokens(c, out, bad)


def need_space(p, c):
    pt, ct = p["text"], c["text"]
    if p["type"] == "comment" or c["type"] == "comment":
        return True
    if pt in ("(", "[") or ct in (")", "]", ",", ";"):
        return False
    if ct == "." and c["ptype"] == "field_designator":
        return True
    if pt in (".", "->", "::", ".*", "->*") or ct in (".", "->", "::", ".*", "->*"):
        return False
    if ct in ("++", "--") and c["ptype"] == "update_expression" and not c["first"]:
        return False
    if p["first"] and p["ptype"] in PREFIX_PARENTS and p["type"] not in ("sizeof", "alignof", "delete", "new"):
        return False
    if pt in ("sizeof", "alignof", "_Alignof", "offsetof", "typeof", "__typeof__", "__typeof", "decltype", "_Generic") and ct == "(":
        return False
    if pt == ")" and p["ptype"] == "cast_expression":
        return False
    if p["type"] == "&" and p["ptype"] == "lambda_capture_specifier" and ct != ",":
        return False
    if ct == "(" and pt in ("if", "while", "for", "switch", "catch", "return", "else"):
        return True
    if ct == "[" and pt in ("delete",):
        return False
    if ct == "(" and c["ptype"] in CALL_LIKE | {"parenthesized_declarator"} and p["type"] not in ("*", "&", "&&"):
        return c["ptype"] == "parenthesized_declarator" and p["type"] in ("primitive_type", "type_identifier")
    if ct == "[" and c["ptype"] in CALL_LIKE | {"abstract_array_declarator", "new_declarator"}:
        return False
    if c["ptype"] in POINTER_DECL and ct in ("*", "&", "&&"):
        return p["ptype"] not in POINTER_DECL or p["type"] not in ("*", "&", "&&")
    if p["ptype"] in POINTER_DECL and pt in ("*", "&", "&&"):
        return False
    if (ct in ("<", ">") and c["ptype"] in TEMPLATE_LISTS) or (pt == "<" and p["ptype"] in TEMPLATE_LISTS):
        return False
    if ct == ":" and c["ptype"] in ("case_statement", "labeled_statement", "access_specifier", "field_declaration", "generic_expression"):
        return False
    return True


def render_tokens(toks):
    out = []
    for i, t in enumerate(toks):
        if i and need_space(toks[i - 1], t):
            out.append(" ")
        out.append(t["text"])
    return "".join(out)


def find_comments(n, out):
    if n.type == "comment":
        out.append(n)
        return
    for c in n.children:
        find_comments(c, out)


def declarator_info(d):
    kind, sizes, proto, ref = "value", [], False, False
    while d is not None and d.type != "identifier":
        t = d.type
        if t == "pointer_declarator":
            kind = "pointer"
        elif t == "array_declarator":
            kind = "array"
            size = d.child_by_field_name("size")
            if size is not None:
                sizes.append(size)
        elif t in ("function_declarator", "abstract_function_declarator"):
            inner = d.child_by_field_name("declarator")
            proto = inner is not None and inner.type == "identifier"
            kind = "pointer"
        elif t == "reference_declarator":
            ref = True
        nxt = d.child_by_field_name("declarator")
        if nxt is None:
            nxt = next((c for c in d.named_children if c.type in DECLARATOR_TYPES), None)
        d = nxt
    if d is not None and d.is_missing:
        d = None
    return d, kind, sizes, proto, ref


class Capture:
    def __init__(self, text):
        self.default, self.items = None, {}
        for t in [x.strip() for x in text.strip()[1:-1].split(",") if x.strip()]:
            if t in ("&", "="):
                self.default = t
            elif t.startswith("&"):
                self.items[t[1:].strip()] = "ref"
            else:
                self.items[t.split("=")[0].strip()] = "val"

    def by_value(self, name):
        m = self.items.get(name)
        if m:
            return m == "val"
        return self.default == "="


class Scope(dict):
    def __init__(self, lam=None):
        super().__init__()
        self.lam = lam


class Place:
    def __init__(self, name, kind, origin, vid=None, text=None, line=None, sortkey=None, ref=False):
        self.name, self.kind, self.origin = name, kind, origin
        self.vid, self.text, self.line, self.sortkey, self.ref = vid, text, line, sortkey, ref
        self.pointee = None
        self.unknown = False


class Region:
    def __init__(self, creator=None):
        self.creator, self.succ, self.nodes = creator, {}, []
        self.exit = None
        self.labels, self.gotos = {}, []


class Builder:
    def __init__(self, source, lang, fn, ext_decls):
        self.src, self.lang, self.fn, self.ext_decls = source, lang, fn, ext_decls
        self.line_starts = [0] + [i + 1 for i, b in enumerate(source) if b == 10]
        self.comments = []
        find_comments(fn, self.comments)
        self.comments.sort(key=lambda c: c.start_byte)
        self.type_ids = set()
        self.tokens, self.bad = [], []
        collect_tokens(fn, self.tokens, self.bad)
        self.tokens.sort(key=lambda t: t["start"])
        self.verts, self.regions = [], []
        self.region = None
        self.scopes = []
        self.cur = None
        self.pre = []
        self.ro = 0
        self.constraints, self.pending, self.edges = [], [], {}
        self.ext, self.allocs = {}, {}
        self.counter = 0
        self.loops, self.tries = [], []
        self.ctrl_may = set()
        self.ctrl = {}

    def nextseq(self):
        self.counter += 1
        return self.counter

    def clean(self, start, end, holes=()):
        cuts = [(c.start_byte, c.end_byte) for c in self.comments if c.start_byte >= start and c.end_byte <= end]
        cuts += [h for h in holes if h[0] >= start and h[1] <= end]
        out, pos = [], start
        for a, b in sorted(cuts):
            if a >= pos:
                out.append(self.src[pos:a])
                pos = b
        out.append(self.src[pos:end])
        raw = " ".join(b" ".join(out).decode("utf8", errors="replace").split())
        if any(b.start_byte < end and b.end_byte > start for b in self.bad):
            return raw
        keep = [t for t in self.tokens if t["start"] >= start and t["end"] <= end and t["type"] != "comment"
                and not any(a <= t["start"] and t["end"] <= b for a, b in cuts)]
        return render_tokens(keep) if keep else raw

    def line_of(self, byte):
        return bisect.bisect_right(self.line_starts, byte)

    def vertex(self, kind, span, text=None, scored=True):
        idx = len(self.verts)
        self.verts.append({"idx": idx, "kind": kind, "span": span, "holes": [], "text": text, "scored": scored,
                           "occ": {}, "call": False, "catch": False, "loop": False, "head_kind": None, "sortkey": None})
        if self.region is not None and kind != "param":
            self.region.nodes.append(idx)
            self.region.succ[idx] = []
        self.cur = idx
        return idx

    def pseudo(self):
        saved = self.cur
        idx = self.vertex("pseudo", None)
        self.cur = saved
        return idx

    def nop(self):
        n = self.pseudo()
        return (n, [(n, "")])

    def link(self, exits, target):
        for src, label in exits:
            self.region.succ[src].append((target, label))

    def seq(self, frags):
        if not frags:
            return self.nop()
        for a, b in zip(frags, frags[1:]):
            self.link(a[1], b[0])
        return (frags[0][0], frags[-1][1])

    def single(self, v):
        pre, self.pre = self.pre, []
        if pre:
            return self.seq(pre + [(v, [(v, "")])])
        return (v, [(v, "")])

    def mark_call(self):
        self.verts[self.cur]["call"] = True
        for t in self.tries:
            t.add(self.cur)

    def lookup_quiet(self, name):
        for sc in reversed(self.scopes):
            if name in sc:
                return sc[name]
        return self.ext.get(name)

    def lookup(self, name):
        crossed = []
        for sc in reversed(self.scopes):
            if name in sc:
                return sc[name], crossed
            if sc.lam is not None:
                crossed.append(sc.lam)
        return self.external_place(name), []

    def external_place(self, name):
        if name in NOT_VARIABLES or CONST_RE.fullmatch(name):
            return None
        p = self.ext.get(name)
        if p is not None:
            return p
        info = self.ext_decls.get(name)
        kind, text = (info if info else ("value", name))
        p = Place(name, kind, "external", text=text,
                  sortkey=(-1, 0, self.nextseq()))
        p.unknown = info is None
        self.ext[name] = p
        if kind == "pointer":
            self.give_pointee(p)
        return p

    def give_pointee(self, place):
        if place.pointee is None:
            q = Place("*" + place.name, "value", "external", text="*" + place.name, sortkey=(-1, 0, self.nextseq()))
            place.pointee = q
            self.constraints.append(([("place", place, None)], [("addr", q)]))

    def maybe_pointee(self, e):
        while e.type == "parenthesized_expression" and e.named_children:
            e = e.named_children[0]
        if e.type == "identifier":
            p = self.lookup_quiet(txt(e))
            if p is not None and p.origin == "external" and p.unknown:
                self.give_pointee(p)

    def alloc_place(self, n):
        key = (n.start_byte, n.end_byte)
        p = self.allocs.get(key)
        if p is not None:
            return p
        parent = n.parent
        while parent is not None and parent.type in ("cast_expression", "parenthesized_expression"):
            parent = parent.parent
        name = None
        if parent is not None and parent.type == "assignment_expression":
            name = " ".join(txt(parent.child_by_field_name("left")).split())
        elif parent is not None and parent.type == "init_declarator":
            ident = declarator_info(parent.child_by_field_name("declarator"))[0]
            name = txt(ident) if ident is not None else None
        line = self.line_of(n.start_byte)
        name = "*" + name if name else f"alloc@{line}"
        start = self.verts[self.cur]["span"][0] if self.verts[self.cur]["span"] else n.start_byte
        p = Place(name, "value", "alloc", text=self.clean(n.start_byte, n.end_byte), line=line,
                  sortkey=(start, 1, self.nextseq()))
        self.allocs[key] = p
        return p

    def occurrence(self, place, acc, node):
        occ = self.verts[self.cur]["occ"]
        accs = {"read", "write"} if acc == "both" else {acc}
        o = occ.get(place)
        if o is None:
            occ[place] = {"pos": node.start_byte, "acc": set(accs)}
        else:
            o["pos"] = min(o["pos"], node.start_byte)
            o["acc"] |= accs

    def add_edge(self, etype, src, dst, name, key, cert):
        k = (etype, src, dst, name, key)
        if k not in self.edges or cert == "must":
            self.edges[k] = cert

    def direct(self, p, acc, node, crossed=()):
        if self.ro:
            acc = "read"
        cert = "may" if crossed else "must"
        if crossed and any(c.by_value(p.name) for c in crossed):
            acc = "read"
        self.occurrence(p, acc, node)
        if acc in ("read", "both"):
            self.add_edge("read", p, self.cur, p.name, p, cert)
        if acc in ("write", "both"):
            self.add_edge("write", self.cur, p, p.name, p, cert)
        if p.ref and not self.ro:
            self.pending.append((("vals", [("load", [("place", p, p)])]), self.cur, acc, p, "may"))

    def pend(self, what, acc, key, cert="may"):
        if self.ro:
            acc = "read"
        self.pending.append((what, self.cur, acc, key, cert))

    def assign(self, comps, terms):
        if not self.ro and terms:
            self.constraints.append((comps, terms))

    def root_place(self, e):
        stack = [e]
        while stack:
            x = stack.pop()
            if x.type == "identifier":
                p = self.lookup_quiet(txt(x))
                if p is not None:
                    return p
                continue
            if x.type == "field_expression":
                stack.append(x.child_by_field_name("argument"))
                continue
            if x.type in LITERAL_TYPES:
                continue
            stack.extend(reversed(x.named_children))
        return None

    def lval(self, e, acc, via=True):
        t = e.type
        if t == "identifier":
            p, crossed = self.lookup(txt(e))
            if p is None:
                return []
            self.direct(p, acc, e, crossed)
            return [("place", p, p)]
        if t == "parenthesized_expression" and e.named_children:
            return self.lval(e.named_children[0], acc, via)
        if t == "conditional_expression":
            self.rval(e.child_by_field_name("condition"))
            before = set(self.edges)
            comps = []
            for br in (e.child_by_field_name("consequence"), e.child_by_field_name("alternative")):
                if br is not None:
                    comps += self.lval(br, acc, via)
            for k in set(self.edges) - before:
                self.edges[k] = "may"
            return comps
        if t == "field_expression":
            arg = e.child_by_field_name("argument")
            if any(c.type == "->" for c in e.children):
                terms = self.rval(arg)
                key = self.root_place(arg)
                self.maybe_pointee(arg)
                comps = [("via", terms, key)]
                if via:
                    self.pend(("locs", comps), acc, key)
                return comps
            return self.lval(arg, acc, via)
        if t == "subscript_expression":
            base = e.named_children[0]
            for i in e.named_children[1:]:
                self.rval(i)
            b = base
            while b.type == "parenthesized_expression" and b.named_children:
                b = b.named_children[0]
            if b.type == "identifier":
                p, crossed = self.lookup(txt(b))
                if p is None:
                    return []
                if p.kind == "pointer" or (p.origin == "external" and p.unknown):
                    terms = self.rval(base)
                    self.maybe_pointee(base)
                    comps = [("via", terms, p)]
                    if via:
                        self.pend(("locs", comps), acc, p)
                    return comps
                return self.lval(base, acc, via)
            obj = self.lval(base, acc, via)
            key = self.root_place(base)
            extra = [("via", [("load", obj)], key)]
            if via:
                self.pend(("locs", extra), acc, key)
            return obj + extra
        if t == "pointer_expression" and e.children[0].type == "*":
            arg = e.child_by_field_name("argument")
            terms = self.rval(arg)
            key = self.root_place(arg)
            self.maybe_pointee(arg)
            comps = [("via", terms, key)]
            if via:
                self.pend(("locs", comps), acc, key)
            return comps
        self.rval(e)
        return []

    def rval(self, n):
        if n is None:
            return []
        t = n.type
        if t == "identifier":
            p, crossed = self.lookup(txt(n))
            if p is None:
                return []
            self.direct(p, "read", n, crossed)
            if p.kind == "array":
                return [("addr", p)]
            return [("load", [("place", p, p)])]
        if t in LITERAL_TYPES:
            return []
        if t == "parenthesized_expression":
            inner = [c for c in n.named_children if c.type != "comment"]
            if inner and inner[0].type == "compound_statement":
                return self.stmt_expr(inner[0])
            return self.rval(inner[0]) if inner else []
        if t == "cast_expression":
            return self.rval(n.child_by_field_name("value"))
        if t == "unary_expression":
            self.rval(n.child_by_field_name("argument"))
            return []
        if t == "binary_expression":
            left = self.rval(n.child_by_field_name("left"))
            right = self.rval(n.child_by_field_name("right"))
            return left + right if txt(n.child_by_field_name("operator")) in ("+", "-") else []
        if t == "conditional_expression":
            self.rval(n.child_by_field_name("condition"))
            return self.rval(n.child_by_field_name("consequence")) + self.rval(n.child_by_field_name("alternative"))
        if t == "comma_expression":
            self.rval(n.child_by_field_name("left"))
            return self.rval(n.child_by_field_name("right"))
        if t == "assignment_expression":
            left = n.child_by_field_name("left")
            right = n.child_by_field_name("right")
            if txt(n.child_by_field_name("operator")) == "=":
                terms = self.rval(right)
                comps = self.lval(left, "write")
                self.assign(comps, terms)
                return terms
            comps = self.lval(left, "both")
            self.rval(right)
            return [("load", comps)]
        if t == "update_expression":
            return [("load", self.lval(n.child_by_field_name("argument"), "both"))]
        if t in ("field_expression", "subscript_expression"):
            return [("load", self.lval(n, "read"))]
        if t == "pointer_expression":
            if n.children[0].type == "&":
                return [("locs", self.lval(n.child_by_field_name("argument"), "read", False))]
            return [("load", self.lval(n, "read"))]
        if t == "call_expression":
            return self.call(n)
        if t == "new_expression":
            for c in n.named_children:
                self.rval(c)
            if self.ro:
                return []
            self.mark_call()
            return [("addr", self.alloc_place(n))]
        if t == "delete_expression":
            self.mark_call()
            for c in n.named_children:
                terms = self.rval(c)
                self.pend(("vals", terms), "both", self.root_place(c))
            return []
        if t == "lambda_expression":
            return self.lambda_(n)
        if t == "condition_clause":
            out = []
            for c in n.named_children:
                if c.type == "declaration":
                    value = c.child_by_field_name("value")
                    for d in c.children_by_field_name("declarator"):
                        if value is not None and d.type != "init_declarator":
                            r = self.declare(self.cur, d)
                            if r is not None:
                                self.initialize(r[0], c, value)
                        else:
                            self.bind_declarator(self.cur, c, d)
                else:
                    out = self.rval(c)
            return out
        if t == "declaration":
            for d in n.children_by_field_name("declarator"):
                self.bind_declarator(self.cur, n, d)
            return []
        if t in ("initializer_list", "compound_literal_expression"):
            out = []
            for c in n.named_children:
                out += self.rval(c)
            return out
        if t == "initializer_pair":
            return self.rval(n.child_by_field_name("value"))
        for c in n.named_children:
            self.rval(c)
        return []

    def call(self, n):
        fn = n.child_by_field_name("function")
        args = n.child_by_field_name("arguments")
        self.mark_call()
        result = []
        if fn.type == "identifier":
            name = txt(fn)
            p, crossed = self.lookup(name) if self.lookup_quiet(name) is not None else (None, [])
            if p is not None:
                self.direct(p, "read", fn, crossed)
            if ALLOC_RE.search(name.lower()) and not self.ro:
                result = [("addr", self.alloc_place(n))]
        elif fn.type == "field_expression":
            recv = fn.child_by_field_name("argument")
            if self.lang == "cpp":
                if any(c.type == "->" for c in fn.children):
                    terms = self.rval(recv)
                    self.maybe_pointee(recv)
                    self.pend(("vals", terms), "both", self.root_place(recv))
                else:
                    self.lval(recv, "both")
            else:
                self.rval(fn)
        elif fn.type not in LITERAL_TYPES:
            self.rval(fn)
        skip = MEMBER_ARGS.get(txt(fn), ()) if fn.type == "identifier" else ()
        for k, a in enumerate(args.named_children if args is not None else []):
            if a.type == "identifier" and (k in skip or a.start_byte in self.type_ids):
                continue
            terms = self.rval(a)
            self.pend(("vals", terms), "both", self.root_place(a))
        return result

    def stmt_expr(self, comp):
        if self.ro:
            return []
        self.verts[self.cur]["holes"].append((comp.start_byte, comp.end_byte))
        saved_cur, saved_pre = self.cur, self.pre
        self.pre = []
        fr = self.stmt(comp)
        self.cur, self.pre = saved_cur, saved_pre
        self.pre.append(fr)
        return []

    def lambda_(self, n):
        if self.ro:
            return []
        caps = n.child_by_field_name("captures")
        decl = n.child_by_field_name("declarator")
        body = n.child_by_field_name("body")
        outer = self.cur
        holes = self.verts[outer]["holes"]
        if decl is not None:
            holes.append((decl.start_byte, decl.end_byte))
        holes.append((body.start_byte, body.end_byte))
        self.mark_call()
        saved = (self.region, self.cur, self.pre, self.tries, self.loops)
        self.pre, self.tries, self.loops = [], [], []
        self.region = Region(outer)
        self.regions.append(self.region)
        self.region.exit = self.pseudo()
        self.scopes.append(Scope(Capture(txt(caps)) if caps is not None else Capture("[]")))
        params = decl.child_by_field_name("parameters") if decl is not None else None
        self.params(params)
        fr = self.stmt(body)
        self.link(fr[1], self.region.exit)
        self.finish_region(self.region)
        self.scopes.pop()
        self.region, self.cur, self.pre, self.tries, self.loops = saved
        return []

    def params(self, plist):
        for p in (plist.named_children if plist is not None else []):
            if p.type not in ("parameter_declaration", "optional_parameter_declaration"):
                continue
            ident, kind, sizes, proto, ref = declarator_info(p.child_by_field_name("declarator"))
            if ident is None:
                continue
            v = self.vertex("param", (p.start_byte, p.end_byte), scored=False)
            place = Place(txt(ident), "pointer" if kind == "array" else kind, "param", vid=v, ref=ref)
            self.scopes[-1][place.name] = place
            self.occurrence(place, "write", ident)
            if place.kind == "pointer" or ref:
                self.give_pointee(place)

    def kr_params(self, fn):
        for n in fn.children:
            if n.type != "declaration":
                continue
            decls = n.children_by_field_name("declarator")
            if not decls:
                continue
            specs = self.clean(n.start_byte, decls[0].start_byte)
            for i, d in enumerate(decls):
                inner = d.child_by_field_name("declarator") if d.type == "init_declarator" else d
                ident, kind, sizes, proto, ref = declarator_info(inner)
                if ident is None:
                    continue
                start = n.start_byte if i == 0 else d.start_byte
                text = None if i == 0 else specs + " " + self.clean(inner.start_byte, inner.end_byte)
                v = self.vertex("param", (start, inner.end_byte), text, scored=False)
                place = Place(txt(ident), "pointer" if kind == "array" else kind, "param", vid=v, ref=ref)
                self.scopes[-1][place.name] = place
                self.occurrence(place, "write", ident)
                if place.kind == "pointer" or ref:
                    self.give_pointee(place)

    def declare(self, v, d):
        init, inner = None, d
        if d.type == "init_declarator":
            inner = d.child_by_field_name("declarator")
            init = d.child_by_field_name("value")
        if inner is not None and inner.type == "structured_binding_declarator":
            first = None
            for idn in [c for c in inner.named_children if c.type == "identifier"]:
                pl = Place(txt(idn), "value", "decl", vid=v)
                self.scopes[-1][pl.name] = pl
                self.occurrence(pl, "write", idn)
                if first is None:
                    first = (pl, idn)
                    pl.group = []
                else:
                    first[0].group.append((pl, idn))
            if first is None:
                if init is not None:
                    self.rval(init)
                return None
            return first[0], first[1], init
        ident, kind, sizes, proto, ref = declarator_info(inner)
        for s in sizes:
            self.rval(s)
        if ident is None:
            self.rval(init)
            return None
        place = Place(txt(ident), kind, "decl", vid=v, ref=ref)
        self.scopes[-1][place.name] = place
        self.occurrence(place, "write", ident)
        return place, ident, init

    def initialize(self, place, decl, init):
        if place.ref and init.type in LVALUE_TYPES:
            terms = [("locs", self.lval(init, "read", False))]
        else:
            terms = self.rval(init)
        typ = decl.child_by_field_name("type")
        if terms and place.kind == "value" and not place.ref and typ is not None \
                and typ.type == "placeholder_type_specifier":
            place.kind = "pointer"
        self.assign([("place", pl, pl) for pl in [place] + [g[0] for g in getattr(place, "group", [])]], terms)

    def bind_declarator(self, v, decl, d):
        r = self.declare(v, d)
        if r is not None and r[2] is not None:
            self.initialize(r[0], decl, r[2])

    def stmt_span(self, n):
        kids = n.children
        end = n.end_byte
        if len(kids) > 1 and kids[-1].type == ";":
            end = kids[-2].end_byte
        return (n.start_byte, end)

    def finish_region(self, region):
        for v, name in region.gotos:
            if name not in region.labels:
                raise Fail(f"goto to unknown label {name}")
            region.succ[v].append((region.labels[name], ""))

    def stmt(self, n):
        t = n.type
        h = getattr(self, "s_" + t, None)
        if h is not None:
            return h(n)
        if t in NOP_TYPES:
            return self.nop()
        kids = [c for c in n.named_children if c.type != "comment"]
        if not kids:
            return self.nop()
        return self.seq(self.stmt_list(kids))

    def stmt_list(self, kids):
        out, i = [], 0
        while i < len(kids):
            c = kids[i]
            nxt = kids[i + 1] if i + 1 < len(kids) else None
            if self.is_macro_head(c) and nxt is not None and nxt.type == "compound_statement":
                call = c.named_children[0]
                out.append(self.macro_loop((call.start_byte, call.end_byte), call, nxt))
                i += 2
                continue
            out.append(self.stmt(c))
            i += 1
        return out

    def is_macro_head(self, c):
        if c.type != "expression_statement" or not c.named_children:
            return False
        if c.children[-1].type == ";" and not c.children[-1].is_missing:
            return False
        return c.named_children[0].type == "call_expression"

    def s_compound_statement(self, n):
        self.scopes.append(Scope())
        frags = self.stmt_list([c for c in n.named_children if c.type != "comment"])
        self.scopes.pop()
        return self.seq(frags)

    def macro_call(self, start, end):
        prefix = b"void x(){"
        if start < len(prefix):
            return None
        padded = prefix + b" " * (start - len(prefix)) + self.src[start:end] + b";}"
        stack = [Parser(LANGS[self.lang]).parse(padded).root_node]
        while stack:
            x = stack.pop()
            if x.type == "call_expression":
                return x
            stack.extend(reversed(x.children))
        return None

    def s_function_definition(self, n):
        decl = n.child_by_field_name("declarator")
        body = n.child_by_field_name("body")
        if n.child_by_field_name("type") is not None or decl is None or body is None:
            return self.nop()
        return self.macro_loop((n.start_byte, decl.end_byte),
                               self.macro_call(n.start_byte, decl.end_byte), body)

    def macro_loop(self, span, call, body):
        self.scopes.append(Scope())
        v = self.vertex("head", span)
        self.verts[v]["loop"] = True
        self.verts[v]["head_kind"] = "macro_loop"
        if call is not None:
            self.rval(call)
        entry = self.single(v)[0]
        ctx = {"breaks": [], "cont": entry}
        self.loops.append(ctx)
        b = self.stmt(body)
        self.loops.pop()
        self.region.succ[v].append((b[0], "T"))
        self.link(b[1], entry)
        self.scopes.pop()
        return (entry, [(v, "F")] + ctx["breaks"])

    def s_else_clause(self, n):
        return self.seq(self.stmt_list([c for c in n.named_children if c.type != "comment"]))

    def s_declaration(self, n):
        decls = n.children_by_field_name("declarator")
        if not decls:
            return self.nop()
        specs = self.clean(n.start_byte, decls[0].start_byte)
        frags = []
        for i, d in enumerate(decls):
            inner, init, eq = d, None, None
            if d.type == "init_declarator":
                inner = d.child_by_field_name("declarator")
                init = d.child_by_field_name("value")
                eq = next((c for c in d.children if c.type == "="), None)
            if declarator_info(inner)[3]:
                made = self.ctor_decl(n, i, d, inner, specs)
                if made is not None:
                    frags.extend(made)
                    continue
            if declarator_info(inner)[3] or inner.end_byte <= inner.start_byte:
                continue
            start = n.start_byte if i == 0 else d.start_byte
            text = None if i == 0 else specs + " " + self.clean(inner.start_byte, inner.end_byte)
            v = self.vertex("decl", (start, inner.end_byte), text)
            r = self.declare(v, d)
            frags.append(self.single(v))
            if r is None or init is None:
                continue
            place, ident, init = r
            w = self.vertex("stmt", ((eq if eq is not None else init).start_byte, init.end_byte))
            self.verts[w]["prefix"] = place.name + (" " if eq is not None else " = ")
            if place.ref:
                self.occurrence(place, "write", ident)
                self.add_edge("write", w, place, place.name, place, "must")
            else:
                self.direct(place, "write", ident)
                for pl, idn in getattr(place, "group", []):
                    self.direct(pl, "write", idn)
            self.initialize(place, n, init)
            frags.append(self.single(w))
        return self.seq(frags) if frags else self.nop()

    def ctor_decl(self, n, i, d, inner, specs):
        fd = inner
        while fd is not None and fd.type != "function_declarator":
            fd = fd.child_by_field_name("declarator")
        if fd is None:
            return None
        plist = fd.child_by_field_name("parameters")
        name = fd.child_by_field_name("declarator")
        if plist is None or name is None or name.type != "identifier":
            return None
        args = [c for c in plist.named_children if c.type != "comment"]

        def typed(a):
            if a.type != "parameter_declaration":
                return a.type in ("variadic_parameter_declaration", "optional_parameter_declaration",
                                  "variadic_declaration")
            d0 = a.child_by_field_name("declarator")
            t = a.child_by_field_name("type")
            if d0 is not None and declarator_info(d0)[0] is not None:
                return True
            return t is not None and t.type in ("primitive_type", "sized_type_specifier") and d0 is None

        if not args or all(typed(a) for a in args):
            return None
        start = n.start_byte if i == 0 else d.start_byte
        text = None if i == 0 else specs + " " + self.clean(name.start_byte, name.end_byte)
        v = self.vertex("decl", (start, name.end_byte), text)
        place = Place(txt(name), "value", "decl", vid=v)
        self.scopes[-1][place.name] = place
        self.occurrence(place, "write", name)
        out = [self.single(v)]
        w = self.vertex("stmt", (plist.start_byte, plist.end_byte))
        self.verts[w]["prefix"] = place.name
        self.direct(place, "write", name)
        names = []
        for a in args:
            self.ctor_names(a, names)
        for node in names:
            nm = txt(node)
            if self.lookup_quiet(nm) is None and CONST_RE.fullmatch(nm):
                continue
            q, crossed = self.lookup(nm)
            if q is None:
                continue
            self.direct(q, "read", node, crossed)
            terms = [("addr", q)] if q.kind == "array" else [("load", [("place", q, q)])]
            self.pend(("vals", terms), "both", q)
        out.append(self.single(w))
        return out

    def ctor_names(self, node, out):
        t = node.type
        if t in ("identifier", "type_identifier"):
            out.append(node)
        elif t not in ("qualified_identifier", "namespace_identifier", "template_function", "string_literal",
                       "char_literal", "number_literal", "primitive_type", "comment"):
            for c in node.named_children:
                self.ctor_names(c, out)

    def s_expression_statement(self, n):
        kids = [c for c in n.named_children if c.type != "comment"]
        if not kids:
            return self.nop()
        v = self.vertex("stmt", self.stmt_span(n))
        for c in kids:
            self.rval(c)
        fr = self.single(v)
        k = kids[0]
        if k.type == "call_expression":
            f = k.child_by_field_name("function")
            if f.type == "identifier" and txt(f) in NORETURN:
                self.region.succ[v].append((self.region.exit, ""))
                return (fr[0], [])
        return fr

    def jump(self, n):
        v = self.vertex("stmt", self.stmt_span(n))
        for c in n.named_children:
            if c.type not in ("statement_identifier", "comment"):
                self.rval(c)
        return v

    def s_return_statement(self, n):
        v = self.jump(n)
        fr = self.single(v)
        self.region.succ[v].append((self.region.exit, ""))
        return (fr[0], [])

    def s_throw_statement(self, n):
        v = self.jump(n)
        self.mark_call()
        fr = self.single(v)
        self.region.succ[v].append((self.region.exit, ""))
        return (fr[0], [])

    def s_break_statement(self, n):
        v = self.jump(n)
        fr = self.single(v)
        if self.loops:
            self.loops[-1]["breaks"].append((v, ""))
        else:
            self.region.succ[v].append((self.region.exit, ""))
        return (fr[0], [])

    def s_continue_statement(self, n):
        ctx = next((c for c in reversed(self.loops) if c["cont"] is not None), None)
        v = self.jump(n)
        fr = self.single(v)
        self.region.succ[v].append((ctx["cont"] if ctx is not None else self.region.exit, ""))
        return (fr[0], [])

    def s_goto_statement(self, n):
        if any(c.type == "ERROR" for c in n.children) or n.child_by_field_name("label") is None:
            raise Fail("computed goto")
        v = self.jump(n)
        self.region.gotos.append((v, txt(n.child_by_field_name("label"))))
        return (self.single(v)[0], [])

    def s_labeled_statement(self, n):
        kids = [c for c in n.named_children if c.type != "comment"]
        j = self.pseudo()
        self.region.labels[txt(kids[0])] = j
        return self.seq([(j, [(j, "")])] + self.stmt_list(kids[1:]))

    def head(self, n, cond, hk):
        v = self.vertex("head", (n.start_byte, cond.end_byte))
        self.verts[v]["head_kind"] = hk
        self.rval(cond)
        return v

    def s_if_statement(self, n):
        cond = n.child_by_field_name("condition")
        self.scopes.append(Scope())
        v = self.head(n, cond, "if")
        entry = self.single(v)[0]
        cons = self.stmt(n.child_by_field_name("consequence"))
        self.region.succ[v].append((cons[0], "T"))
        exits = list(cons[1])
        alt = n.child_by_field_name("alternative")
        if alt is not None:
            a = self.stmt(alt)
            self.region.succ[v].append((a[0], "F"))
            exits += a[1]
        else:
            exits.append((v, "F"))
        self.scopes.pop()
        return (entry, exits)

    def s_while_statement(self, n):
        cond = n.child_by_field_name("condition")
        self.scopes.append(Scope())
        v = self.head(n, cond, "while")
        self.verts[v]["loop"] = True
        entry = self.single(v)[0]
        ctx = {"breaks": [], "cont": entry}
        self.loops.append(ctx)
        body = self.stmt(n.child_by_field_name("body"))
        self.loops.pop()
        self.region.succ[v].append((body[0], "T"))
        self.link(body[1], entry)
        self.scopes.pop()
        return (entry, [(v, "F")] + ctx["breaks"])

    def s_do_statement(self, n):
        j = self.pseudo()
        ctx = {"breaks": [], "cont": j}
        self.loops.append(ctx)
        body = self.stmt(n.child_by_field_name("body"))
        self.loops.pop()
        kw = next(c for c in n.children if c.type == "while")
        cond = n.child_by_field_name("condition")
        v = self.vertex("head", (kw.start_byte, cond.end_byte))
        self.verts[v]["loop"] = True
        self.verts[v]["head_kind"] = "do"
        self.rval(cond)
        hentry = self.single(v)[0]
        self.link(body[1], hentry)
        self.region.succ[j].append((hentry, ""))
        self.region.succ[v].append((body[0], "T"))
        return (body[0], [(v, "F")] + ctx["breaks"])

    def s_for_statement(self, n):
        self.scopes.append(Scope())
        init = n.child_by_field_name("initializer")
        cond = n.child_by_field_name("condition")
        upd = n.child_by_field_name("update")
        parts = []
        if init is not None:
            if init.type == "declaration":
                parts.append(self.s_declaration(init))
            else:
                v = self.vertex("stmt", (init.start_byte, init.end_byte))
                self.rval(init)
                parts.append(self.single(v))
        h = hentry = None
        if cond is not None:
            h = self.vertex("head", (cond.start_byte, cond.end_byte))
            self.verts[h]["loop"] = True
            self.verts[h]["head_kind"] = "for"
            self.rval(cond)
            hentry = self.single(h)[0]
        ufr = None
        if upd is not None:
            u = self.vertex("stmt", (upd.start_byte, upd.end_byte))
            self.rval(upd)
            ufr = self.single(u)
        j = self.pseudo()
        ctx = {"breaks": [], "cont": j}
        self.loops.append(ctx)
        body = self.stmt(n.child_by_field_name("body"))
        self.loops.pop()
        after_body = ufr[0] if ufr else (hentry if hentry is not None else body[0])
        self.link(body[1], after_body)
        self.region.succ[j].append((after_body, ""))
        if ufr:
            self.link(ufr[1], hentry if hentry is not None else body[0])
        if h is not None:
            self.region.succ[h].append((body[0], "T"))
            exits, loop_entry = [(h, "F")] + ctx["breaks"], hentry
        else:
            exits, loop_entry = ctx["breaks"], body[0]
        self.scopes.pop()
        if parts:
            fr = self.seq(parts)
            self.link(fr[1], loop_entry)
            return (fr[0], exits)
        return (loop_entry, exits)

    def s_for_range_loop(self, n):
        body = n.child_by_field_name("body")
        self.scopes.append(Scope())
        v = self.vertex("head", (n.start_byte, body.prev_sibling.end_byte))
        self.verts[v]["loop"] = True
        self.verts[v]["head_kind"] = "for"
        right = n.child_by_field_name("right")
        ident, kind, sizes, proto, ref = declarator_info(n.child_by_field_name("declarator"))
        if ident is not None:
            place = Place(txt(ident), kind, "decl", vid=v, ref=ref)
            self.scopes[-1][place.name] = place
            self.occurrence(place, "write", ident)
            if ref and right.type in LVALUE_TYPES:
                self.assign([("place", place, place)], [("locs", self.lval(right, "read", False))])
            else:
                self.assign([("place", place, place)], self.rval(right))
        else:
            self.rval(right)
        entry = self.single(v)[0]
        ctx = {"breaks": [], "cont": entry}
        self.loops.append(ctx)
        b = self.stmt(body)
        self.loops.pop()
        self.region.succ[v].append((b[0], "T"))
        self.link(b[1], entry)
        self.scopes.pop()
        return (entry, [(v, "F")] + ctx["breaks"])

    def case_head(self, c, ctx):
        value = c.child_by_field_name("value")
        colon = next(ch for ch in c.children if ch.type == ":")
        swtext, inner = ctx["sw"]
        rng = next((ch for ch in c.children if ch.type == "ERROR" and ch.children and
                    ch.children[0].type == "..." and len(ch.named_children) == 1), None)
        if rng is not None:
            hi = rng.named_children[0]
            lo_txt = self.clean(value.start_byte, value.end_byte)
            hi_txt = self.clean(hi.start_byte, hi.end_byte)
            v = self.vertex("synth_case", (c.start_byte, colon.end_byte),
                            text=f"if ({swtext} >= {lo_txt} && {swtext} <= {hi_txt})")
            self.verts[v]["head_kind"] = "case"
            self.ro += 1
            self.rval(inner)
            self.rval(value)
            self.rval(hi)
            self.ro -= 1
        elif value is None:
            v = self.vertex("default", (c.start_byte, colon.end_byte), text="default")
        else:
            v = self.vertex("synth_case", (c.start_byte, colon.end_byte),
                            text=f"if ({swtext} == {self.clean(value.start_byte, value.end_byte)})")
            self.verts[v]["head_kind"] = "case"
            self.ro += 1
            self.rval(inner)
            self.rval(value)
            self.ro -= 1
        stmts = [ch for ch in c.named_children if ch.type not in ("comment", "ERROR") and
                 (value is None or ch.start_byte != value.start_byte)]
        return v, value is None, stmts

    def s_case_statement(self, n):
        ctx = next((x for x in reversed(self.loops) if "sw" in x), None)
        if ctx is None:
            return self.seq(self.stmt_list([c for c in n.named_children if c.type != "comment"]))
        v, is_default, stmts = self.case_head(n, ctx)
        j = self.pseudo()
        ctx["nested"].append((n.start_byte, v, j, is_default))
        return self.seq([(j, [(j, "")])] + self.stmt_list(stmts))

    def s_switch_statement(self, n):
        cond = n.child_by_field_name("condition")
        self.scopes.append(Scope())
        sv = self.head(n, cond, "switch")
        sentry = self.single(sv)[0]
        if cond.type == "condition_clause":
            inner = cond.child_by_field_name("value") or cond.named_children[-1]
        else:
            inner = cond.named_children[0] if cond.named_children else cond
        swtext = self.clean(inner.start_byte, inner.end_byte)
        body = n.child_by_field_name("body")
        ctx = {"breaks": [], "cont": None, "sw": (swtext, inner), "nested": []}
        self.loops.append(ctx)
        self.scopes.append(Scope())
        end = self.pseudo()
        items, bodies = [], []
        for c in body.named_children:
            if c.type == "comment":
                continue
            if c.type != "case_statement":
                self.stmt(c)
                continue
            v, is_default, stmts = self.case_head(c, ctx)
            self.single(v)
            b = self.seq(self.stmt_list(stmts))
            bodies.append(b)
            items.append((c.start_byte, v, b[0], is_default))
        self.scopes.pop()
        self.loops.pop()
        items += ctx["nested"]
        items.sort(key=lambda it: it[0])
        order = [it for it in items if not it[3]] + [it for it in items if it[3]]
        succ = self.region.succ
        succ[sv].append((order[0][1] if order else end, ""))
        for k, (_, h, entry, is_default) in enumerate(order):
            if is_default:
                succ[h].append((entry, ""))
            else:
                nxt = order[k + 1][1] if k + 1 < len(order) else end
                succ[h].append((entry, "T"))
                succ[h].append((nxt, "F"))
        for k in range(len(bodies)):
            self.link(bodies[k][1], bodies[k + 1][0] if k + 1 < len(bodies) else end)
        self.link(ctx["breaks"], end)
        self.scopes.pop()
        return (sentry, [(end, "")])

    def s_try_statement(self, n):
        body = n.child_by_field_name("body")
        ctx = set()
        self.tries.append(ctx)
        bfr = self.stmt(body)
        self.tries.pop()
        end = self.pseudo()
        self.link(bfr[1], end)
        heads = []
        for c in [x for x in n.named_children if x.type == "catch_clause"]:
            self.scopes.append(Scope())
            params = c.child_by_field_name("parameters")
            hv = self.vertex("head", (c.start_byte, params.end_byte))
            self.verts[hv]["catch"] = True
            self.verts[hv]["head_kind"] = "catch"
            for p in params.named_children:
                if p.type != "parameter_declaration":
                    continue
                ident, kind, sizes, proto, ref = declarator_info(p.child_by_field_name("declarator"))
                if ident is not None:
                    place = Place(txt(ident), kind, "decl", vid=hv, ref=ref)
                    self.scopes[-1][place.name] = place
                    self.occurrence(place, "write", ident)
                    if ref:
                        self.give_pointee(place)
            self.single(hv)
            hb = self.stmt(c.child_by_field_name("body"))
            self.region.succ[hv].append((hb[0], "T"))
            self.link(hb[1], end)
            heads.append(hv)
            self.scopes.pop()
        for i, hv in enumerate(heads):
            self.region.succ[hv].append((heads[i + 1] if i + 1 < len(heads) else end, "F"))
            for sv in ctx:
                self.ctrl_may.add((sv, hv, "T"))
        return (bfr[0], [(end, "")])

    # >>>>>>>>>>>>>>>>>>>>
    # Points-to (Andersen, inclusion based, flow- and field-insensitive).
    # A place is a declaration vertex (local, parameter, external, heap allocation site).
    # pts(x) is the set of places the value stored in the place x may point to.
    # A value expression is a list of terms:
    #   ("addr", d)    the value is the address of place d          vals = {d}
    #   ("load", L)    the value is the content of the places L     vals = union of pts(x), x in locs(L)
    #   ("locs", L)    the value is the address of the places L     vals = locs(L)
    # An lvalue is a list of components:
    #   ("place", d)   the place d itself                           locs = {d}
    #   ("via", T)     the places the value T points to             locs = vals(T)
    # Every assignment L = T is the constraint  for all x in locs(L): pts(x) contains vals(T).
    # vals and locs are monotone in pts, so iterating all constraints until nothing grows reaches
    # the least fixed point, which is the Andersen solution.
    # A statement accessing the lvalue L through a pointer gets a "may" edge to every place in
    # locs(L); a call gets a "may" read and write edge to every place in vals(argument).
    # <<<<<<<<<<<<<<<<<<<<
    def vals(self, terms, pts):
        out = set()
        for t in terms:
            if t[0] == "addr":
                out.add(t[1])
            elif t[0] == "load":
                for x in self.locs(t[1], pts):
                    out |= pts.get(x, set())
            else:
                out |= self.locs(t[1], pts)
        return out

    def locs(self, comps, pts):
        out = set()
        for c in comps:
            if c[0] == "place":
                out.add(c[1])
            else:
                out |= self.vals(c[1], pts)
        return out

    def solve(self):
        pts = {}
        changed = True
        while changed:
            changed = False
            for comps, terms in self.constraints:
                v = self.vals(terms, pts)
                if not v:
                    continue
                for x in self.locs(comps, pts):
                    s = pts.setdefault(x, set())
                    if not v <= s:
                        s |= v
                        changed = True
        for what, vidx, acc, key, cert in self.pending:
            places = self.vals(what[1], pts) if what[0] == "vals" else self.locs(what[1], pts)
            for x in places:
                if acc in ("read", "both"):
                    self.add_edge("read", x, vidx, x.name, key, cert)
                if acc in ("write", "both"):
                    self.add_edge("write", vidx, x, x.name, key, cert)

    # >>>>>>>>>>>>>>>>>>>>
    # Control dependence (Ferrante, Ottenstein, Warren) on the statement CFG of a region.
    # CFG nodes: statement vertices plus a unique EXIT; edges of branching vertices are labelled
    # T / F. A node B post-dominates A when every path from A to EXIT passes through B; the
    # immediate post-dominators ipdom form a tree rooted at EXIT, computed here as the dominator
    # tree of the reversed CFG (Cooper-Harvey-Kennedy iteration:
    #   ipdom(n) = intersection over successors s of n of the ipdom-chain of s).
    # N is control dependent on A with label l  iff  there is a CFG edge A -l-> B such that
    #   N post-dominates B  and  N does not strictly post-dominate A.
    # Walking from B up the ipdom tree until ipdom(A) (exclusive) visits exactly those N, so only
    # the nearest controlling predicate is produced; outer predicates are reached transitively.
    # A loop head h with edge h -T-> body lies on its own walk, which gives the self-loop.
    # Nodes that cannot reach EXIT (infinite loops) get one virtual edge to EXIT so that
    # post-dominance stays defined; virtual edges never create control edges.
    # <<<<<<<<<<<<<<<<<<<<
    def control_deps(self, region):
        verts = self.verts
        exit_ = region.exit

        def real(x):
            seen = set()
            while verts[x]["kind"] == "pseudo" and x != exit_:
                s = region.succ[x]
                if len(s) != 1 or x in seen:
                    return exit_
                seen.add(x)
                x = s[0][0]
            return x

        nodes = [x for x in region.nodes if verts[x]["kind"] != "pseudo"]
        succ = {x: [(real(d), l) for d, l in region.succ[x]] for x in nodes}
        succ[exit_] = []
        nodes_all = nodes + [exit_]
        while True:
            preds = {x: [] for x in nodes_all}
            for a in nodes:
                for b, _ in succ[a]:
                    preds[b].append(a)
            reach, stack = {exit_}, [exit_]
            while stack:
                for m in preds[stack.pop()]:
                    if m not in reach:
                        reach.add(m)
                        stack.append(m)
            lost = [x for x in nodes if x not in reach]
            if not lost:
                break
            u = min(lost, key=lambda x: (len(succ[x]) < 2, verts[x]["span"][0] if verts[x]["span"] else 0, x))
            succ[u].append((exit_, "virt"))
        order, seen, stack = [], {exit_}, [(exit_, iter(preds[exit_]))]
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                order.append(node)
                stack.pop()
            elif nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(preds[nxt])))
        rpo = list(reversed(order))
        num = {x: i for i, x in enumerate(rpo)}
        idom = {exit_: exit_}

        def intersect(a, b):
            while a != b:
                while num[a] > num[b]:
                    a = idom[a]
                while num[b] > num[a]:
                    b = idom[b]
            return a

        changed = True
        while changed:
            changed = False
            for x in rpo[1:]:
                cands = [s for s, _ in succ[x] if s in idom]
                if not cands:
                    continue
                new = cands[0]
                for s in cands[1:]:
                    new = intersect(s, new)
                if idom.get(x) != new:
                    idom[x] = new
                    changed = True

        def strictly_postdominates(b, a):
            a = idom[a] if a != exit_ else a
            while True:
                if a == b:
                    return True
                if a == exit_:
                    return False
                a = idom[a]

        deps = set()
        for a in nodes:
            for b, label in succ[a]:
                if label not in ("T", "F") or strictly_postdominates(b, a):
                    continue
                stop, runner = idom[a], b
                while runner != stop and runner != exit_:
                    deps.add((a, runner, label))
                    runner = idom[runner]
        return deps

    def finish(self, fn_name, lang, seed):
        self.solve()
        for region in self.regions:
            for a, b, label in self.control_deps(region):
                self.ctrl[(a, b, label)] = "must"
        for v in self.verts:
            if v["loop"]:
                self.ctrl[(v["idx"], v["idx"], "T")] = "must"
        for a, b, label in self.ctrl_may:
            self.ctrl.setdefault((a, b, label), "may")
        for region in self.regions:
            if region.creator is None:
                continue
            members = [x for x in region.nodes if self.verts[x]["kind"] != "pseudo"]
            controlled = {b for (a, b, l), c in self.ctrl.items() if c == "must" and b in members}
            for x in members:
                if x not in controlled and not self.verts[x]["catch"]:
                    self.ctrl.setdefault((region.creator, x, "T"), "may")
        for k in list(self.edges):
            for end in (k[1], k[2]):
                if isinstance(end, Place) and end.vid is None:
                    v = self.vertex(end.origin, None, text=end.text, scored=False)
                    self.verts[v]["sortkey"] = end.sortkey
                    self.verts[v]["line"] = end.line
                    end.vid = v
        real = [v for v in self.verts if v["kind"] != "pseudo"]
        for v in real:
            if v["sortkey"] is None:
                v["sortkey"] = (v["span"][0], 0, v["idx"])
        real.sort(key=lambda v: v["sortkey"])
        rng = random.Random(seed)
        ids = list(range(len(real)))
        rng.shuffle(ids)
        for i, v in enumerate(real):
            v["ordinal"], v["id"] = i, ids[i]
            order = sorted(v["occ"].items(), key=lambda kv: (kv[1]["pos"], kv[0].name))
            v["slotmap"] = {p: i + 1 for i, (p, o) in enumerate(order)}
            v["slots"] = [{"slot": i + 1, "name": p.name,
                           "access": "readwrite" if len(o["acc"]) == 2 else next(iter(o["acc"]))}
                          for i, (p, o) in enumerate(order)]
        vertices = []
        for v in real:
            span = v["span"]
            text = v["text"]
            if text is None and span is not None:
                text = v.get("prefix", "") + self.clean(span[0], span[1], v["holes"])
            vertices.append({
                "id": v["id"], "ordinal": v["ordinal"], "head_kind": v["head_kind"],
                "line": self.line_of(span[0]) if span else v.get("line"),
                "line_end": self.line_of(span[1] - 1) if span else v.get("line"),
                "span": list(span) if span else None, "holes": [list(h) for h in v["holes"]],
                "text": text if text is not None else "", "kind": v["kind"],
                "scored": v["scored"] and v["kind"] not in ("param", "external", "alloc"),
                "slots": v["slots"]})
        vertices.sort(key=lambda r: r["ordinal"])
        ident = lambda x: self.verts[x.vid if isinstance(x, Place) else x]["id"]
        edges = []
        for (a, b, label), cert in sorted(self.ctrl.items(), key=lambda kv: (self.verts[kv[0][0]]["ordinal"],
                                                                         self.verts[kv[0][1]]["ordinal"], kv[0][2])):
            edges.append({"src": ident(a), "dst": ident(b), "type": "ctrl", "label": label, "certainty": cert})
        var = []
        for (etype, src, dst, name, key), cert in self.edges.items():
            stmt = self.verts[dst] if etype == "read" else self.verts[src]
            slot = stmt["slotmap"].get(key) if key is not None else None
            var.append(({"src": ident(src), "dst": ident(dst), "type": etype, "name": name, "slot": slot,
                         "certainty": cert},
                        (self.verts[src if not isinstance(src, Place) else src.vid]["ordinal"],
                         self.verts[dst if not isinstance(dst, Place) else dst.vid]["ordinal"], etype, name)))
        var.sort(key=lambda x: x[1])
        edges += [e for e, _ in var]
        return {"vertices": vertices, "edges": edges,
                "meta": {"function": fn_name, "language": lang}}

    def audit(self, g):
        found = []
        fn = self.fn
        body = fn.child_by_field_name("body")
        verts = g["vertices"]
        ids = {v["id"] for v in verts}
        if not any(v["scored"] for v in verts):
            found.append(("empty function", ""))
        if len(ids) != len(verts):
            found.append(("duplicate vertex ids", ""))
        segs = []
        for v in verts:
            if v["span"] is None or v["kind"] in ("external", "alloc"):
                continue
            a, b = v["span"]
            cur = a
            for h0, h1 in sorted(map(tuple, v["holes"])):
                if h0 > cur:
                    segs.append((cur, h0, v["ordinal"]))
                cur = max(cur, h1)
            if b > cur:
                segs.append((cur, b, v["ordinal"]))
        segs.sort()
        for (a0, a1, o1), (b0, b1, o2) in zip(segs, segs[1:]):
            if b0 < a1:
                found.append(("overlapping vertices", f"{self.src[a0:a1][:30]!r} / {self.src[b0:b1][:30]!r}"))
                break
        ignored = []
        stack = [body]
        while stack:
            x = stack.pop()
            if x.type in NOP_TYPES or x.type in ("labeled_statement_label",):
                ignored.append((x.start_byte, x.end_byte))
                continue
            if x.type.startswith("preproc"):
                for f in ("condition", "name", "directive", "arguments"):
                    c = x.child_by_field_name(f)
                    if c is not None:
                        ignored.append((c.start_byte, c.end_byte))
            stack.extend(x.children)
        starts = [a for a, _, _ in segs]
        bad_tok = []
        for t in self.tokens:
            if t["type"] == "comment" or t["start"] < body.start_byte or t["end"] > body.end_byte:
                continue
            if t["text"] in STRUCTURAL or t["ptype"] in SPEC_PARENTS or t["ptype"].startswith("preproc") or (t["ptype"] == "labeled_statement" and t["type"] in ("statement_identifier", ":")):
                continue
            i = bisect.bisect_right(starts, t["start"]) - 1
            if i >= 0 and segs[i][0] <= t["start"] and t["end"] <= segs[i][1]:
                continue
            if any(a <= t["start"] and t["end"] <= b for a, b in ignored):
                continue
            bad_tok.append(t)
        if bad_tok:
            t0 = bad_tok[0]
            ctx = self.src[max(t0["start"] - 50, 0):t0["end"] + 30].decode("utf8", errors="replace")
            found.append(("uncovered tokens", " ".join(t["text"] for t in bad_tok[:6]) + " || " + ctx.replace("\n", " ")))
        def expected(b):
            p = b.parent
            if b.is_missing and b.type == ";" and p is not None and self.is_macro_head(p):
                return True
            if b.type == "ERROR" and p is not None and p.type == "case_statement" and b.children \
                    and b.children[0].type == "...":
                return True
            return False

        if any(b.start_byte >= body.start_byte and b.end_byte <= body.end_byte and not expected(b)
               for b in self.bad):
            found.append(("parse error inside body", ""))
        by_id = {v["id"]: v for v in verts}
        rd, wr = set(), set()
        for e in g["edges"]:
            if e["src"] not in ids or e["dst"] not in ids:
                found.append(("edge to missing vertex", ""))
                break
            if e["type"] == "read":
                rd.add((e["dst"], e["slot"]))
            elif e["type"] == "write":
                wr.add((e["src"], e["slot"]))
            elif e["type"] == "ctrl" and e["certainty"] == "must" and \
                    by_id[e["src"]]["kind"] not in ("head", "synth_case"):
                found.append(("control edge from non-predicate", by_id[e["src"]]["text"][:40]))
                break
        for v in verts:
            if v["kind"] not in ("external", "alloc") and not v["text"].strip():
                found.append(("empty vertex text", v["kind"]))
                break
        for v in verts:
            for sl in v["slots"]:
                if sl["access"] in ("read", "readwrite") and (v["id"], sl["slot"]) not in rd:
                    found.append(("read slot without edge", f"{v['text'][:40]} {sl['name']}"))
                    break
                if v["kind"] == "stmt" and sl["access"] in ("write", "readwrite") and (v["id"], sl["slot"]) not in wr:
                    found.append(("write slot without edge", f"{v['text'][:40]} {sl['name']}"))
                    break
        return found

    def run(self):
        fn = self.fn
        body = fn.child_by_field_name("body")
        d = fn.child_by_field_name("declarator")
        while d is not None and d.type != "function_declarator":
            d = d.child_by_field_name("declarator")
        self.region = Region()
        self.regions.append(self.region)
        self.region.exit = self.pseudo()
        self.scopes.append(Scope())
        self.params(d.child_by_field_name("parameters") if d is not None else None)
        self.kr_params(fn)
        fr = self.stmt(body)
        self.link(fr[1], self.region.exit)
        self.finish_region(self.region)
        return txt(d.child_by_field_name("declarator")) if d is not None else None


def check_function(fn, max_error_ratio):
    stack, errs, opens, closes = [fn], 0, 0, 0
    while stack:
        x = stack.pop()
        if "asm" in x.type:
            raise Fail("inline asm")
        if x.is_missing and x.type in ("{", "}"):
            raise Fail("unresolved braces")
        if x.type == "ERROR":
            errs += x.end_byte - x.start_byte
            continue
        if x.is_missing:
            errs += 1
        if x.type == "{":
            opens += 1
        elif x.type == "}":
            closes += 1
        stack.extend(x.children)
    if opens != closes:
        raise Fail("unresolved braces")
    ratio = errs / max(1, fn.end_byte - fn.start_byte)
    if ratio > max_error_ratio:
        raise Fail(f"parse errors above threshold ({ratio:.3f} > {max_error_ratio})")


def external_declarations(root, source):
    out = {}
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == "function_definition":
            continue
        if n.type == "declaration":
            decls = n.children_by_field_name("declarator")
            specs = " ".join(source[n.start_byte:decls[0].start_byte].decode("utf8", errors="replace").split()) \
                if decls else ""
            for d in decls:
                inner = d.child_by_field_name("declarator") if d.type == "init_declarator" else d
                ident, kind, sizes, proto, ref = declarator_info(inner)
                if ident is not None and not proto:
                    dtext = " ".join(source[d.start_byte:d.end_byte].decode("utf8", errors="replace").split())
                    out[txt(ident)] = (kind, (specs + " " + dtext).strip() + ";")
            continue
        stack.extend(n.children)
    return out


ANNOTATIONS = (r"__user|__iomem|__percpu|__rcu|__force|__must_check|__init|__exit|__initdata|__read_mostly|"
               r"__maybe_unused|__always_inline|__nocast|__bitwise|__acquires|__releases|__kernel|__safe|__cold|"
               r"__noreturn|__devinit|__devexit|__ref|magick_restrict|magick_aligned|FAR|NEAR")
BLANK_RE = re.compile(rb"(?:,[ \t\r\n]*)?TSRMLS_[A-Z]+|\b(?:" + ANNOTATIONS.encode() + rb")\b|"
                      rb"(?<=[(,])[ \t\r\n]*(?:struct|union|enum)(?=[ \t\r\n]+\w+[ \t\r\n]*[,)])")
WORD_RE = re.compile(rb"\w+|,")


def skip_ranges(source):
    out, i, n = [], 0, len(source)
    while i < n:
        c = source[i:i + 1]
        if c == b"/" and source[i + 1:i + 2] == b"/":
            j = source.find(b"\n", i)
            j = n if j < 0 else j
        elif c == b"/" and source[i + 1:i + 2] == b"*":
            j = source.find(b"*/", i + 2)
            j = n if j < 0 else j + 2
        elif c in (b'"', b"'"):
            j = i + 1
            while j < n and source[j:j + 1] != c and source[j:j + 1] != b"\n":
                j += 2 if source[j:j + 1] == b"\\" else 1
            j += 1
        else:
            i += 1
            continue
        out.append((i, j))
        i = j
    return out


def normalize_source(source):
    skips = skip_ranges(source)
    starts = [a for a, _ in skips]
    blanks, buf, last = [], bytearray(source), 0
    for m in BLANK_RE.finditer(source):
        k = bisect.bisect_right(starts, m.start()) - 1
        if k >= 0 and skips[k][0] <= m.start() < skips[k][1]:
            continue
        for w in WORD_RE.finditer(m.group(0)):
            blanks.append((m.start() + w.start(), m.start() + w.end(), w.group(0).decode()))
        buf[m.start():m.end()] = b" " * (m.end() - m.start())
    return bytes(buf), blanks


def fallback_sources(source):
    if re.match(rb"\s*[A-Za-z_]\w*\s*\(", source):
        yield b"int " + source, {"source_prefix": "int "}
    pos = 0
    for line in source.splitlines(keepends=True):
        pos += len(line)
        if line.strip() == b"}":
            yield source[pos:], {"source_skip": pos}


def build_all(source, max_error_ratio=0.05):
    source, blanks = normalize_source(source)
    lang, tree = parse(source)
    funcs = []
    find_functions(tree.root_node, funcs)
    extra = {}
    if not funcs:
        for cand, info in fallback_sources(source):
            if "source_prefix" in info:
                blanks = [(a + 4, b + 4, w) for a, b, w in blanks]
            elif "source_skip" in info:
                blanks = [(a - info["source_skip"], b - info["source_skip"], w) for a, b, w in blanks]
            lang2, tree2 = parse(cand)
            funcs2 = []
            find_functions(tree2.root_node, funcs2)
            if funcs2:
                source, lang, tree, funcs, extra = cand, lang2, tree2, funcs2, info
                break
    ext_decls = external_declarations(tree.root_node, source)
    results = []
    for k, fn in enumerate(funcs):
        label = f"function #{k + 1}"
        try:
            check_function(fn, max_error_ratio)
            b = Builder(source, lang, fn, ext_decls)
            for a, e, w in blanks:
                if fn.start_byte <= a and e <= fn.end_byte:
                    b.tokens.append({"start": a, "end": e, "text": w, "type": "identifier", "ptype": "blank",
                                     "first": False})
            b.tokens.sort(key=lambda t: t["start"])
            for t0, t1 in zip(b.tokens, b.tokens[1:]):
                if t0["ptype"] == "blank" and t0["text"] in ("struct", "union", "enum"):
                    b.type_ids.add(t1["start"])
            name = b.run()
            label = name or label
            seed = int(hashlib.sha256(source[fn.start_byte:fn.end_byte]).hexdigest()[:16], 16)
            g = b.finish(name, lang, seed)
            reasons = b.audit(g)
            AUDIT.extend((label, r, d) for r, d in reasons)
            hard = [r for r in reasons if STRICT and r[0] not in SOFT]
            if hard:
                raise Fail(f"{hard[0][0]} {hard[0][1]}".strip())
            results.append(g)
            results[-1]["meta"].update(extra)
        except Fail as e:
            sys.stderr.write(f"dropped {label}: {e}\n")
    if not funcs:
        sys.stderr.write("dropped: no function found\n")
    return results


def to_dot(g):
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
    lines = ["digraph G {", "  rankdir=TB; node [fontname=Helvetica fontsize=10 shape=box style=rounded];",
             "  edge [fontname=Helvetica fontsize=9];"]
    for v in g["vertices"]:
        text = " ".join(v["text"].split())
        text = text if len(text) <= 70 else text[:67] + "..."
        shape = "ellipse" if v["kind"] in ("param", "external", "alloc") else "box"
        style = "dashed" if v["kind"] in ("external", "alloc") else "rounded"
        lines.append(f'  v{v["id"]} [label="{v["ordinal"]} {v["kind"]}\\n{esc(text)}" shape={shape} style={style}];')
    ordered = g["vertices"]
    for a, b in zip(ordered, ordered[1:]):
        lines.append(f'  v{a["id"]} -> v{b["id"]} [style=invis];')
    for e in g["edges"]:
        style = "dashed" if e["certainty"] == "may" else "solid"
        if e["type"] == "ctrl":
            lines.append(f'  v{e["src"]} -> v{e["dst"]} [color=black style={style} label="{e["label"]}" '
                         f'constraint=false];')
        else:
            color = "blue" if e["type"] == "read" else "red"
            lines.append(f'  v{e["src"]} -> v{e["dst"]} [color={color} fontcolor={color} style={style} '
                         f'label="{esc(e["name"])}" constraint=false];')
    lines.append("}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Statement graph of a C/C++ function for the GNN")
    ap.add_argument("file")
    ap.add_argument("--json", action="store_true", help="print JSON to stdout")
    ap.add_argument("--png", nargs="?", const="", metavar="OUT", help="debug picture (needs Graphviz)")
    ap.add_argument("--max-error-ratio", type=float, default=0.05)
    a = ap.parse_args()
    if not a.json and a.png is None:
        ap.error("give --json and/or --png")

    graphs = build_all(Path(a.file).read_bytes(), a.max_error_ratio)
    if not graphs:
        sys.exit(2)
    if a.json:
        print(json.dumps(graphs[0] if len(graphs) == 1 else graphs, indent=1, ensure_ascii=False))
    if a.png is not None:
        if shutil.which("dot") is None:
            sys.exit("Graphviz 'dot' not found")
        stem = a.png[:-4] if a.png.endswith(".png") else (a.png or Path(a.file).stem)
        for i, g in enumerate(graphs):
            out = stem + (f"_{g['meta']['function'] or i}" if len(graphs) > 1 else "") + ".png"
            subprocess.run(["dot", "-Tpng", "-Gdpi=100", "-o", out], input=to_dot(g).encode(), check=True)
            sys.stderr.write(f"wrote {out}\n")


if __name__ == "__main__":
    sys.setrecursionlimit(200000)
    threading.stack_size(512 * 1024 * 1024)
    status = []

    def runner():
        try:
            main()
        except SystemExit as e:
            status.append(e.code)

    t = threading.Thread(target=runner)
    t.start()
    t.join()
    sys.exit(status[0] if status else 0)
