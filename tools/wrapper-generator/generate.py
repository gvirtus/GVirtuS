#!/usr/bin/env python3
"""Generates GVirtuS wrappers for a CUDA library from the headers of the toolkit.

For every function exported by the library and declared in its headers, it writes
  * a frontend stub, with the exact signature, that marshals the arguments;
  * a backend routine that decodes them and calls the real function.

How a pointer parameter is transferred depends on its type and, where the type is
not enough, on the rules in rules.py. A pointer whose extent cannot be determined
is never guessed: at run time a device address is forwarded, while host memory is
refused with a warning and the "not supported" code of the library.

Only the standard library is used. See docs/ for the design.
"""
import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extents  # noqa: E402
import rules as R  # noqa: E402
import sparse  # noqa: E402

TOKEN = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[A-Za-z_]\w*|\.\.\.|::|0[xX][0-9a-fA-F]+\w*|\d[\w.]*|\S''')
QUALIFIERS = {'const', 'volatile', 'struct', 'enum', 'union', 'class', '__restrict', '__restrict__', 'restrict'}
BUILTIN = {'void', 'char', 'short', 'int', 'long', 'float', 'double', 'signed', 'unsigned', 'bool', '_Bool',
           'size_t', 'wchar_t', '__int128'}
SCALARS = {'int8_t', 'int16_t', 'int32_t', 'int64_t', 'uint8_t', 'uint16_t', 'uint32_t', 'uint64_t', 'size_t',
           'ssize_t', 'uintptr_t', 'intptr_t', 'ptrdiff_t', 'off_t', 'va_list', 'FILE'}
CHUNK = 250  # wrappers per translation unit, more if the library is larger


class Param:
    def __init__(self, type_tokens, name, dims, callback):
        self.tokens, self.name, self.dims, self.callback = type_tokens, name, dims, callback

    @property
    def type(self):
        return ' '.join(self.tokens)


class Function:
    def __init__(self, name, ret, params):
        self.name, self.ret, self.params = name, ret, params


def preprocess(args, headers):
    source = ''.join('#include <%s>\n' % h for h in headers)
    command = args.compiler.split() + ['-E', '-P', '-x', 'c++', '-std=c++17'] + \
        ['-I' + d for d in args.include] + ['-D' + d for d in args.define] + ['-']
    result = subprocess.run(command, input=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    if result.returncode != 0:
        sys.exit('cannot preprocess %s:\n%s' % (headers, result.stderr[-3000:]))
    return result.stdout


def balanced(tokens, i, opening, closing):
    """Index just after the group that starts at tokens[i]."""
    depth = 0
    while i < len(tokens):
        if tokens[i] == opening:
            depth += 1
        elif tokens[i] == closing:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return i


def statements(text):
    """Yields the token list of every top-level declaration; bodies become '{}'."""
    text = re.sub(r'^\s*#.*$', '', text, flags=re.M)
    tokens = TOKEN.findall(text)
    current, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t in ('__attribute__', '__declspec', 'alignas', '__asm__', 'noexcept', 'throw') and \
                i + 1 < len(tokens) and tokens[i + 1] == '(':
            i = balanced(tokens, i + 1, '(', ')')
            continue
        if t in ('__extension__', 'noexcept', '__inline__', '__inline') or (t == '[' and tokens[i + 1] == '['):
            i = balanced(tokens, i, '[', ']') if t == '[' else i + 1
            continue
        if t == 'extern' and i + 1 < len(tokens) and tokens[i + 1] == '"C"':
            i += 3 if tokens[i + 2] == '{' else 2
            if tokens[i - 1] != '{':
                current.append('extern')
            continue
        if t == '{':
            end = balanced(tokens, i, '{', '}')
            head = set(current)
            if head & {'struct', 'enum', 'union', 'class', 'typedef'} and '(' not in current:
                current.append(('{', tokens[i + 1:end - 1]))
                i = end
                continue
            current = []  # function body, namespace, template
            i = end
            continue
        if t == '}':
            current = []
        elif t == ';':
            if current:
                yield current
            current = []
        else:
            current.append(t)
        i += 1


def split_commas(tokens):
    result, current, depth = [], [], 0
    for t in tokens:
        if t in ('(', '[', '{', '<'):
            depth += 1
        elif t in (')', ']', '}', '>'):
            depth -= 1
        if t == ',' and depth == 0:
            result.append(current)
            current = []
        else:
            current.append(t)
    if current:
        result.append(current)
    return result


def parse_param(tokens, index):
    if '=' in tokens:
        tokens = tokens[:tokens.index('=')]
    if '(' in tokens:  # function pointer: type (*name)(...)
        k = tokens.index('(')
        name = next((t for t in reversed(tokens[k:balanced(tokens, k, '(', ')')]) if re.match(r'[A-Za-z_]', t)), None)
        return Param(tokens, name or 'arg%d' % index, [], True)
    dims = []
    while tokens and tokens[-1] == ']':
        k = len(tokens) - 1 - tokens[::-1].index('[')
        dims.insert(0, ' '.join(tokens[k + 1:-1]))
        tokens = tokens[:k]
    words = [t for t in tokens if t not in QUALIFIERS and re.match(r'[A-Za-z_]', t)]
    name = 'arg%d' % index
    if re.match(r'[A-Za-z_]', tokens[-1]) and tokens[-1] not in BUILTIN | QUALIFIERS and len(words) > 1:
        name, tokens = tokens[-1], tokens[:-1]
    return Param([t for t in tokens if t not in ('__restrict', '__restrict__', 'restrict', 'extern')], name, dims, False)


class Header:
    def __init__(self, text):
        self.functions, self.typedefs, self.structs, self.callbacks, self.enums = {}, {}, {}, set(), set()
        for s in statements(text):
            self.declaration(s)

    def declaration(self, s):
        body = next((t for t in s if isinstance(t, tuple)), None)
        if body is not None:
            k = s.index(body)
            tag = s[k - 1] if k > 0 and isinstance(s[k - 1], str) else None
            kind = next((t for t in s[:k] if t in ('struct', 'enum', 'union', 'class')), 'struct')
            names = [tag] if tag not in ('struct', 'enum', 'union', 'class', None) else []
            if s[0] == 'typedef':
                names += [t for t in s[k + 1:] if re.match(r'[A-Za-z_]', str(t))]
                pointer = '*' in s[k + 1:]
                if pointer:
                    self.typedefs[names[-1]] = ['struct', 'opaque', '*']
                    names = names[:-1]
            for n in names:
                (self.enums.add(n) if kind == 'enum' else self.structs.__setitem__(n, body[1]))
            return
        if s[0] == 'typedef':
            s = s[1:]
            if '(' in s:
                k = s.index('(')
                group = s[k:balanced(s, k, '(', ')')]
                name = next((t for t in reversed(group) if re.match(r'[A-Za-z_]', t)), None)
                if k + len(group) == len(s):  # typedef R name(args)
                    name = s[k - 1]
                self.callbacks.add(name)
                return
            if s[-1] == ']':
                s = s[:s.index('[')]
                self.structs[s[-1]] = s[:-1]
                return
            self.typedefs[s[-1]] = s[:-1]
            return
        if '(' not in s or s[-1] != ')' or 'operator' in s or 'template' in s or 'using' in s or 'inline' in s:
            return
        k = s.index('(')
        name = s[k - 1]
        if balanced(s, k, '(', ')') != len(s) or not re.match(r'[A-Za-z_]', name) or k < 2 or 'static' in s[:k]:
            return
        ret = [t for t in s[:k - 1] if t not in ('extern',)]
        params = []
        inner = s[k + 1:-1]
        if inner and inner != ['void']:
            for i, p in enumerate(split_commas(inner)):
                if p == ['...']:
                    return
                params.append(parse_param(p, i))
        self.functions.setdefault(name, Function(name, ret, params))

    def resolve(self, tokens):
        """(base type name, pointer depth, const pointee, how a depth 0 value travels)."""
        depth, const_pointee = tokens.count('*'), False
        if depth:
            const_pointee = 'const' in tokens[:tokens.index('*')]
        base = [t for t in tokens if t not in QUALIFIERS and t != '*']
        name = base[-1] if base else 'int'
        return name, depth, const_pointee

    def is_callback(self, name):
        seen = set()
        while name not in seen:
            seen.add(name)
            if name in self.callbacks:
                return True
            target = self.typedefs.get(name)
            if not target or '*' in target:
                return False
            name = [t for t in target if t not in QUALIFIERS][-1:]
            name = name[0] if name else ''
        return False

    def is_handle(self, name):
        """Typedef of a pointer."""
        while name in self.typedefs:
            target = self.typedefs[name]
            if '*' in target:
                return True
            words = [t for t in target if t not in QUALIFIERS]
            if not words or words[-1] == name:
                return False
            name = words[-1]
        return False

    def kind(self, name):
        """scalar, char, void, handle, struct, opaque or enum."""
        seen = set()
        while name in self.typedefs and name not in seen:
            seen.add(name)
            target = self.typedefs[name]
            if '*' in target:
                return 'handle'
            words = [t for t in target if t not in QUALIFIERS]
            if not words:
                return 'opaque'
            name = words[-1] if words[-1] not in ('long', 'int', 'short', 'char') or len(words) == 1 else 'int'
        if name == 'void' or name == 'char':
            return name
        if name in BUILTIN or name in SCALARS:
            return 'scalar'
        if name in self.enums:
            return 'enum'
        if name in self.structs:
            return 'struct'
        return 'opaque'

    def struct_hides_pointers(self, name, seen=None):
        """True if a flat copy of the struct would lose data it points to."""
        seen = seen or set()
        while name in self.typedefs:
            words = [t for t in self.typedefs[name] if t not in QUALIFIERS]
            if not words or '*' in words or words[-1] == name:
                break
            name = words[-1]
        if name in seen or name not in self.structs:
            return False
        seen.add(name)
        body = [t for t in self.structs[name]]
        if '(' in body and '*' in body:
            for i, t in enumerate(body[:-1]):
                if t == '(' and body[i + 1] == '*':
                    return True
        for i, t in enumerate(body):
            if t == '*' and i > 0:
                previous = [w for w in body[max(0, i - 3):i] if w not in ('const', '*')]
                pointee = previous[-1] if previous else 'void'
                if body[i - 1] == '*':
                    return True
                if pointee != 'void' and self.kind(pointee) not in ('opaque',):
                    return True
            elif re.match(r'[A-Za-z_]', t) and t != name:
                if t in self.callbacks:
                    return True
                if t in self.structs and self.struct_hides_pointers(t, seen):
                    return True
        return False


def lookup(library, function, param):
    for entry in R.RULES.get(library, []) + R.RULES['*']:
        fn, pn, action = entry
        if re.fullmatch(fn, function) and re.fullmatch(pn, param):
            return action
    return None


class Generator:
    def __init__(self, library, header, exports):
        self.library, self.header, self.exports = library, header, exports
        self.exported = {name for name, _ in exports}
        self.errors = R.ERRORS.get(library, R.ERRORS['*'])
        self.unbounded = []

    def plan(self, f, p):
        """Marshalling statement for a parameter."""
        n = p.name
        # Rules only concern what lies behind a pointer.
        plain = not p.callback and '*' not in p.tokens and not p.dims
        # An array whose size is declared is on the host, even if its elements are
        # device addresses: the planes of an NPP image, for instance.
        sized = p.dims and all(p.dims)
        rule = None if plain else lookup(self.library, f.name, n)
        if n in self.steps(f).plans:
            return self.steps(f).plans[n]
        if sized and self.library == 'npp' and rule and not rule.startswith(('Arrays', 'HostList', 'Result', 'Unbounded')):
            rule = None
        if rule and rule.startswith('Array(') and self.header.kind(self.header.resolve(p.tokens)[0]) == 'handle':
            rule = None  # an object that the function creates, whatever its name
        if self.library == 'npp' and not plain:
            area, list_ = self.work_area(f, p), self.descriptors(f, p)
            if area or list_:
                return 'if (!call.Placed(%s)) call.%s;' % (n, area) if area else 'call.%s;' % list_
            base, depth, _ = self.header.resolve(p.tokens)
            region = None if rule and not rule.startswith('Opaque') else extents.image(f, p, base, depth + bool(p.dims))
            if region and p.dims:
                return 'call.HostList(%s, %s, [&](std::int64_t i) { return %s; });' % (n, p.dims[0], region.replace('{plane}', 'i'))
            if region:  # with a border around it, even an image declared constant is written
                written = re.match(r'nppiCopy\w+Border_\w*I', f.name) and 'const' in p.tokens
                return 'if (!call.Placed(%s)) call.Array(%s, %s);' % (
                    n, 'const_cast<%s *>(%s)' % (base, n) if written else n, region)
        if rule:
            text = self.expand(f, rule.replace('{p}', n), p)
            if text is not None:
                if text.startswith(('Array(', 'WorkArea(')):
                    return 'if (!call.Placed(%s)) call.%s;' % (n, text)
                if text.startswith(('Unbounded', 'Refuse')):
                    self.unbounded.append((f.name, p.type, n))
                return 'call.' + text + ';'
        if p.callback:
            return 'call.Unbounded(reinterpret_cast<const void *>(%s), "callback %s");' % (n, n)
        base, depth, const = self.header.resolve(p.tokens)
        if self.header.is_callback(base) and depth == 0:
            return 'call.Unbounded(reinterpret_cast<const void *>(%s), "callback %s");' % (n, n)
        if self.header.is_callback(base):  # the address of a function means nothing on the other side
            return self.refuse(f, p, 'callback %s' % n)
        if sized and n == 'aDstOrder' and re.match(r'nppiSwapChannels_\w+_AC4', f.name):
            return 'call.In(%s, 4 * sizeof(*%s));' % (n, n)  # declared with 3, but NPP 12 checks the fourth too
        if sized:
            size = 'sizeof(*%s)' % n + ' * (%s)' % p.dims[0]
            return 'call.%s(%s, %s);' % (('In', n, size) if const and depth < 2 else ('InOut', n, size))
        if p.dims:
            return self.refuse(f, p)
        kind = self.header.kind(base)
        if depth == 0:
            if self.library == 'cublasLt' and re.fullmatch(R.LT_DESCRIPTORS, base):  # plain data, see rules.py
                written = re.fullmatch(r'.*(SetAttribute|Init\w*)', f.name) is not None
                return 'call.%s(%s, sizeof(*%s));' % ('InOut' if written else 'In', n, n)
            if any(t.startswith('CUdeviceptr') for t in p.tokens):
                return 'call.Value(Call::DeviceAddress(%s));' % n
            return 'call.Value(%s);' % n
        if depth == 1:
            if kind == 'void' or kind == 'opaque':
                return 'call.Opaque(%s);' % n
            if kind == 'char':  # unsigned characters are numbers, not text
                return 'call.String(%s);' % n if const and 'unsigned' not in p.tokens else self.refuse(f, p)
            if kind == 'struct' and not (re.fullmatch(R.NUMBERS, base) and self.library in R.ARRAY_LIBRARIES):
                if self.header.struct_hides_pointers(base):
                    return self.refuse(f, p, 'structure with embedded pointers')
                return ('call.In(%s, sizeof(*%s));' if const else 'call.InOut(%s, sizeof(*%s));') % (n, n)
            if const:
                if kind == 'handle':
                    return self.refuse(f, p)
                if re.fullmatch(R.SCALAR_INPUTS, n):
                    return 'call.In(%s, sizeof(*%s));' % (n, n)
                return self.refuse(f, p)
            if kind in ('handle', 'enum') or self.library not in R.ARRAY_LIBRARIES or \
                    re.fullmatch(R.SCALAR_OUTPUTS, n):
                return 'call.InOut(%s, sizeof(*%s));' % (n, n)
            return self.refuse(f, p)
        if depth == 2 and p.tokens[-1] == '*' and (not const or kind == 'void' and self.library == 'cusparse'):
            return 'call.InOut(%s, sizeof(*%s));' % (n, n)
        return self.refuse(f, p)

    def located(self, f, p, plan):
        """The same step for devices and objects that may belong to other servers: what travels does not change."""
        n = p.name
        base, depth, _ = self.header.resolve(p.tokens)
        if p.callback or p.dims and not re.fullmatch(R.DEVICE_LISTS, n):
            return plan
        number = base == 'CUdevice' or self.library in ('cudart', 'cuda') and base == 'int' and re.fullmatch(R.DEVICE_NUMBERS, n)
        objects = {'CUdevice': 'Device', 'cufftHandle': 'Plan'}
        objects.update(dict.fromkeys(R.OBJECTS, 'Object'))
        what = 'Device' if number else objects.get(base)
        if plan == 'call.Value(%s);' % n:
            if self.library == 'nvml' and re.fullmatch(R.BY_INDEX, f.name) and n == 'index':
                return 'call.DeviceIndex(%s);' % n
            if what:
                return 'call.%s(%s);' % (what, n)
            if base in R.PLACES:
                return 'call.Value(call.AtPlace(%s));' % n
            if base == 'NppStreamContext':
                return 'call.Value(call.OnItsDevice(%s));' % n
        if plan == 'call.InOut(%s, sizeof(*%s));' % (n, n):
            if what and depth == 1:
                return 'call.%sResult(%s);' % (what, n)
        found = re.fullmatch(r'call\.(?:In|InOut)\(%s, (.*)\);' % n, plan)
        if found and base in R.PLACES | R.WITH_PLACE and 'const' in p.tokens + ['const' * (base in R.PLACES)]:
            return 'call.Places(%s, %s);' % (n, found.group(1))
        listed = found and re.fullmatch(r'static_cast<size_t>\((.*)\) \* sizeof\(\*%s\)' % n, found.group(1))
        if listed and base == 'int' and re.fullmatch(R.DEVICE_LISTS, n):
            return 'call.DeviceList(%s, static_cast<size_t>(%s));' % (n, listed.group(1))
        if found and depth == 1 and self.library in ('cudart', 'cuda') and self.header.kind(base) == 'struct':
            return 'call.Inside(%s, %s); %s' % (n, found.group(1), plan)
        return plan

    def work_area(self, f, p):
        """The size of a work area in host memory is asked to the function that tells it, with the same arguments."""
        if p.dims or p.tokens.count('*') != 1 or not re.fullmatch(extents.WORK_PARAMETERS, p.name):
            return None
        names = []
        own = [(a, b) for a, q, b in extents.OTHER_AREAS if q == p.name]
        for pattern, other in own + extents.WORK_AREAS:
            if re.fullmatch(pattern, f.name):
                names.append(re.sub(pattern, other, f.name))
                break
        else:
            stem, _, rest = f.name.partition('_')
            names += ['%sGet%sSize_%s' % (stem, x, rest) for x in ('Buffer', 'BufferHost')]
        names += [re.sub(r'_Ctx$', '', x) if x.endswith('_Ctx') else x + '_Ctx' for x in names]
        channels = self.expand(f, '{channels}')
        for name in names:
            g = self.header.functions.get(name)
            if g is None or self.exported and name not in self.exported:  # NPP 12.0 declares some that it lacks
                continue
            arguments, size = [], None
            for q in g.params:
                same = next((r for r in f.params if r.name == q.name), None)
                if re.fullmatch(r'\w*(Buffer|Descriptors)Size', q.name) and q.tokens[-1] == '*':
                    size = ' '.join(q.tokens[:-1])
                    arguments.append('&size')
                elif re.fullmatch(r'n(Src)?Channels', q.name) and channels:
                    arguments.append('4' if '_AC4' in f.name else channels)
                elif q.name == 'oSizeROI' and same is None and any(r.name in ('oSrcRoiSize', 'oRoiSize') for r in f.params):
                    arguments.append(next(r.name for r in f.params if r.name in ('oSrcRoiSize', 'oRoiSize')))
                elif q.name == 'nSizeofDstData':
                    arguments.append('sizeof(*pDst)' if any(r.name == 'pDst' and 'void' not in r.tokens for r in f.params) else None)
                elif same is None:
                    arguments.append(None)
                elif same.tokens == q.tokens or '*' in q.tokens or same.dims:
                    arguments.append(q.name)
                elif 'NppiRect' in same.tokens and 'NppiSize' in q.tokens:
                    arguments.append('NppiSize{%s.width, %s.height}' % (q.name, q.name))
                else:
                    arguments.append(q.name)
            if size and None not in arguments:
                return 'WorkArea([&] { %s size = 0; return %s(%s) >= 0 ? static_cast<std::int64_t>(size) : -1; }())' % (
                    size, name, ', '.join(arguments))
        return None

    def descriptors(self, f, p):
        """A list of structures for the kernel: the program may have in its memory the list, and the images in it."""
        base, _, _ = self.header.resolve(p.tokens)
        count = next((q.name for q in f.params if q.name == 'nBatchSize'), None)
        if not count or p.tokens.count('*') != 1 or not re.fullmatch(extents.DESCRIPTORS, base):
            return None
        each = ' '.join('call.%s;' % x for x in extents.batch(f, p, base))
        if p.dims:
            return 'StructuresList(%s, %s, %s, [&](auto &item, std::int64_t i, std::int64_t plane) { (void)i, (void)plane; %s })' % (
                p.name, p.dims[0], count, each)
        return 'Structures(%s, %s, %s, [&](auto &item, std::int64_t i) { (void)item, (void)i; %s })' % (
            p.name, count, 'true' if re.search(r'BatchInit(_Ctx)?$', f.name) else 'false', each)

    def element(self, f, p, listed):
        """Size of the elements of an array, which another parameter tells if the pointer has no type."""
        base = self.header.resolve(p.tokens)[0]
        if self.header.kind(base) != 'void':
            return ('sizeof(**%s)' if listed else 'sizeof(*%s)') % p.name
        stem = re.sub('array$', '', p.name)
        names = {q.name.lower(): q.name for q in f.params}
        found = names.get(stem.lower() + 'type') or names.get('datatype' + stem.lower())
        return found and 'DataTypeSize(%s)' % found

    def expand(self, f, text, p=None):
        """Replaces the placeholders of a rule; None if the function lacks them."""
        names = [q.name for q in f.params]
        if '{e}' in text:
            element = self.element(f, p, text.startswith(('ArrayList', 'HostList')))
            if not element:
                return None
            text = text.replace('{e}', element)
        text = text.replace('{f}', f.name)
        if '{dimension}' in text:
            text = text.replace('{dimension}', p.dims[0])
        for key, candidates in R.PLACEHOLDERS.items():
            if '{%s}' % key in text:
                found = next((c for c in candidates if c in names), None)
                if found is None:
                    return None
                text = text.replace('{%s}' % key, found)
        if '{dims}' in text:
            found = next((q.name for q in f.params if '*' not in q.tokens and not q.dims and re.fullmatch(
                r'nbDims(Requested)?|\w*NbDims\w*|\w*nDims|\w*[dD]imsCount|arrayLength\w*|nbSpatialDims\w*|'
                r'(requested)?spatial\w*Dims\w*', q.name)), None)
            if found is None:
                return None
            text = text.replace('{dims}', found)
        if '{tensor}' in text:  # its descriptor has the same name
            found = re.sub('Data$', '', p.name) + 'Desc'
            found = found[0].lower() + found[1:]
            if found not in names:
                return None
            text = text.replace('{tensor}', 'Array(%s, dnn::Tensor(%s))' % (p.name, found))
        if '{size}' in text:  # in/out element count of the same function
            found = next((q.name for q in reversed(f.params) if q.tokens[-1:] == ['*'] and 'size_t' in q.tokens), None)
            if found is None:
                return None
            text = text.replace('{size}', found)
        if '{length}' in text:
            found = next((q for q in f.params if q.name in ('length', 'size', 'bufferSize')), None)
            if found is None:
                return None
            text = text.replace('{length}', '(%s ? *%s : 0)' % (found.name, found.name) if '*' in found.tokens else
                                found.name)
        if '{counter}' in text:  # in/out element count, whatever its name
            found = next((q.name for q in f.params if q.tokens[-1:] == ['*'] and 'int' in q.tokens and
                          re.fullmatch(r'\w*[cC]ount', q.name)), None)
            if found is None:
                return None
            text = text.replace('{counter}', found)
        if '{channels}' in text:
            m = re.search(r'_A?C([1-4])|_P([1-4])', f.name)
            if m is None:
                return None
            text = text.replace('{channels}', '3' if '_AC4' in f.name else (m.group(1) or m.group(2)))
        return text

    def refuse(self, f, p, why=None):
        self.unbounded.append((f.name, p.type + ''.join('[%s]' % d for d in p.dims), p.name))
        return 'call.Unbounded(%s, "%s");' % (p.name, why or 'host memory of unknown size for ' + p.name)

    def signature(self, f):
        out = []
        for p in f.params:
            if p.callback:
                out.append(p.type)
            else:
                out.append('%s %s%s' % (p.type, p.name, ''.join('[%s]' % d for d in p.dims)))
        return ', '.join(out)

    def frontend(self, f, name):
        ret = ' '.join(f.ret)
        plans = [self.plan(f, p) for p in f.params]
        steps = self.steps(f)
        plans = [self.located(f, p, R.number(self.library, f.name, p.name, x)) for p, x in zip(f.params, plans)]
        lines = ['extern "C" %s %s(%s) {' % (ret, name, self.signature(f))] + ['  ' + x for x in steps.before]
        lines += ['  Call::NeedSymbol(%s);' % x[len('call.Symbol('):-2] for x in plans if x.startswith('call.Symbol(')]
        for pattern, code in R.BEFORE.get(self.library, []):
            if re.fullmatch(pattern, f.name):
                lines.append('  ' + code.format(*[q.name for q in f.params], pt=name[len(f.name):]))
        lines.append('  Call call("%s");' % name)
        uses = any(x.startswith('sparse::Use use') for x in steps.before)
        works = any('sparse::Work(' in x for x in steps.before)
        if uses or works or any(re.search(r'call\.(Array|HostList|Structures|WorkArea|Result|Number)', x) for x in plans):
            lines += ['  ' + x for x in self.stream(f, any('call.Number(' in x for x in plans))]
        lines += ['  use.Attach(call);'] if uses else []
        lines += ['  sparse::AttachWork(call);'] if works else []
        lines += ['  ' + x for x in plans]
        # A function that returns its result, as those of the first cuBLAS do, has to wait for it.
        flags = R.one_way(self.library, name) and (ret == 'void' or self.is_status(f))
        condition = flags and self.library == 'cublas' and R.one_way_condition([p.name for p in f.params])
        condition = '!' + steps.waits if flags and steps.waits else condition
        frees = re.fullmatch(R.FREES.get(self.library, 'none'), f.name)
        if frees:
            lines.append('  ReleasedMemory released((const void *)%s);' % f.params[0].name)
        if ret == 'void':
            for pattern, address in R.RELEASERS.get(self.library, []):
                if re.fullmatch(pattern, f.name):  # before another thread can receive the same address
                    lines.append('  gvirtus::frontend::AddressSpace::Remove(%s);' % f.params[0].name)
        lines.append('  if (%s) call.Post(); else call.Invoke();' % condition if condition else
                     '  call.%s();' % ('Post' if flags else 'Invoke'))
        base = [t for t in f.ret if t not in QUALIFIERS]
        if ret == 'void':
            pass
        elif base == ['char', '*']:
            lines.append('  return %scall.ReturnString();' % ('' if 'const' in f.ret else '(char *)'))
        elif self.is_status(f):
            status = 'RuntimeStatus' if self.library == 'cudart' else 'DriverStatus' if self.library == 'cuda' and \
                re.search(R.REPORTS_EARLIER_FAILURES, name) else 'Status'
            lasting = [c for p, c in R.LOCATED.get(self.library, []) if re.fullmatch(p, f.name)]
            after = next((c for p, c in R.AFTER.get(self.library, []) if re.fullmatch(p, f.name)), None)
            lines.append('  const int gvirtusStatus = call.%s(kErrors);' % status)
            if frees:
                lines.append('  if (gvirtusStatus != 0 && call.Failed()) released.Restore();')
            if any(x.startswith('call.Result(') for x in plans):
                lines.append('  if (gvirtusStatus == 0 && call.HasResults()) call.FetchResults();')
            lines += ['  if (gvirtusStatus == 0) {'] + ['    ' + x for x in steps.after] + ['  }'] if steps.after else []
            if after:
                lines.append('  if (gvirtusStatus == 0) %s;' % after.format(*[q.name for q in f.params]))
            lines += ['  if (gvirtusStatus == 0) %s;' % c.format(*[q.name for q in f.params]) for c in lasting]
            lines.append('  return static_cast<%s>(gvirtusStatus);' % ret)
        else:
            lines.append('  auto result = call.Return<%s>();' % ret)
            for pattern, address, size in R.ALLOCATORS.get(self.library, []):
                if re.fullmatch(pattern, f.name):
                    names = [q.name for q in f.params]
                    values = {'result': 'result', 'step': next((x for x in names if 'Step' in x), ''),
                              'height': next((x for x in names if 'Height' in x), ''), 'size': names[0]}
                    lines.append('  if (result) gvirtus::frontend::AddressSpace::Add(result, %s, '
                                 'gvirtus::frontend::AddressSpace::Kind::Device);' % size.format(**values))
            lines.append('  return result;')
        lines.append('}')
        several = next((w for w, p in R.ON_SERVERS.get(self.library, {}).items() if re.fullmatch(p, f.name)), None)
        if several:  # the function above is done on the servers that have devices
            lines[0] = lines[0].replace('extern "C" %s %s(' % (ret, name), 'static %s on_one_%s(' % (ret, name), 1)
            lines += ['extern "C" %s %s(%s) {' % (ret, name, self.signature(f)),
                      '  return static_cast<%s>(servers::%s([&] { return static_cast<int>(on_one_%s(%s)); }%s));' % (
                          ret, several, name, ', '.join(q.name for q in f.params),
                          ', %d' % self.errors[0] if several == 'Search' else ''), '}']
        return '\n'.join(lines)

    def stream(self, f, numbers):
        """Tells on which stream the function works, and for whom its numbers are."""
        for p in f.params:
            kind = p.type.split()[-1]
            if kind in R.STREAMS:
                return ['call.On(%s, %s%s);' % (p.name, R.STREAMS[kind], ', NumbersOnDevice(%s)' % p.name if numbers else '')]
            if kind == 'NppStreamContext':
                return ['call.On(%s.hStream, streams::Itself);' % p.name]
        return ['call.On(nullptr, streams::Npp);'] if self.library == 'npp' else []

    def steps(self, f):
        return {'cusparse': sparse.steps, 'cudnn': sparse.dropout}.get(self.library, lambda f: sparse.Steps())(f)

    def is_status(self, f):
        return f.ret[-1] in R.STATUS_TYPES

    def backend(self, f, name):
        lines = ['Reply r_%s(Buffer &input) {' % name, '  Arguments a(input);']
        names = []
        for i, p in enumerate(f.params):
            v = 'v%d' % i
            names.append(v)
            if p.callback:
                lines.append('  a.Pointer<void *>(); auto %s = nullptr;' % v)
                continue
            base, depth, _ = self.header.resolve(p.tokens)
            if self.header.is_callback(base) and depth == 0:
                lines.append('  a.Pointer<void *>(); %s %s = nullptr;' % (p.type, v))
                continue
            t = p.type
            if p.dims:
                t = '%s%s' % (t, ' (*)[%s]' % p.dims[1] if len(p.dims) == 2 else ' *')
            plan = self.plan(f, p)
            if plan.startswith('call.Value('):
                lines.append('  auto %s = a.Value<%s>();' % (v, t))
            elif plan.startswith('call.Skip('):
                lines.append('  auto %s = static_cast<%s>(nullptr);' % (v, t))
            else:
                lines.append('  auto %s = a.Pointer<%s>();' % (v, t))
        call = '%s(%s)' % (name, ', '.join(names))
        base = [t for t in f.ret if t not in QUALIFIERS]
        if f.ret == ['void']:
            lines.append('  %s;\n  return a.Finish(0);' % call)
        elif base == ['char', '*']:
            lines.append('  return a.FinishString(%s);' % call)
        elif self.is_status(f):
            lines.append('  return a.Finish(static_cast<int>(%s));' % call)
        else:
            lines.append('  return a.FinishValue(%s);' % call)
        return '\n'.join(lines + ['}'])


def read_exports(args):
    """[(symbol, version)] from the library itself or from a saved list."""
    if args.exports:
        lines = [l for l in open(args.exports).read().split() if not l.startswith('soname=')]
    else:
        out = subprocess.run(['nm', '-D', '--defined-only', '--with-symbol-versions', args.library_file],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        lines = [l.split()[-1] for l in out.stdout.splitlines() if len(l.split()) == 3 and l.split()[1] in 'TWi']
        if not lines:
            out = subprocess.run(['nm', '-D', '--defined-only', args.library_file],
                                 stdout=subprocess.PIPE, universal_newlines=True)
            lines = [l.split()[-1] for l in out.stdout.splitlines() if len(l.split()) == 3 and l.split()[1] in 'TWi']
    result = []
    for line in lines:
        name, _, version = line.partition('@')
        version = version.lstrip('@')
        if name.startswith(('_ZN', '_ZT', '_ZS', '_init', '_fini')) or name == version or not name or '.' in name:
            continue
        result.append((name, version))
    return sorted(set(result))


def current_names(args):
    """The header renames functions to their latest version with macros."""
    command = args.compiler.split() + ['-E', '-dM', '-x', 'c++', '-'] + ['-I' + d for d in args.include]
    text = subprocess.run(command, input='#include <cuda.h>\n', stdout=subprocess.PIPE, universal_newlines=True).stdout
    pairs = re.findall(r'^#define (cu[A-Z]\w*) (?:__CUDA_API_PT[DS][SZ]\()?(cu[A-Z]\w*)\)?$', text, re.M)
    return ''.join('    {"%s", "%s"},\n' % p for p in sorted(pairs) if p[0] != p[1])


def read_soname(args):
    if args.exports:
        found = re.search(r'soname=(\S+)', open(args.exports).read())
        return found.group(1) if found else 'lib%s.so' % args.library
    for command in (['readelf', '-d'], ['objdump', '-p']):
        try:
            out = subprocess.run(command + [args.library_file], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True).stdout
        except OSError:
            continue
        found = re.search(r'SONAME\)?\s+(?:Library soname: \[)?([^\]\s]+)', out)
        if found:
            return found.group(1)
    return os.path.basename(args.library_file)


def overridden(path, macro):
    if not path or not os.path.exists(path):
        return set()
    text = open(path).read()
    return set(re.findall(macro, text))


def write_if_changed(path, content):
    if os.path.exists(path) and open(path).read() == content:
        return
    with open(path, 'w') as f:
        f.write(content)


def refuse(args, exports, soname):
    """A client library whose functions all fail. So far only CUPTI, whose programs go on without measures."""
    text = '''// Generated by tools/wrapper-generator. Do not edit.
#include <gvirtus/frontend/Frontend.h>

namespace {
constexpr int kError = 33;  // CUPTI_ERROR_VIRTUALIZED_DEVICE_NOT_SUPPORTED
int refuse() {
    static const bool warned = [] {
        gvirtus::frontend::Frontend::Warn("CUPTI measures the GPU from inside the driver, and is not supported: "
                                          "profile on the server");
        return true;
    }();
    (void)warned;
    return kError;
}
int describe(int result, const char **text) {
    if (text == nullptr) return 1;  // CUPTI_ERROR_INVALID_PARAMETER
    *text = result == 0 ? "CUPTI_SUCCESS"
            : result == kError ? "CUPTI_ERROR_VIRTUALIZED_DEVICE_NOT_SUPPORTED" : "CUPTI is not supported by GVirtuS";
    return 0;
}
}  // namespace

'''
    for name, _ in exports:
        if name in ('cuptiGetResultString', 'cuptiGetErrorMessage'):
            text += 'extern "C" int %s(int result, const char **text) { return describe(result, text); }\n' % name
        elif name.startswith('cupti'):
            text += 'extern "C" int %s() { return refuse(); }\n' % name
    stem = os.path.join(args.output, args.library)
    os.makedirs(args.output, exist_ok=True)
    write_if_changed(stem + '_frontend.cpp', text)
    write_if_changed(stem + '.soname', soname)
    write_if_changed(stem + '.exports', 'soname=%s\n' % soname + ''.join('%s@%s\n' % e for e in exports))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--library', required=True, help='short name, for example cublas')
    a.add_argument('--header', action='append', default=[])
    a.add_argument('--include', action='append', default=[])
    a.add_argument('--define', action='append', default=[])
    a.add_argument('--compiler', default='c++')
    a.add_argument('--library-file', help='shared library whose exports are wrapped')
    a.add_argument('--exports', help='saved export list, instead of --library-file')
    a.add_argument('--frontend-override', nargs='+', default=[])
    a.add_argument('--backend-override')
    a.add_argument('--rules', help='rule set, if its name differs from the library')
    a.add_argument('--output', required=True)
    a.add_argument('--report', action='store_true', help='print the parameters that cannot be forwarded')
    a.add_argument('--refuse', action='store_true', help='write a client whose functions all return an error')
    args = a.parse_args()

    if args.refuse:
        exports = read_exports(args)
        if not exports:
            sys.exit('no exported symbol found for ' + args.library)
        return refuse(args, exports, read_soname(args))
    header = Header(preprocess(args, args.header))
    exports = read_exports(args)
    if not exports:
        sys.exit('no exported symbol found for ' + args.library)
    soname = read_soname(args)
    g = Generator(args.rules or args.library, header, exports)
    front_done = set().union(*[overridden(f, r'\b(?:OVERRIDE|EXPORT)\w*\(\s*[^,()]+,\s*(\w+)') for f in args.frontend_override])
    back_done = overridden(args.backend_override, r'\bROUTINE\(\s*(\w+)')

    fronts, backs, missing, table, alias, refused = [], [], [], [], [], {}
    for name, version in exports:
        f = header.functions.get(name)
        base = re.sub(r'_pt[sd][sz]$', '', name)
        if f is None and base != name and base in header.functions:
            f = header.functions[base]
            alias.append('extern "C" decltype(%s) %s;' % (base, name))
        if f is None:
            if name not in front_done:
                missing.append(name)
            continue
        g.unbounded = []
        if name not in back_done:
            backs.append(g.backend(f, name))
            table.append(name)
        g.unbounded = []
        if name not in front_done:
            fronts.append(g.frontend(f, name))
            if g.unbounded:
                refused[name] = [u[2] for u in g.unbounded]
                if args.report:
                    for u in g.unbounded:
                        print('%s | %s | %s' % u)

    os.makedirs(args.output, exist_ok=True)
    stem = os.path.join(args.output, args.library)
    prelude = ''.join('#define %s\n' % d.replace('=', ' ') for d in args.define)
    includes = prelude + ''.join('#include <%s>\n' % h for h in args.header)
    note = '// Generated by tools/wrapper-generator. Do not edit.\n'
    global CHUNK
    CHUNK = max(CHUNK, (max(len(fronts), len(backs)) + R.CHUNKS - 1) // R.CHUNKS)
    n = max(1, (max(len(fronts), len(backs)) + CHUNK - 1) // CHUNK)
    wanted = []
    for i in range(R.CHUNKS):
        body = '\n\n'.join(fronts[i * CHUNK:(i + 1) * CHUNK] if i < n else [])
        text = note + '#include <gvirtus/frontend/Call.h>\n' + includes + \
            ''.join('#include %s\n' % h for h in R.CLIENT_HEADERS.get(args.library, [])) + '\n'.join(alias) + \
            '\nusing gvirtus::frontend::Call;\nusing namespace gvirtus::frontend;\nnamespace {\n[[maybe_unused]] constexpr gvirtus::frontend::ErrorCodes ' \
            'kErrors{%d, %d, %d};\n}\n' % self_errors(g) + body + '\n'
        if i >= n:
            text = note
        write_if_changed('%s_frontend_%d.cpp' % (stem, i), text)
        body = '\n\n'.join(backs[i * CHUNK:(i + 1) * CHUNK])
        names = table[i * CHUNK:(i + 1) * CHUNK]
        text = note
        if i < n:
            text += '#include <gvirtus/backend/Arguments.h>\n' + includes + '\n'.join(alias) + \
                '\nusing gvirtus::backend::Arguments;\nusing gvirtus::communicators::Buffer;\n' \
                'using Reply = std::shared_ptr<gvirtus::communicators::Result>;\nnamespace {\n' + body + '\n}  // namespace\n'
        text += '#include <gvirtus/backend/Arguments.h>\nvoid gvirtus_register_%d(gvirtus::backend::TableHandler::Table &table) {\n' % i
        text += ''.join('  table["%s"] = r_%s;\n' % (x, x) for x in names) + '  (void)table;\n}\n'
        write_if_changed('%s_backend_%d.cpp' % (stem, i), text)
    text = note + '#include <gvirtus/backend/Arguments.h>\nusing gvirtus::backend::TableHandler;\n'
    text += ''.join('void gvirtus_register_%d(TableHandler::Table &);\n' % i for i in range(R.CHUNKS))
    if args.backend_override and os.path.exists(args.backend_override):
        text += '#define GVIRTUS_HAS_OVERRIDES 1\nvoid gvirtus_register_overrides(TableHandler::Table &);\n'
    text += 'extern "C" std::shared_ptr<gvirtus::backend::Handler> create_t() {\n  TableHandler::Table table;\n'
    text += ''.join('  gvirtus_register_%d(table);\n' % i for i in range(R.CHUNKS))
    text += '#ifdef GVIRTUS_HAS_OVERRIDES\n  gvirtus_register_overrides(table);\n#endif\n'
    text += '  return std::make_shared<TableHandler>(std::move(table));\n}\n'
    write_if_changed(stem + '_plugin.cpp', text)

    # Without the headers, whose macros may rename these symbols.
    text = note + '// Exported by the library but absent from its public headers.\n#include <gvirtus/frontend/Call.h>\n'
    text += ''.join('extern "C" int %s() { gvirtus::frontend::Call::Missing("%s"); return %d; }\n' % (m, m, g.errors[0])
                    for m in missing)
    write_if_changed(stem + '_frontend_missing.cpp', text)

    # Lets the hand-written files support more than one version of the toolkit.
    write_if_changed(os.path.join(args.output, args.library + '_declared.h'), '#pragma once\n' + ''.join(
        '#define GVIRTUS_HAS_%s 1\n' % name for name in sorted(front_done) if name in header.functions))
    if args.library == 'cuda':  # current version of each function, for cuGetProcAddress()
        write_if_changed(os.path.join(args.output, 'cuda_names.inc'), current_names(args))

    nodes = {}
    for name, version in exports:
        nodes.setdefault(version, []).append(name)
    script = ''
    for version, names in sorted(nodes.items()):
        version = version if version != 'Base' else ''
        script += '%s {\n  global:\n%s%s};\n' % (
            version, ''.join('    %s;\n' % x for x in names), '  local: *;\n' if version == sorted(nodes)[-1] else '')
    write_if_changed(stem + '.map', script)
    write_if_changed(stem + '.soname', soname)
    write_if_changed(stem + '.exports', 'soname=%s\n' % soname + '\n'.join(n + ('@@' + v if v else '') for n, v in exports) + '\n')
    coverage = {'library': args.library, 'soname': soname, 'exported': len(exports),
                'generated': len(fronts), 'handwritten': len(front_done & {e[0] for e in exports}),
                'undocumented': missing, 'restricted': refused}
    write_if_changed(stem + '.coverage.json', json.dumps(coverage, indent=1) + '\n')
    print('%-10s %4d exported, %4d generated, %3d handwritten, %3d undocumented, %3d with restricted parameters' % (
        args.library, len(exports), len(fronts), coverage['handwritten'], len(missing), len(refused)))


def self_errors(g):
    return g.errors


if __name__ == '__main__':
    main()
