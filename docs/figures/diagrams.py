#!/usr/bin/env python3
"""Draws the diagrams of the documentation as SVG files next to this script."""
import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
INK, SOFT, LINE, SURFACE = '#191919', '#666666', '#9a9a9a', '#ffffff'
BLUE, ORANGE, AQUA, GREY = '#dcebfb', '#fde6da', '#d7f4ee', '#f3f3f3'
EDGE = {BLUE: '#257de0', ORANGE: '#f47230', AQUA: '#00a888', GREY: '#b5b5b5', SURFACE: '#b5b5b5'}


class Drawing:
    def __init__(self, width, height, title):
        self.name, self.size, self.title, self.body = None, (width, height), title, []

    def box(self, x, y, w, h, text='', fill=SURFACE, note='', bold=True, dashed=False, top=False, size=14):
        self.body.append('<rect x="%g" y="%g" width="%g" height="%g" rx="8" fill="%s" stroke="%s" stroke-width="1.5"%s/>' % (
            x, y, w, h, fill, EDGE[fill], ' stroke-dasharray="6 4"' if dashed else ''))
        lines = text.split('\n') if text else []
        notes = note.split('\n') if note else []
        total = 18 * len(lines) + 15 * len(notes)
        cy = y + 22 if top else y + (h - total) / 2 + 14
        for t in lines:
            self.text(x + w / 2, cy, t, size, INK, 'middle', bold)
            cy += 18
        for t in notes:
            self.text(x + w / 2, cy - 2, t, 12, SOFT, 'middle')
            cy += 15

    def text(self, x, y, text, size=13, color=INK, anchor='start', bold=False, mono=False):
        self.body.append('<text x="%g" y="%g" font-size="%g" fill="%s" text-anchor="%s"%s%s>%s</text>' % (
            x, y, size, color, anchor, ' font-weight="600"' if bold else '',
            ' font-family="ui-monospace,Menlo,monospace"' if mono else '', escape(text)))

    def arrow(self, *points, label='', both=False, dashed=False, dy=-7, dx=0, color=INK, anchor='middle'):
        d = 'M' + ' L'.join('%g %g' % p for p in points)
        self.body.append('<path d="%s" fill="none" stroke="%s" stroke-width="1.6" marker-end="url(#end)"%s%s/>' % (
            d, color, ' marker-start="url(#start)"' if both else '', ' stroke-dasharray="6 4"' if dashed else ''))
        if label:
            (x1, y1), (x2, y2) = points[0], points[-1]
            for i, t in enumerate(label.split('\n')):
                self.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy + 15 * i, t, 12, SOFT, anchor)

    def line(self, x1, y1, x2, y2, dashed=False):
        self.body.append('<path d="M%g %g L%g %g" stroke="%s" stroke-width="1.2"%s/>' % (
            x1, y1, x2, y2, LINE, ' stroke-dasharray="4 4"' if dashed else ''))

    def save(self, name):
        w, h = self.size
        marker = '<marker id="%s" viewBox="0 0 10 10" refX="%s" refY="5" markerWidth="8" markerHeight="8" orient="%s">' \
                 '<path d="M0 0 L10 5 L0 10 z" fill="' + INK + '"/></marker>'
        with open(os.path.join(HERE, name), 'w') as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" role="img" font-family="system-ui,-apple-system,'
                    'Segoe UI,Helvetica,Arial,sans-serif"><title>%s</title><defs>%s%s</defs><rect width="100%%" height="100%%" '
                    'fill="%s"/>%s</svg>\n' % (w, h, escape(self.title), marker % ('end', '9', 'auto'),
                                             marker % ('start', '9', 'auto-start-reverse'), SURFACE, '\n'.join(self.body)))


def architecture():
    d = Drawing(1000, 610, 'Architecture of GVirtuS')
    d.box(20, 20, 400, 570, 'Client', GREY, 'no GPU, no NVIDIA driver needed', top=True)
    d.box(50, 75, 340, 58, 'CUDA program', SURFACE, 'C++, PyTorch, TensorFlow, unmodified')
    d.arrow((220, 133), (220, 168), label='the usual CUDA calls', dx=74, dy=4)
    d.box(50, 170, 340, 142, 'Client libraries', BLUE, 'names and symbol versions of the originals', top=True)
    for i, n in enumerate(['cudart', 'cuda', 'cuBLAS', 'cuDNN', 'cuFFT', 'cuSOLVER', 'NPP', 'NVML …']):
        d.box(64 + 79 * (i % 4), 226 + 40 * (i // 4), 73, 32, n, SURFACE, bold=False, size=12)
    d.arrow((220, 312), (220, 346))
    d.box(50, 348, 340, 104, 'Frontend core', BLUE,
          'encodes the calls, tells device addresses from host\nones, keeps shared memory coherent, orders\nthe work of all threads')
    d.arrow((220, 452), (220, 486))
    d.box(50, 488, 340, 76, 'Communicator', AQUA, 'TCP, InfiniBand RDMA or UCX\noptional authentication or TLS 1.3')
    d.box(580, 20, 400, 570, 'Server', GREY, 'owns the GPUs', top=True)
    d.box(610, 488, 340, 76, 'Listener', AQUA, 'accepts connections, hands each one\nto the session of its client')
    d.arrow((390, 526), (610, 526), both=True, label='requests and replies')
    for x, n in ((610, 'Session of client A'), (788, 'Session of client B')):
        d.arrow((x + 81, 488), (x + 81, 440))
        d.box(x, 318, 162, 120, n, ORANGE, 'one process, one\nCUDA context,\none thread per\nclient thread')
        d.arrow((x + 81, 318), (x + 81, 280))
    d.box(610, 206, 340, 72, 'Backend plugins', ORANGE, 'decode the call, execute it on the original\nlibrary, return results and errors')
    d.arrow((780, 206), (780, 172))
    d.box(610, 118, 340, 52, 'NVIDIA libraries and driver', SURFACE)
    d.arrow((695, 118), (695, 100))
    d.arrow((865, 118), (865, 100))
    d.box(610, 66, 162, 32, 'GPU 0', SURFACE)
    d.box(788, 66, 162, 32, 'GPU n', SURFACE)
    d.save('architecture.svg')


def scenarios():
    d = Drawing(1000, 400, 'Deployment scenarios')
    d.box(680, 60, 290, 300, 'GPU server', GREY, 'gvirtus-backend', top=True)
    d.box(710, 125, 230, 60, 'Session per client', ORANGE)
    d.arrow((825, 185), (825, 216))
    d.box(710, 218, 230, 50, 'CUDA libraries', SURFACE)
    d.arrow((825, 268), (825, 292))
    d.box(710, 294, 230, 44, 'GPU', SURFACE)
    rows = [('Remoting', 'cluster node without GPU', 'Ethernet or InfiniBand'),
            ('Virtualization', 'KVM guest on the same host', 'virtual network'),
            ('Containers', 'Docker, without GPU access', 'container bridge'),
            ('Single-board computers', 'Raspberry Pi, ARM64 Linux', 'Ethernet or Wi-Fi'),
            ('Workstations', 'laptop, also macOS', 'SSH tunnel or TLS')]
    for i, (a, b, c) in enumerate(rows):
        y = 24 + 74 * i
        d.box(30, y, 270, 62, a, BLUE, b + '\n' + c)
        d.arrow((300, y + 29), (708, 140 + 7 * i), both=True)
    d.save('scenarios.svg')


def call_flow():
    d = Drawing(1000, 660, 'Life of the calls')
    xs = [110, 370, 630, 890]
    for x, t, f in zip(xs, ['Program', 'Client library', 'Session', 'CUDA and GPU'], [SURFACE, BLUE, ORANGE, SURFACE]):
        d.box(x - 85, 16, 170, 38, t, f)
        d.line(x, 54, x, 645, True)

    def heading(y, t):
        d.body.append('<rect x="12" y="%g" width="%g" height="20" fill="%s"/>' % (y - 15, 8 * len(t), SURFACE))
        d.text(16, y, t, 13, INK, bold=True)

    def go(a, b, y, t, dashed=False):
        d.arrow((xs[a] + (4 if b > a else -4), y), (xs[b] - (4 if b > a else -4), y), label=t, dashed=dashed)
    y = 86
    heading(y, 'One-way: work that only has to be submitted')
    go(0, 1, y + 32, 'cudaMemcpyAsync'); go(1, 2, y + 42, 'request 41, one-way'); go(1, 0, y + 58, 'success', True)
    go(2, 3, y + 58, 'copy'); go(0, 1, y + 86, 'cudaLaunchKernel'); go(1, 2, y + 96, 'request 42, one-way')
    go(1, 0, y + 112, 'success', True); go(2, 3, y + 112, 'launch, fails')
    y = 246
    d.line(16, y - 24, 984, y - 24)
    heading(y, 'Two-way: the answer matters')
    go(0, 1, y + 32, 'cudaStreamSynchronize'); go(1, 2, y + 42, 'request, after 42'); go(2, 3, y + 58, 'wait')
    go(3, 2, y + 84, 'done', True); go(2, 1, y + 100, 'status, error of 42', True)
    go(1, 0, y + 116, 'the error of the launch', True)
    y = 408
    d.line(16, y - 24, 984, y - 24)
    heading(y, 'Answered by the client: nothing to ask')
    go(0, 1, y + 32, 'cudaGetDevice'); go(1, 0, y + 54, 'known value', True)
    y = 506
    d.line(16, y - 24, 984, y - 24)
    heading(y, 'Memory written by the GPU and read without any call')
    go(0, 1, y + 32, 'reads x: page fault'); go(1, 2, y + 42, 'content of the block'); go(2, 3, y + 58, 'wait, read')
    go(2, 1, y + 84, 'content', True); go(1, 0, y + 100, 'the read continues', True)
    d.save('call-flow.svg')


def coherence():
    d = Drawing(1000, 330, 'Coherence of memory shared with the GPU')
    d.box(70, 110, 270, 110, 'Owned by the host', BLUE, 'pages readable and writable\nin the program')
    d.box(660, 110, 270, 110, 'Owned by the device', ORANGE, 'pages of the program protected,\nkernels use the copy on the server')
    d.arrow((340, 140), (660, 140), label='launch, or any call that may start the GPU:\nthe bytes changed by the host are sent', dy=-24)
    d.arrow((660, 195), (340, 195), label='first access of the program: page fault,\nwait for the GPU, content returned', dy=22)
    d.arrow((130, 110), (130, 66), (280, 66), (280, 110), dy=-48)
    d.text(205, 54, 'reads and writes at full speed', 12, SOFT, 'middle')
    d.arrow((720, 110), (720, 66), (870, 66), (870, 110))
    d.text(795, 54, 'further launches: nothing to send', 12, SOFT, 'middle')
    d.text(500, 300, 'Managed memory has the same address on both sides, so that kernels can follow pointers stored in it.', 13, SOFT, 'middle')
    d.save('coherence.svg')


def lanes():
    d = Drawing(1000, 400, 'A large copy on several lanes')
    d.box(20, 60, 190, 300, 'Client process', GREY, top=True)
    d.box(40, 100, 150, 46, 'Thread that copies', BLUE)
    for k in range(4):
        d.box(50, 176 + 44 * k, 130, 32, 'part %d' % k if k < 3 else 'part 3, 4, …', BLUE, bold=False, size=13)
    d.box(520, 60, 460, 300, 'Session on the server', GREY, top=True)
    d.box(540, 100, 180, 46, 'Thread of the connection', ORANGE)
    d.box(590, 176, 130, 164, 'Ring', ORANGE, 'pinned memory,\n16 to 64 blocks\nof 1 MiB, free\nagain when the GPU\nhas read them')
    d.box(830, 196, 120, 124, 'GPU', AQUA)
    d.arrow((190, 123), (540, 123), label='request of the copy, in its order; then the outcome', both=True)
    for k in range(4):
        y = 192 + 44 * k
        d.arrow((180, y), (590, y), label='lane %d: a connection and a thread at each end' % k if k == 0 else 'lane %d' % k)
    d.arrow((720, 258), (830, 258), label='as soon as\neach arrives', dy=-26)
    d.arrow((720, 123), (890, 123), (890, 196))
    d.text(800, 114, 'submits', 12, SOFT, 'middle')
    d.text(500, 388, 'Copies to the host travel in the opposite direction. A lane takes the next part when it is free.', 13, SOFT, 'middle')
    d.text(20, 30, 'A large copy on several lanes', 15, INK, bold=True)
    d.save('lanes.svg')


def generator():
    d = Drawing(1000, 330, 'Generation of the wrappers')
    for i, (a, b) in enumerate([('CUDA headers', 'declarations of the installed version'),
                                ('Original libraries', 'exported symbols and their versions'),
                                ('Rules', 'size of host arrays, meaning of calls'),
                                ('Hand-written files', 'launches, graphs, memory, callbacks')]):
        d.box(20, 18 + 76 * i, 290, 60, a, AQUA if i > 1 else SURFACE, b)
        d.arrow((310, 48 + 76 * i), (398, 125 + 26 * i))
    d.box(400, 100, 200, 130, 'generate.py', BLUE, 'runs when the\nproject is configured')
    for i, (a, b, f) in enumerate([('Client library', 'every exported symbol, same version', BLUE),
                                   ('Backend plugin', 'linked to the original library', ORANGE),
                                   ('Export list', 'to build clients on machines without CUDA', SURFACE),
                                   ('Coverage report', 'what is forwarded, restricted, refused', SURFACE)]):
        d.box(690, 18 + 76 * i, 290, 60, a, f, b)
        d.arrow((600, 125 + 26 * i), (688, 48 + 76 * i))
    d.save('generator.svg')


def security():
    d = Drawing(1000, 420, 'Protection of a connection')
    a, b = 230, 770
    d.box(a - 120, 16, 240, 40, 'Client', BLUE)
    d.box(b - 120, 16, 240, 40, 'Server', ORANGE)
    d.line(a, 56, a, 405, True)
    d.line(b, 56, b, 405, True)
    steps = [(100, 1, 'session identifier, in clear'), (134, 0, 'protocol version, in clear'),
             (178, 1, 'TLS 1.3 hello: proof of the shared key, fresh ECDHE key'),
             (212, 0, 'proof of the shared key, fresh ECDHE key'),
             (246, 1, 'finished, and the session identifier again, now protected'), (280, 0, 'accepted')]
    for y, right, t in steps:
        d.arrow((a + 4, y) if right else (b - 4, y), (b - 4, y) if right else (a + 4, y), label=t)
    d.box(a + 30, 306, b - a - 60, 40, 'encrypt: every request and reply inside TLS', AQUA, bold=False)
    d.box(a + 30, 356, b - a - 60, 40, 'authenticate: requests and replies in clear, on the same connection', GREY, bold=False)
    d.text(16, 214, 'A peer without', 12, SOFT)
    d.text(16, 230, 'the key stops here', 12, SOFT)
    d.save('security.svg')


def protocol_session():
    d = Drawing(1000, 640, 'Opening the connections of a session')
    xs = [130, 500, 850]
    for x, t, f in zip(xs, ['Client process', 'New process of the server', 'Process of the session'], [BLUE, GREY, ORANGE]):
        d.box(x - 115, 16, 230, 38, t, f)
        d.line(x, 54, x, 625, True)

    def heading(y, t):
        d.body.append('<rect x="12" y="%g" width="%g" height="20" fill="%s"/>' % (y - 15, 7.6 * len(t), SURFACE))
        d.text(16, y, t, 13, INK, bold=True)

    def go(a, b, y, t, dashed=False):
        step = 4 if b > a else -4
        d.arrow((xs[a] + step, y), (xs[b] - step, y), label=t, dashed=dashed)
    heading(86, 'First connection')
    go(0, 1, 122, 'gvirtusSession: identifier, version')
    go(1, 2, 152, 'nobody has it: becomes the session', True)
    go(2, 0, 184, 'version, port, lanes, 1: new session', True)
    d.box(xs[0] + 20, 200, xs[2] - xs[0] - 40, 30, 'TLS 1.3 handshake, if security is configured', AQUA, bold=False, size=13)
    go(0, 2, 258, 'requests of the first thread')
    d.line(16, 280, 984, 280)
    heading(306, 'Another thread, TCP')
    go(0, 1, 342, 'gvirtusSession: same identifier')
    go(1, 2, 372, 'hands over the connection, and ends')
    go(2, 0, 404, 'version, port 0, lanes, 0: it exists', True)
    d.box(xs[0] + 20, 420, xs[2] - xs[0] - 40, 30, 'TLS 1.3 handshake, if security is configured', AQUA, bold=False, size=13)
    go(0, 2, 478, 'requests of this thread')
    d.line(16, 500, 984, 500)
    heading(526, 'A lane: opens as above, then')
    go(0, 2, 560, 'gvirtusLane, one-way: no reply')
    go(0, 2, 592, 'parts of large copies, and nothing else')
    d.text(500, 628, 'With RDMA and UCX further connections go directly to the port of the session.', 13, SOFT, 'middle')
    d.save('protocol-session.svg')


def protocol_messages():
    d = Drawing(1000, 470, 'Layout of the messages')
    left, unit = 20, 24  # pixels for each byte of a header

    def message(y, title, fields, rest):
        d.text(left, y, title, 14, INK, bold=True)
        x = left
        for name, size, fill in fields:
            w = size * unit
            d.box(x, y + 12, w, 46, name, fill, '%d' % size, bold=False, size=11 if size > 2 else 9)
            x += w
        d.text(left, y + 78, 'then', 12, SOFT)
        x = left + 40
        for name, w, fill in rest:
            d.box(x, y + 64, w, 34, name, fill, bold=False, size=12)
            x += w
    message(28, 'Request', [('magic', 4, BLUE), ('name', 2, BLUE), ('flags', 2, BLUE), ('payload', 8, BLUE), ('order', 8, AQUA),
                            ('after', 8, AQUA), ('check', 4, GREY), ('0', 4, GREY)],
            [('name of the function', 180, SURFACE), ('size of the results', 150, SURFACE), ('arguments, each aligned to 16 bytes', 590, SURFACE)])
    message(168, 'Reply', [('code', 4, ORANGE), ('deferred', 4, ORANGE), ('seconds', 8, ORANGE), ('payload', 8, ORANGE),
                           ('output', 4, ORANGE), ('errors', 4, ORANGE), ('check', 4, GREY), ('0', 4, GREY)],
            [('text for the output', 180, SURFACE), ('text for the errors', 150, SURFACE), ('results, each aligned to 16 bytes', 590, SURFACE)])
    message(308, 'Message of a lane', [('magic', 4, BLUE), ('kind', 4, BLUE), ('transfer', 8, BLUE), ('offset', 8, AQUA),
                                       ('size', 8, AQUA), ('packed', 4, AQUA), ('check', 4, GREY)],
            [('content of the part', 920, SURFACE)])
    d.text(500, 448, 'Numbers are bytes. Each header has 40; the checksum covers what precedes it.', 13, SOFT, 'middle')
    d.save('protocol-messages.svg')


def servers():
    d = Drawing(1000, 330, 'GPUs of several machines: the first server tells the client about the others, which the client then uses directly')
    d.box(30, 92, 250, 150, 'Client, without a GPU', BLUE, 'sees devices 0 to 11\na session with each server', top=True)
    for i, (name, note, fill) in enumerate([('First server', 'devices 0 to 3', AQUA), ('Second server', 'devices 4 to 7', SURFACE),
                                            ('Third server', 'devices 8 to 11', SURFACE)]):
        y = 20 + 102 * i
        d.box(690, y, 280, 84, name, fill, note + '\n4 GPUs of its own')
        d.arrow((280, 125 + 42 * i), (690, y + 42), both=True)
    d.text(455, 48, '1. which devices are there?', 13, SOFT, 'middle')
    d.text(485, 196, '2. each call to the server of its GPU', 13, SOFT, 'middle')
    d.text(155, 272, 'Copies between two servers pass', 12, SOFT, 'middle')
    d.text(155, 289, 'through the client, in both directions at once', 12, SOFT, 'middle')
    d.save('servers.svg')


if __name__ == '__main__':
    for figure in (architecture, scenarios, call_flow, coherence, lanes, generator, security, protocol_session,
                   protocol_messages, servers):
        figure()
