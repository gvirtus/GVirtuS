#!/usr/bin/env python3
"""The protocol when something goes wrong: processes killed or stopped in the middle of copies, connections that send
nonsense, a network that disappears, and many clients at once. Server and client run on this machine, which needs a GPU.

    protocol_faults.py --home $GVIRTUS_HOME --program ./concurrent_copies [--transport tcp|ib|ucx] [--address 127.0.0.1]
                       [--mode none|authenticate|encrypt --key file] [--lanes 4] [--native libraries of CUDA]

`vanished` runs only if named: it needs the right to create network namespaces. With UCX it tests its path over TCP;
RDMA has no cable that it could unplug. After each
fault the server must still serve a new client, and no process of a session may remain.
"""
import argparse
import ctypes
import json
import os
import random
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time


def children(pid):
    found = []
    for entry in os.listdir('/proc'):
        if entry.isdigit():
            try:
                with open('/proc/%s/stat' % entry) as f:
                    fields = f.read().rsplit(')', 1)[1].split()
            except OSError:
                continue
            if int(fields[1]) == pid and fields[0] != 'Z':
                found.append(int(entry))
    return found


# UCX reads the names of the adapters there, and would find those of the other namespace.
OWN_ADAPTERS = ['unshare', '-m', 'sh', '-c', 'mount -t sysfs none /sys && exec "$@"', 'sh']


def sessions(server):
    """One process listens on each address, and has one for each client."""
    return [s for listener in children(server) for s in children(listener)]


class Bench:
    def __init__(self, args, folder):
        self.args, self.failures = args, 0
        self.inside = ['nsenter', '-n', '-t', str(args.namespace)] if args.namespace else []
        self.spare = 0 if args.transport == 'tcp' else 1  # the process that waits for the next client
        with open(os.path.join(args.home, 'etc', 'properties.json')) as f:
            text = json.load(f)
        endpoint = {'suite': {'tcp': 'tcp/ip', 'ib': 'infiniband-rdma', 'ucx': 'ucx'}[args.transport],
                    'protocol': args.transport, 'server_address': args.address, 'port': str(args.port)}

        def fill(node):
            if isinstance(node, dict):
                if 'server_address' in node:
                    node.update(endpoint)
                if 'mode' in node:
                    node['mode'] = args.mode
                    if args.key:
                        node['psk_file'] = args.key
                for value in node.values():
                    fill(value)
            elif isinstance(node, list):
                for value in node:
                    fill(value)
        fill(text)
        self.config = os.path.join(folder, 'properties.json')
        with open(self.config, 'w') as f:
            json.dump(text, f)
        self.log = open(os.path.join(folder, 'server.log'), 'w+')
        self.server, self.layout = None, []
        self.start()

    def start(self):
        env = dict(os.environ, GVIRTUS_HOME=self.args.home,
                   LD_LIBRARY_PATH=self.args.home + '/lib:' + self.args.native)
        adapters = OWN_ADAPTERS if self.args.namespace else []
        self.server = subprocess.Popen(self.inside + adapters + self.layout +
                                       [self.args.home + '/bin/gvirtus-backend', self.config], env=env, stdout=self.log,
                                       stderr=self.log)
        time.sleep(1.5)

    def client(self, *arguments, **environment):
        p = self.launch(*arguments, **environment)
        p.stdout.readline()  # "started": connected
        return p

    def launch(self, *arguments, **environment):
        env = dict(os.environ, GVIRTUS_HOME=self.args.home, GVIRTUS_CONFIG=self.config, GVIRTUS_LANES=str(self.args.lanes),
                   LD_LIBRARY_PATH='%s/lib/frontend:%s/lib:%s' % (self.args.home, self.args.home, self.args.native))
        env.update(environment)
        return subprocess.Popen(self.layout + [self.args.program] + [str(a) for a in arguments], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True)

    def check(self, name, good, detail=''):
        self.failures += not good
        print('%-6s %-44s %s' % ('ok' if good else 'FAIL', name, detail), flush=True)

    def finish(self, p, seconds):
        seconds += 20 if self.args.transport == 'ucx' else 0  # which notices a dead peer later
        try:
            begin = time.time()
            out, err = p.communicate(timeout=seconds)
            return p.returncode, '%.1f s, %s' % (time.time() - begin, ' | '.join((out + err).strip().split('\n'))[-600 if p.returncode else -150:])
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            return None, 'did not end in %d s' % seconds

    def sessions_end(self, name, seconds=15):
        limit = time.time() + seconds
        while len(sessions(self.server.pid)) > self.spare and time.time() < limit:
            time.sleep(0.1)
        left = sessions(self.server.pid)
        self.check(name + ': sessions ended', len(left) <= self.spare,
                   '%d left' % len(left) if len(left) > self.spare else '')
        code, text = self.finish(self.client(2, 0, 16), 40)
        self.check(name + ': next client', code == 0, text if code else '')


def load(b):
    code, text = b.finish(b.client(8, 6, 64), 60)
    b.check('8 threads', code == 0, text)
    clients = [b.client(2, 4, 32) for _ in range(6)]
    results = [b.finish(c, 90) for c in clients]
    b.check('6 clients at once', all(r[0] == 0 for r in results), ' / '.join(r[1] for r in results if r[0]))
    for lanes in (0, 1, 3, 16):
        code, text = b.finish(b.client(3, 2, 48, GVIRTUS_LANES=str(lanes)), 60)
        b.check('%d lanes' % lanes, code == 0, text)
    b.sessions_end('load')


def killed_client(b):
    for i in range(5):
        p = b.client(4, 60, 64)
        time.sleep(0.3 + random.random())
        p.kill()
        p.communicate()
    b.sessions_end('client killed')


def killed_session(b):
    for i in range(3):
        p = b.client(4, 60, 64)
        time.sleep(0.5 + random.random())
        for pid in sessions(b.server.pid):
            os.kill(pid, signal.SIGKILL)
        code, text = b.finish(p, 30)
        b.check('session killed: the program gets an error', code == 2, text)
    b.sessions_end('session killed')


def killed_server(b):
    """Several times and with several programs: a message cut in half, which UCX never ends, is not frequent."""
    for turn in range(4):
        if turn:
            b.start()
        programs = [b.client(4, 60, 64) for _ in range(4)]
        time.sleep(0.6 + random.random())
        left = children(b.server.pid) + sessions(b.server.pid)
        b.server.kill()
        b.server.wait()
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # it ended by itself when it lost the server or the client
        results = [b.finish(p, 30) for p in programs]
        b.check('server killed: 4 programs get an error', all(r[0] == 2 for r in results),
                ' / '.join(r[1] for r in results if r[0] != 2) or results[0][1])
    p = b.client(1, 0, 1)
    code, text = b.finish(p, 30)
    b.check('no server: the program gets an error', code == 2, text)
    b.start()
    b.sessions_end('server started again')


def stopped(b):
    p = b.client(4, 8, 64)
    for _ in range(3):
        time.sleep(0.4)
        targets = sessions(b.server.pid)
        for pid in targets:
            os.kill(pid, signal.SIGSTOP)
        time.sleep(1.5)
        for pid in targets:
            os.kill(pid, signal.SIGCONT)
    p.send_signal(signal.SIGSTOP)
    time.sleep(2)
    p.send_signal(signal.SIGCONT)
    code, text = b.finish(p, 60)
    b.check('server and client stopped for a while', code == 0, text)


def idle(b):
    code, text = b.finish(b.client(2, 0, 32, 25), 60)
    b.check('25 s without a request', code == 0, text)


def same_addresses(b):
    """Without random addresses client and server place their memory in the same way: that of the device must not be
    where the client has its own. The blocks are large enough to go beyond the libraries of the server."""
    b.server.terminate()
    b.server.wait()
    b.layout = ['setarch', os.uname().machine, '-R']
    b.start()
    for _ in range(2):
        code, text = b.finish(b.client(4, 0, 512), 60)
        b.check('client and server with the same addresses', code == 0 and 'warning' not in text, text)
    b.server.terminate()
    b.server.wait()
    b.layout = []
    b.start()


def nonsense(b):
    if b.args.transport != 'tcp':
        return
    connections = []
    for i in range(40):
        try:
            s = socket.create_connection((b.args.address, b.args.port), 5)
            kind = i % 4
            if kind == 0:
                s.sendall(os.urandom(random.randrange(1, 5000)))
            elif kind == 1:
                s.sendall(b'GET / HTTP/1.1\r\n\r\n')
            elif kind == 2:
                s.sendall(b'\xff' * 64)
            connections.append(s)  # kind 3 says nothing
            if i % 2:
                s.close()
        except OSError:
            pass
    code, text = b.finish(b.client(2, 1, 32), 40)
    b.check('among 40 connections of strangers', code == 0, text)
    b.sessions_end('strangers', 30)
    for s in connections:
        s.close()


def request(name, payload=b'', after=0, order=0):
    """A request of the protocol: see Wire.h and Session.h."""
    head = struct.pack('<IHHQQQ', 0x33535647, len(name), 1 if order else 0, len(payload), after, order)
    mask, total = (1 << 64) - 1, 0x9e3779b97f4a7c15
    for word in struct.unpack('<4Q', head):
        total = ((total ^ word) * 0xff51afd7ed558ccd) & mask
        total ^= total >> 32
    return head + struct.pack('<II', total & 0xffffffff, 0) + name + payload


def joining(session):
    text = session.encode() + b'\0'
    return request(b'gvirtusSession', struct.pack('<QQ', len(text), len(text)) + text + struct.pack('<I', 10))


def session_names():
    with open('/proc/net/unix') as f:
        return [line.split()[-1][1:].split('/')[1:] for line in f if '@gvirtus/' in line]


def strangers(b):
    """Without the key, and with much patience: they must not stop the service, nor the sessions of others."""
    if b.args.transport != 'tcp':
        return

    def call(data=b''):
        s = socket.create_connection((b.args.address, b.args.port), 5)
        s.sendall(data)
        return s
    slow, text, begin = call(), joining('a' * 32), time.time()
    for byte in text:
        try:
            slow.sendall(bytes([byte]))
        except OSError:
            break
        slow.settimeout(1)
        try:
            if slow.recv(1) == b'':
                break
        except socket.timeout:
            pass
        except OSError:
            break
    spent = time.time() - begin
    b.check('one byte a second: dropped in time', 13 < spent < 18, '%.0f s' % spent)

    crowd = [call() for _ in range(300)]
    time.sleep(0.5)
    number = len(sessions(b.server.pid))
    b.check('300 silent connections: a limit', number <= 130, '%d processes' % number)
    code, out = b.finish(b.client(2, 0, 16), 40)
    b.check('300 silent connections: a client is served', code == 0, out)
    for s in crowd:
        s.close()

    before = {name[1] for name in session_names()}
    p = b.client(4, 8, 64)
    mine = [name for name in session_names() if name[1] not in before]
    if b.args.mode != 'none' and mine:
        begin = time.time()
        crowd = [call(joining(mine[0][1])) for _ in range(200)]
        code, out = b.finish(p, 60)
        b.check('200 strangers in the session of a client', code == 0, out)
        # A stranger has 15 s from its connection, and a program that started before them may end in less than 7.
        b.sessions_end('strangers in a session: it ends without them', max(8, 17 - (time.time() - begin)))
        for s in crowd:
            s.close()
    else:
        b.finish(p, 60)


def frozen(b):
    """Clients that stop while they connect: the next ones must not wait for them."""
    begin = time.time()
    b.finish(b.client(1, 0, 1), 40)
    usual = time.time() - begin
    stopped = []
    for i in range(16):
        p = b.launch(1, 0, 1)
        time.sleep(usual * (i + 1) / 16)
        p.send_signal(signal.SIGSTOP)
        stopped.append(p)
    begin = time.time()
    code, out = b.finish(b.client(2, 0, 16), 40)
    spent = time.time() - begin
    b.check('16 clients frozen while they connect', code == 0 and spent < 8, '%.1f s, %s' % (spent, out))
    for p in stopped:
        p.kill()
        p.communicate()
    b.sessions_end('frozen clients', 30)


def one_connection(b):
    """One of the connections of a program is cut, and the others are not: no thread may wait for ever."""
    if b.args.transport != 'tcp':
        return
    for turn in range(4):
        p = b.client(4, 60, 64)
        time.sleep(0.4 + random.random())
        listed = subprocess.run(['ss', '-tnpH', 'state', 'established'], stdout=subprocess.PIPE, universal_newlines=True).stdout
        found = [l.split() for l in listed.split('\n') if 'pid=%d,' % p.pid in l]
        if not found:
            p.kill()
            b.check('one connection cut', False, 'not found')
            return
        victim = int(random.choice(found)[-1].split('fd=')[1].split(')')[0])
        if not cut(p.pid, victim):
            p.kill()
            p.communicate()
            print('       one connection cut: needs the right to open the files of a process, skipped')
            return
        code, out = b.finish(p, 30)
        b.check('one connection cut: the program ends', code == 2, out)
    b.sessions_end('one connection cut')


def cut(pid, descriptor):
    """Shuts a socket of another process down, as a network that resets one connection."""
    libc = ctypes.CDLL(None, use_errno=True)
    process = libc.syscall(434, pid, 0)  # pidfd_open
    mine = libc.syscall(438, process, descriptor, 0) if process >= 0 else -1  # pidfd_getfd
    if mine < 0:
        return False
    socket.socket(fileno=mine).shutdown(socket.SHUT_RDWR)
    return True


def vanished(b):
    """The server is at the other end of a virtual cable, unplugged for a while and then for good."""
    def cable(state):
        subprocess.check_call(b.inside + ['ip', 'link', 'set', 'gv1', state])
        if state == 'up':
            time.sleep(0.1)
    p = b.client(4, 14, 64)
    time.sleep(2)
    cable('down')
    time.sleep(8)
    cable('up')
    code, text = b.finish(p, 60)
    b.check('network absent for 8 s', code == 0, text)
    p, quiet = b.client(4, 300, 64), b.client(1, 0, 16, 300)  # one in the middle of copies, one that waits
    time.sleep(3)
    cable('down')
    begin = time.time()
    code, text = b.finish(p, 100)
    b.check('network gone: the program gets an error', code == 2, text)
    limit = begin + 100
    while len(sessions(b.server.pid)) > b.spare and time.time() < limit:
        time.sleep(0.5)
    left = len(sessions(b.server.pid)) - b.spare
    b.check('network gone: sessions ended', left <= 0, '%d left after %.0f s' % (left, time.time() - begin))
    quiet.kill()
    quiet.communicate()


TESTS = {f.__name__: f for f in (load, killed_client, killed_session, killed_server, stopped, idle, same_addresses, nonsense, strangers, frozen,
                                 one_connection, vanished)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tests', nargs='*', help=', '.join(TESTS))
    parser.add_argument('--home', required=True)
    parser.add_argument('--program', required=True)
    parser.add_argument('--transport', choices=['tcp', 'ib', 'ucx'], default='tcp')
    parser.add_argument('--address', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18777)
    parser.add_argument('--mode', default='none')
    parser.add_argument('--key', default='')
    parser.add_argument('--lanes', type=int, default=4)
    parser.add_argument('--native', default='')
    parser.add_argument('--namespace', type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tests == ['vanished']:
        if 'GVIRTUS_TEST_NAMESPACE' not in os.environ:  # become root of a private network
            if args.transport == 'ib':
                parser.error('vanished needs a transport that can use a virtual cable: tcp or ucx')
            os.environ['GVIRTUS_TEST_NAMESPACE'] = '1'
            if args.transport == 'ucx':  # not around the cable, through an adapter or shared memory
                os.environ.update(UCX_TLS='tcp,self', UCX_SOCKADDR_TLS_PRIORITY='tcp')
            os.execvp('unshare', ['unshare', '-r', '-n'] + OWN_ADAPTERS + [sys.executable] + sys.argv)
        holder = subprocess.Popen(['unshare', '-n', 'sleep', '600'])
        time.sleep(0.5)
        args.namespace, args.address = holder.pid, '10.77.0.1'
        inside = ['nsenter', '-n', '-t', str(holder.pid)]
        for command in (['ip', 'link', 'set', 'lo', 'up'],
                        ['ip', 'link', 'add', 'gv0', 'type', 'veth', 'peer', 'name', 'gv1', 'netns', str(holder.pid)],
                        ['ip', 'addr', 'add', '10.77.0.2/24', 'dev', 'gv0'], ['ip', 'link', 'set', 'gv0', 'up'],
                        inside + ['ip', 'addr', 'add', '10.77.0.1/24', 'dev', 'gv1'],
                        inside + ['ip', 'link', 'set', 'gv1', 'up'], inside + ['ip', 'link', 'set', 'lo', 'up']):
            subprocess.check_call(command)
        time.sleep(1)
    args.home, args.program = os.path.abspath(args.home), os.path.abspath(args.program)
    with tempfile.TemporaryDirectory() as folder:
        b = Bench(args, folder)
        try:
            for name in args.tests or [t for t in TESTS if t != 'vanished']:
                TESTS[name](b)
        finally:
            b.server.terminate()
            b.server.wait()
            if args.namespace:
                holder.kill()
            b.log.seek(0)
            lines = [l for l in b.log if 'INFO' not in l]
            # After a failure everything: the cause is rarely in the last lines.
            print('server: %d warnings\n%s' % (len(lines), ''.join(lines if b.failures else lines[-5:])))
    return 1 if b.failures else 0


if __name__ == '__main__':
    sys.exit(main())
