"""What training and generation share: the data, processes of a distributed run, time and the record of a run."""
import hashlib
import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, 'data', 'corpus')
START = time.perf_counter()  # as soon as Python has imported this module: startup is measured from here


def now():
    return time.perf_counter()


def synchronized():
    """The time, once the GPU has finished what it was given."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def text(name):
    """A file of the corpus as a tensor of bytes."""
    with open(os.path.join(CORPUS, name), 'rb') as f:
        return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8)


class Distributed:
    """The place of this process in a run: from the variables of torchrun, or alone.

    A process uses one GPU. Natively it is the LOCAL_RANK-th of those visible; through GVirtuS each process
    connects to its own server, and sees one device.
    """

    def __init__(self, backend):
        self.rank = int(os.environ.get('RANK', 0))
        self.world = int(os.environ.get('WORLD_SIZE', 1))
        self.local = int(os.environ.get('LOCAL_RANK', 0))
        self.backend = backend if self.world > 1 else None
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local % torch.cuda.device_count())
        if self.world > 1:
            dist.init_process_group(backend, device_id=torch.device('cuda', torch.cuda.current_device())
                                    if backend == 'nccl' else None)

    def gather(self, value):
        """The values of all the processes, in the order of their ranks."""
        if self.world == 1:
            return [value]
        out = [None] * self.world
        dist.all_gather_object(out, value)
        return out

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def close(self):
        if self.world > 1:
            dist.destroy_process_group()


def describe(label):
    """How the run happened, without names of machines or paths: the role of the node (NODE_ROLE, given by the
    launcher: gpu-node or cpu-node), whether GVirtuS was in between, and the arguments with files by their names.
    The device name comes from the server when the GPU is remote."""
    return {
        'label': label,
        'node': os.environ.get('NODE_ROLE', 'node'),
        'gvirtus': any('gvirtus' in os.environ.get(v, '') for v in ('LD_PRELOAD', 'GVIRTUS_CONFIG', 'GVIRTUS_BACKEND')),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
        'date': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'argv': [os.path.basename(a) if os.sep in a else a for a in sys.argv[1:]],
    }


def summary(values):
    values = sorted(values)
    return {'median': statistics.median(values), 'minimum': values[0], 'maximum': values[-1], 'count': len(values)}


def digest(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()[:16]


def save(record, path):
    """The record on the standard output, and in path if there is one."""
    line = json.dumps(record)
    print(line, flush=True)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            f.write(line + '\n')
