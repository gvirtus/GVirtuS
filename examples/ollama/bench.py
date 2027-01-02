#!/usr/bin/env python3
"""Measures a running Ollama server through its HTTP API, and writes a JSON record.

    bench.py --url http://127.0.0.1:11601 --model qwen2.5:7b --label local --out record.json

Three workloads, each with temperature 0 and a fixed seed, so that two servers can be compared token by token:

    chat      a question of a few tokens, a long answer: the speed of generation
    document  a document of about 1400 tokens, a short answer: the speed of reading
    parallel  four questions at the same time: the throughput of a shared server

Every prompt starts with the number of the round: otherwise the cache of llama.cpp would skip what it has already
read, and the speed of reading would mean nothing. Needs only the standard library, Python 3.6 or later.
"""
import argparse
import hashlib
import json
import os
import threading
import time
import urllib.request

QUESTIONS = ["Explain how a graphics processor executes a matrix multiplication.",
             "Describe the history of the city of Naples in chronological order.",
             "Explain how a sailing boat can move against the wind.",
             "Describe how weather forecasts are computed on a cluster."]


def post(url, body, timeout):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


def generate(a, prompt, tokens):
    """One request, in streaming as a chat program does. Times in seconds."""
    body = {"model": a.model, "prompt": prompt, "stream": True, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 1, "num_predict": tokens, "num_ctx": a.context}}
    if a.cpu:
        body["options"]["num_gpu"] = 0
    start, first, text, arrivals = time.time(), None, [], []
    with post(a.url + "/api/generate", body, a.timeout) as answer:
        for line in answer:
            part = json.loads(line.decode())
            if "error" in part:
                raise RuntimeError(part["error"])
            if part.get("response"):
                arrivals.append(time.time())
                first = first or arrivals[0]
                text.append(part["response"])
            if part.get("done"):
                last = part
    text = "".join(text)
    gaps = sorted(1e3 * (y - x) for x, y in zip(arrivals, arrivals[1:]))
    ns = lambda key: last.get(key, 0) / 1e9
    return {"wall_s": time.time() - start, "first_token_s": first - start if first else None,
            "load_s": ns("load_duration"), "prompt_tokens": last.get("prompt_eval_count", 0),
            "prompt_s": ns("prompt_eval_duration"), "tokens": last.get("eval_count", 0), "eval_s": ns("eval_duration"),
            "gap_ms_median": gaps[len(gaps) // 2] if gaps else None,
            "gap_ms_p99": gaps[int(len(gaps) * 0.99)] if gaps else None,
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text}


def unload(a):
    post(a.url + "/api/generate", {"model": a.model, "keep_alive": 0}, 120).read()
    for _ in range(100):
        with urllib.request.urlopen(a.url + "/api/ps", timeout=30) as answer:
            if not json.loads(answer.read().decode()).get("models"):
                return
        time.sleep(0.1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:11434")
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True, help="the path measured: cpu, native, local, ...")
    p.add_argument("--system", default=os.uname()[1].split(".")[0])
    p.add_argument("--gpu", default="")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--first-round", type=int, default=1)
    p.add_argument("--context", type=int, default=2048, help="tokens for each request")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--workloads", default="chat,document,parallel")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--cpu", action="store_true", help="no layer on the GPU, for a Mac, where Metal is always there")
    p.add_argument("--out")
    a = p.parse_args()
    a.url = a.url if "://" in a.url else "http://" + a.url
    document = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "document.txt")).read()

    record = {"label": a.label, "system": a.system, "gpu": a.gpu, "model": a.model, "context": a.context,
              "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
              # Before the work starts: on a shared machine, it tells how busy the others keep the processor.
              "load_average": os.getloadavg()[0], "processors": os.cpu_count(),
              "load": [], "chat": [], "document": [], "parallel": []}
    with urllib.request.urlopen(a.url + "/api/version", timeout=30) as answer:
        record["ollama"] = json.loads(answer.read().decode())["version"]

    unload(a)
    r = generate(a, "Hello.", 1)  # loads the model; the file is in the cache of the system or not, as it happens
    record["load"].append(r["load_s"])
    with urllib.request.urlopen(a.url + "/api/ps", timeout=30) as answer:
        running = json.loads(answer.read().decode())["models"][0]
        record["size"], record["size_vram"] = running["size"], running.get("size_vram", 0)
    if a.label == "cpu" and record["size_vram"] > 0:
        raise SystemExit("the model is on a GPU: this is not a measure of the processor")
    generate(a, "Warm up: count to one hundred.", 32)

    workloads = a.workloads.split(",")
    for i in range(a.first_round, a.first_round + a.rounds):
        if "chat" in workloads:
            record["chat"].append(generate(a, "Round %d. %s" % (i, QUESTIONS[0]), a.tokens))
        if "document" in workloads:
            record["document"].append(generate(
                a, "Round %d. Summarize this document.\n\n%s\n\nSummary:" % (i, document), a.tokens // 4))
    # Last: which request ends first decides which cached prefix the next prompt finds, and with it the last bits of the
    # numbers. After a parallel round two native runs can give different texts too.
    for i in range(a.first_round, a.first_round + a.rounds):
        if "parallel" in workloads:
            results = [None] * len(QUESTIONS)

            def ask(k):
                results[k] = generate(a, "Round %d. %s" % (i, QUESTIONS[k]), a.tokens)
            threads = [threading.Thread(target=ask, args=(k,)) for k in range(len(QUESTIONS))]
            start = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.time() - start
            if None in results:
                raise SystemExit("a parallel request failed")
            record["parallel"].append({"wall_s": wall, "tokens": sum(r["tokens"] for r in results),
                                       "requests": results})

    if a.out:
        with open(a.out, "w") as f:
            json.dump(record, f, indent=1)
    rate = lambda rs, n, s: " ".join("%.1f" % (r[n] / r[s]) for r in rs if r[s])
    print("%s %s %s: load %.2f s | chat %s tok/s, first %s ms | reading %s tok/s | parallel %s tok/s | vram %d MiB" % (
        a.system, a.label, a.model, record["load"][0], rate(record["chat"], "tokens", "eval_s"),
        " ".join("%.0f" % (1e3 * r["first_token_s"]) for r in record["chat"]),
        rate(record["document"], "prompt_tokens", "prompt_s"), rate(record["parallel"], "tokens", "wall_s"),
        record["size_vram"] >> 20))


if __name__ == "__main__":
    main()
