#!/usr/bin/env python3
"""Draws the charts of the README from data/runs.csv, in the style of docs/figures."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "docs", "figures"))
sys.dont_write_bytecode = True

from charts import BLUE, INK, ORANGE, SOFT, Chart  # noqa: E402
from collect import read, value  # noqa: E402

GREEN, VIOLET, GREY = "#00937a", "#9a4fc9", "#9a9a9a"
CPU, NATIVE, LOCAL, NEAR, FAR = GREY, BLUE, ORANGE, GREEN, VIOLET
SMALL, MIDDLE, LARGE = "qwen2.5:1.5b", "qwen2.5:7b", "qwen2.5:32b"
FIGURES = os.path.join(HERE, "figures")


def bars(name, title, unit, ticks, groups, legend, form="%.0f", left=300, width=900):
    """groups: (heading, [(label, color, value)]). What was not measured is left out."""
    groups = [(h, [b for b in bs if b[2] is not None]) for h, bs in groups]
    thick, gap, head, space = 16, 4, 20, 12
    height = 70 + sum(head + len(bs) * (thick + gap) + space for _, bs in groups) + 36
    d = Chart(width, height, title)
    d.text(16, 24, title, 15, INK, bold=True)
    if legend:
        d.legend(16, 48, legend)
    top, bottom, right = 62, height - 36, width - 70
    scale = (right - left) / ticks[-1]
    for t in ticks:
        d.grid(left + t * scale, top, bottom, "%g" % t)
    d.text(right, height - 4, unit, 11, SOFT, "end")
    y = top + 4
    for heading, bs in groups:
        d.text(16, y + 13, heading, 12, INK, bold=True)
        y += head
        for label, color, v in bs:
            d.text(left - 10, y + 12, label, 12, INK, "end")
            d.bar(left, y, max(v * scale, 2), thick, color)
            d.text(left + max(v * scale, 2) + 6, y + 12, form % v, 11, INK)
            y += thick + gap
        y += space
    d.save(os.path.join(FIGURES, name))


def speed(runs, model, name, ticks, far=False):
    v = lambda client, gpu, path, variant="plain": value(runs, client, gpu, path, model, "chat", variant=variant)
    gs = "gpu sampling"
    groups = [
        ("No accelerator", [("Ryzen 9 9900X (workstation 2)", CPU, v("workstation2", "none", "cpu")),
                            ("Cluster node", CPU, v("cluster", "none", "cpu")),
                            ("Apple M4 Max, processor", CPU, v("mac", "none", "cpu"))]),
        ("Apple M4 Max", [("Native, Metal", NATIVE, v("mac", "M4Max", "metal"))]),
        ("Tesla V100 (cluster)", [
            ("Native", NATIVE, v("cluster", "V100", "native")),
            ("GVirtuS, same node", LOCAL, v("cluster", "V100", "local")),
            ("GVirtuS, InfiniBand", NEAR, v("cluster", "V100", "ib")),
            ("GVirtuS, gigabit Ethernet", FAR, v("cluster", "V100", "eth")),
            ("... and sampling on the GPU", FAR, v("cluster", "V100", "eth", gs))]),
        ("RTX 4080 SUPER (workstation 1)", [
            ("Native", NATIVE, v("workstation1", "RTX4080", "native")),
            ("GVirtuS, same machine", LOCAL, v("workstation1", "RTX4080", "local")),
            ("GVirtuS, from workstation 2, gigabit", FAR, v("workstation2", "RTX4080", "lan")),
            ("... and sampling on the GPU", FAR, v("workstation2", "RTX4080", "lan", gs)),
            ("GVirtuS, from the Mac, Internet", FAR, v("mac", "RTX4080", "remote")),
            ("... and sampling on the GPU", FAR, v("mac", "RTX4080", "remote", gs))]),
        ("RTX PRO 6000 (workstation 2)", [
            ("Native", NATIVE, v("workstation2", "RTXPRO6000", "native")),
            ("GVirtuS, same machine", LOCAL, v("workstation2", "RTXPRO6000", "local")),
            ("GVirtuS, from workstation 1, gigabit", FAR, v("workstation1", "RTXPRO6000", "lan")),
            ("... and sampling on the GPU", FAR, v("workstation1", "RTXPRO6000", "lan", gs))])]
    groups = [(h, b) for h, b in groups if any(x[2] is not None for x in b)]
    bars(name, "One chat with %s: tokens per second" % model, "tokens per second", ticks, groups,
         [("Processor", CPU), ("Native GPU", NATIVE), ("GVirtuS, same machine", LOCAL), ("InfiniBand", NEAR),
          ("Ethernet or Internet", FAR)])


def by_size(runs):
    """How much of the native speed is left, as the model grows."""
    groups = []
    for model in (SMALL, MIDDLE, LARGE):
        entries = []
        for path, label, color in (("local", "Same node", LOCAL), ("ib", "InfiniBand", NEAR),
                                   ("eth", "Gigabit Ethernet", FAR)):
            for variant, more in (("plain", ""), ("gpu sampling", ", sampling on the GPU")):
                if variant != "plain" and path != "eth":
                    continue
                v = value(runs, "cluster", "V100", path, model, "chat", variant=variant)
                n = value(runs, "cluster", "V100", "native", model, "chat", variant=variant)
                entries.append((label + more, color, 100 * v / n if v and n else None))
        groups.append((model, entries))
    bars("model-size.svg", "The larger the model, the smaller the cost of distance (Tesla V100)",
         "% of the native speed of the same configuration", range(0, 101, 20), groups,
         [("Same node", LOCAL), ("InfiniBand", NEAR), ("Gigabit Ethernet", FAR)], form="%.0f%%")


def first_token(runs):
    groups = []
    for model in (SMALL, MIDDLE, LARGE):
        v = lambda path, variant="gpu sampling": value(
            runs, "cluster", "V100", path, model, "chat", "first_token_ms", variant, first=2)
        groups.append((model, [
            ("Native", NATIVE, v("native")), ("GVirtuS, same node", LOCAL, v("local")), ("GVirtuS, InfiniBand", NEAR, v("ib")),
            ("GVirtuS, gigabit Ethernet", FAR, v("eth")),
            ("... and no prompt cache", FAR, v("eth", "gpu sampling, no prompt cache"))]))
    top = max(b[2] or 0 for _, bs in groups for b in bs)
    step = next(s for s in (50, 100, 250, 500, 1000) if top / s < 8)
    bars("first-token.svg", "Time to the first token when another conversation was just closed (Tesla V100)", "milliseconds",
         range(0, int(top / step + 1) * step + 1, step), groups,
         [("Native", NATIVE), ("Same node", LOCAL), ("InfiniBand", NEAR), ("Gigabit Ethernet", FAR)])


def main():
    runs = read()
    os.makedirs(FIGURES, exist_ok=True)
    speed(runs, MIDDLE, "chat-7b.svg", range(0, 161, 20))
    speed(runs, SMALL, "chat-1.5b.svg", range(0, 601, 100))
    by_size(runs)
    first_token(runs)


if __name__ == "__main__":
    main()
