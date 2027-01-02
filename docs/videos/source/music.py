#!/usr/bin/env python3
"""Background music of the videos, computed from nothing: no samples, no recordings, no work of others.

    python music.py <timeline.json> <output.wav>

Four chords, a pad, a plucked arpeggio, a bass and a light beat. The scenes decide which of them play. The seed is fixed, so
that the same timeline gives the same music.
"""
import json
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

RATE = 44100
CHORDS = [(38, (62, 66, 69, 76)), (35, (62, 66, 71, 73)), (43, (62, 67, 71, 74)), (45, (61, 64, 69, 74))]  # D, Bm, G, A
# For each scene: how much of arpeggio, of bass and of beat.
LEVELS = {'hook': (.5, 0, 0), 'problem': (.5, .5, 0), 'what': (.9, .8, .5), 'uses': (1, 1, .9), 'call': (.7, .8, .5),
          'oneway': (.8, .9, .7), 'lanes': (.9, .9, .8), 'memory': (.8, .8, .6), 'wrappers': (1, 1, .9), 'cost': (.6, .6, .3),
          'apps': (.8, .9, .7), 'story': (.6, .6, .3), 'people': (.6, .6, .2), 'institutions': (.8, .8, .5),
          'close': (.9, .6, 0), 's_hook': (.7, .5, 0), 's_close': (1, .7, .4)}


def hertz(note):
    return 440 * 2 ** ((note - 69) / 12)


def low(x, cut, order=2):
    return sosfilt(butter(order, cut, fs=RATE, output='sos'), x)


def add(track, at, sound, gain, pan=0.0):
    i = int(at * RATE)
    part = track[:, i:i + len(sound)]
    part[0] += sound[:part.shape[1]] * gain * np.sqrt((1 - pan) / 2)
    part[1] += sound[:part.shape[1]] * gain * np.sqrt((1 + pan) / 2)


def pad(note, seconds, random):
    t = np.arange(int(seconds * RATE)) / RATE
    x = sum(np.sin(2 * np.pi * hertz(note) * (1 + d) * k * t + random.uniform(0, 6.28)) / k ** 1.8
            for d in (-.0018, .0021) for k in (1, 2, 3, 4))
    ramp = min(1.4, seconds / 2.5)
    return x * np.minimum(1, t / ramp) * np.minimum(1, (seconds - t) / ramp)


def pluck(note):
    t = np.arange(int(1.6 * RATE)) / RATE
    f = hertz(note)
    return (np.sin(2 * np.pi * f * t + 1.1 * np.exp(-9 * t) * np.sin(4 * np.pi * f * t)) * np.exp(-3.6 * t)
            * np.minimum(1, t / .004))


def bass(note, seconds):
    t = np.arange(int(seconds * RATE)) / RATE
    f = hertz(note)
    return ((np.sin(2 * np.pi * f * t) + .25 * np.sin(4 * np.pi * f * t)) * np.exp(-1.1 * t) * np.minimum(1, t / .012)
            * np.minimum(1, (seconds - t) / .05))


def main():
    with open(sys.argv[1]) as f:
        timeline = json.load(f)
    duration, scenes = timeline['duration'], timeline['scenes']
    random = np.random.default_rng(2009)
    beat = 60 / (104 if timeline['name'] == 'short' else 88)
    track = np.zeros((2, (duration + 4) * RATE))

    def level(at):
        scene = next((s['id'] for s in scenes if at < s['end']), scenes[-1]['id'])
        return LEVELS.get(scene, (.9, .9, .8))
    t = np.arange(int(.35 * RATE)) / RATE
    kick = np.sin(2 * np.pi * (48 * t + 5 * (1 - np.exp(-28 * t)))) * np.exp(-11 * t)
    noise = random.standard_normal(int(.09 * RATE))
    hat = (noise - low(noise, 7000)) * np.exp(-np.arange(len(noise)) / RATE * 60)
    bars = int(duration / (4 * beat)) + 1
    for bar in range(bars):
        root, chord = CHORDS[bar // 2 % 4]
        at = bar * 4 * beat
        if bar % 2 == 0:
            for i, note in enumerate((root + 12,) + chord):
                add(track, at, low(pad(note, 8 * beat + 1.2, random), 1500), .05, (i - 2) * .3)
        for step in range(8):
            now = at + step * beat / 2
            arp, low_end, drums = level(now)
            note = chord[(0, 2, 1, 3, 2, 1, 3, 2)[step]] + (12 if (bar % 4 == 3 and step > 4) else 0)
            add(track, now + random.normal(0, .004), pluck(note), .085 * arp * random.uniform(.75, 1), .5 * np.sin(step * 2 + bar))
            if step in (0, 3, 6):
                add(track, now, bass(root, beat * 1.4), .16 * low_end)
            if step % 4 == 0:
                add(track, now, kick, .2 * drums)
            if step % 2 == 1:
                add(track, now, hat, .035 * drums, .25)
    t = np.arange(int(2.4 * RATE)) / RATE
    for side in range(2):  # Room: noise that decays.
        room = low(random.standard_normal(len(t)), 4200) * np.exp(-2.6 * t)
        room /= np.sqrt(np.sum(room ** 2))
        track[side] += .33 * fftconvolve(track[side], room)[:track.shape[1]]
    track = track[:, :duration * RATE]
    n, out = int(1.5 * RATE), int(3.5 * RATE)
    track[:, :n] *= np.linspace(0, 1, n)
    track[:, -out:] *= np.linspace(1, 0, out) ** 1.5
    sf.write(sys.argv[2], (track / np.abs(track).max() * .8).T, RATE)


if __name__ == '__main__':
    main()
