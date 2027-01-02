#!/usr/bin/env python3
"""Draws the frames of a video with Chrome, several parts at a time, and joins them with narration and music.

    python render.py explained|short <folder with the files of narration.py and music.py> <output folder>
    python render.py explained <folder> <output folder> --frames 3,40,95     single frames, to look at
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

from playwright.sync_api import sync_playwright

FPS, WORKERS = 30, 6
HERE = os.path.dirname(os.path.abspath(__file__))
LOUDNESS = {'explained': -16, 'short': -14}


def open_page(p, timeline):
    browser = p.chromium.launch(channel='chrome')
    size = (1080, 1920) if timeline['name'] == 'short' else (1920, 1080)
    page = browser.new_page(viewport={'width': size[0], 'height': size[1]})
    page.on('pageerror', lambda e: sys.exit('scenes.html: %s' % e))
    page.goto('file://' + os.path.join(HERE, 'scenes.html'))
    page.evaluate('data => start(data)', timeline)
    page.evaluate('document.fonts.ready')
    page.evaluate('Promise.all([...document.querySelectorAll("image")].map(i => i.decode ? i.decode() : 0))')
    page.wait_for_timeout(500)
    return page


def part(job):
    timeline, first, last, path = job
    encoder = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', str(FPS),
                                '-i', '-', '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
                                '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-threads', '2', '-colorspace', 'bt709',
                                '-color_primaries', 'bt709', '-color_trc', 'bt709', path], stdin=subprocess.PIPE)
    with sync_playwright() as p:
        page = open_page(p, timeline)
        for frame in range(first, last):
            page.evaluate('t => seek(t)', frame / FPS)
            encoder.stdin.write(page.screenshot(type='jpeg', quality=95))
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('ffmpeg failed: ' + path)
    return path


def main():
    name, work, output = sys.argv[1:4]
    with open(os.path.join(work, name + '-timeline.json')) as f:
        timeline = json.load(f)
    if '--frames' in sys.argv:
        with sync_playwright() as p:
            page = open_page(p, timeline)
            for t in sys.argv[sys.argv.index('--frames') + 1].split(','):
                page.evaluate('t => seek(t)', float(t))
                page.screenshot(path=os.path.join(output, '%s-%s.png' % (name, t)))
        return
    frames = timeline['duration'] * FPS
    step = -(-frames // WORKERS)
    jobs = [(timeline, a, min(a + step, frames), os.path.join(work, '%s-%d.mp4' % (name, a // step))) for a in range(0, frames, step)]
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(part, jobs))
    listing = os.path.join(work, name + '-parts.txt')
    with open(listing, 'w') as f:
        f.writelines("file '%s'\n" % os.path.abspath(p) for p in parts)
    voice, music, srt = (os.path.join(work, name + s) for s in ('-voice.wav', '-music.wav', '.srt'))
    # The music goes down while the voice speaks; then the whole is brought to the usual loudness.
    mix = ('[1:a]aresample=48000,pan=stereo|c0=c0|c1=c0,asplit[v][key];[2:a]aresample=48000,volume=0.5[m];'
           '[m][key]sidechaincompress=threshold=0.03:ratio=5:attack=40:release=600[low];'
           '[v][low]amix=inputs=2:normalize=0,loudnorm=I=%d:TP=-1.5:LRA=11,aresample=48000[a]' % LOUDNESS[name])
    result = os.path.join(output, {'explained': 'gvirtus-explained', 'short': 'gvirtus-short'}[name])
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', listing, '-i', voice, '-i', music,
                    '-i', srt, '-filter_complex', mix, '-map', '0:v', '-map', '[a]', '-map', '3:s', '-c:v', 'copy', '-c:a', 'aac',
                    '-b:a', '160k', '-c:s', 'mov_text', '-metadata:s:s:0', 'language=eng', '-metadata:s:a:0', 'language=eng',
                    '-metadata', 'title=GVirtuS', '-t', str(timeline['duration']), '-movflags', '+faststart', result + '.mp4'], check=True)
    os.replace(srt, result + '.srt')


if __name__ == '__main__':
    main()
