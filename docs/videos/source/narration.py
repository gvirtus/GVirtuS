#!/usr/bin/env python3
"""Text of the videos, and its narration: a WAV file, the times of each sentence, and the subtitles.

    python narration.py explained|short <folder of the Kokoro model> <output folder>

The voice is synthetic: Kokoro-82M, a model with the Apache License 2.0, run on this computer by kokoro-onnx.
"""
import json
import os
import re
import sys

# For each video: duration in seconds, speed of the voice, and for each scene its sentences.
SCRIPTS = {
    'explained': (300, 0.97, [
        ('hook', [
            'A graphics processor sits in one machine. The program that needs it often runs in another.',
            'GVirtuS closes that distance. It lets an unmodified CUDA program use a GPU that is somewhere else.',
            'This is what it solves, how it works, and who is behind it.']),
        ('problem', [
            'GPUs are expensive, and each is tied to the computer that holds it.',
            'In a cluster, many nodes have none. A virtual machine, or a container, often cannot reach the one of its host. '
            'A small board at the edge has no room for it.',
            'And a GPU reserved for one program is idle whenever that program does something else.',
            'The usual answers are to move the program, to rewrite it, or to buy more hardware.']),
        ('what', [
            'GVirtuS, the GPU Virtualization Service, takes another way: it separates the program from the device.',
            'The program calls the CUDA libraries, as always. In their place it finds the client libraries of GVirtuS, '
            'with the same names and the same functions.',
            'They send each call to a server next to the GPU, which executes it on the original NVIDIA libraries, '
            'and returns the result.',
            'The source code does not change. And the goal is strict: the output must be that of a native execution.']),
        ('uses', [
            'What is it for? Cluster nodes without accelerators can use those of other nodes.',
            'Virtual machines and containers can compute on a GPU that they cannot see.',
            'Several users can share one device, each in a separate process.',
            'ARM boards, and even a Mac, can run CUDA programs.',
            'One program can use the GPUs of several machines, as if they were in one computer.',
            'And language models can answer on a workstation that has no GPU at all.']),
        ('call', [
            'How does it work? Follow a single call.',
            'The client library encodes the function and its arguments in a message. On the server, a session, '
            'one process for each client, decodes it, and calls the real library.']),
        ('oneway', [
            'Done naively, this would be slow: every call would cross the network, and come back.',
            'So most calls travel one way. They only submit work, and the program goes on. '
            'Only a call whose answer matters waits for it.']),
        ('lanes', [
            'Large copies are cut into parts, which travel on several connections, '
            'while the GPU already receives those that have arrived.']),
        ('memory', [
            'Memory shared by the program and the GPU is kept coherent through the page protection of the operating system.']),
        ('wrappers', [
            'And the wrappers are not written by hand. A generator reads the headers of the installed toolkit, '
            'and writes both sides of about sixteen thousand functions.']),
        ('cost', [
            'What does it cost? That depends on the network.',
            'A call that waits takes about five microseconds more on InfiniBand, '
            'and about one hundred and twenty on gigabit Ethernet.']),
        ('apps', [
            'With the GPU in another node, reached by RDMA, molecular dynamics with LAMMPS took six to nine percent more '
            'than native execution. The simulation of light with MCX, less than one percent.',
            'A language model of thirty-two billion parameters ran at ninety-eight percent of the native speed.',
            'Ordinary Ethernet is another matter. Programs that move data at every step become many times slower. '
            'Those that send little, and compute much, remain practical.']),
        ('story', [
            'The story begins in 2009, at the University of Naples Parthenope, '
            'with a question: how can a virtual machine in a scientific cloud use a GPU?',
            'The first paper was presented at Euro-Par, in 2010.',
            'In the following years GVirtuS reached clusters of ARM processors. Then came the European project RAPID, '
            'and Android devices.',
            'Applications followed, from maps of the sea floor to the cleaning of images.',
            'Later came the edge, unified memory, RDMA, and deep learning. Today, the generated wrappers '
            'cover the libraries of CUDA.']),
        ('people', [
            'The authors of the original design are Giulio Giunta, Raffaele Montella, Giuseppe Agrillo, '
            'and Giuseppe Coviello, who wrote the first implementation.',
            'Many others have contributed to the code since then. These are their names.']),
        ('institutions', [
            'Around Parthenope, universities and research centres took part in the research: '
            'from Naples, Rome and Madrid, to Copenhagen, Belfast and Dublin, to Chicago, Crete, and Abu Dhabi.']),
        ('close', [
            'GVirtuS is free software, with the Apache License. The code, the manuals, and the measurements are on GitHub.',
            'Your program stays here. The GPU can be somewhere else.'])]),
    'short': (54, 1.04, [
        ('s_hook', ['Your program is here.', 'The GPU is over there.']),
        ('s_what', ['GVirtuS connects them. It runs unmodified CUDA programs on a GPU in another machine.']),
        ('s_how', ['Its libraries take the place of those of CUDA, send each call to a server next to the GPU, '
                   'and bring the result back.']),
        ('s_uses', ['It works from cluster nodes, virtual machines, containers, ARM boards, even from a Mac.']),
        ('s_proof', ['Over InfiniBand, a language model of thirty-two billion parameters ran at ninety-eight percent '
                     'of the native speed.', 'Slower networks cost more, and we publish those numbers too.']),
        ('s_story', ['Born in 2009 at the University of Naples Parthenope, it grew with universities and research centres '
                     'of many countries.']),
        ('s_close', ['It is free software. Find GVirtuS on GitHub.'])]),
}

# Names that the rules of the English language would spoil.
SOUNDS = {
    'GVirtuS': 'dʒiː vˈɜːɾuːs', 'CUDA': 'kˈuːdə', 'Parthenope': 'pɑːɹtˈɛnoʊpeɪ', 'Giulio': 'dʒˈuːlioʊ',
    'Giunta': 'dʒˈuːntə', 'Raffaele': 'ɹɑːfɑːˈɛleɪ', 'Montella': 'moʊntˈɛlə', 'Giuseppe': 'dʒuːzˈɛpeɪ',
    'Agrillo': 'ɑːɡɹˈiːloʊ', 'Coviello': 'koʊvjˈɛloʊ',
}
RATE = 24000
LEAD, GAP, TAIL = 0.7, 0.4, 0.7  # Seconds before the first sentence of a scene, between two, and after the last.


def phonemes(voice, text):
    out = ''
    for piece in re.split('(%s)' % '|'.join(SOUNDS), text):
        if piece in SOUNDS:
            out = out.rstrip() + ' ' + SOUNDS[piece]
        elif piece.strip():
            sound = voice.tokenizer.phonemize(piece.strip(), 'en-us')
            out += sound if piece[0] in '.,:;?!' else ' ' + sound
    return out.strip()


def stamp(seconds):
    ms = round(seconds * 1000)
    return '%02d:%02d:%02d,%03d' % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)


def captions(text, start, end, width):
    """Divides a sentence into captions of similar length, preferably after a comma, with a time in proportion to it."""
    words = text.split()
    wanted = len(text) / -(-len(text) // (width - 3))
    best = [(0.0, [])]  # For the first i words: cost and captions of the best division.
    for i in range(1, len(words) + 1):
        options = []
        for j in range(i):
            line = ' '.join(words[j:i])
            if len(line) <= width or j == i - 1:
                cost = (len(line) / wanted - 1) ** 2 + (0 if line[-1] in '.,:;?' else 0.15)
                options.append((best[j][0] + cost, best[j][1] + [line]))
        best.append(min(options))
    lines = best[-1][1]
    total, t, out = sum(map(len, lines)), start, []
    for line in lines:
        length = (end - start) * len(line) / total
        out.append({'start': round(t, 3), 'end': round(t + length, 3), 'text': line})
        t += length
    return out


def main():
    import numpy as np
    import soundfile as sf
    from kokoro_onnx import Kokoro
    name, model, output = sys.argv[1:4]
    target, speed, scenes = SCRIPTS[name]
    voice = Kokoro(os.path.join(model, 'kokoro-v1.0.onnx'), os.path.join(model, 'voices-v1.0.bin'))
    spoken = []
    for scene, sentences in scenes:
        for text in sentences:
            audio, rate = voice.create(phonemes(voice, text), voice='af_heart', speed=speed, is_phonemes=True)
            assert rate == RATE
            loud = np.flatnonzero(np.abs(audio) > 0.01)
            spoken.append(audio[max(loud[0] - 480, 0):loud[-1] + 1900])
    speech = sum(map(len, spoken)) / RATE
    gaps = sum(len(s) - 1 for _, s in scenes) * GAP + len(scenes) * (LEAD + TAIL)
    stretch = (target - speech) / gaps  # The pauses, not the voice, adapt to the wanted duration.
    print('%s: %.1f s of speech, pauses multiplied by %.2f' % (name, speech, stretch))
    if not 0.6 < stretch < 2.2:
        raise SystemExit('the text is too long or too short for %d s' % target)
    track, t, k = np.zeros(target * RATE, np.float32), 0.0, 0
    timeline = {'name': name, 'duration': target, 'scenes': [], 'captions': []}
    for scene, sentences in scenes:
        start, cues = t, []
        t += LEAD * stretch
        for i, text in enumerate(sentences):
            audio = spoken[k]
            at = int(t * RATE)
            part = track[at:at + len(audio)]
            part += audio[:len(part)]
            end = t + len(audio) / RATE
            cues.append([round(t - start, 3), round(end - start, 3)])
            timeline['captions'] += captions(text, t, end, 30 if name == 'short' else 74)
            t, k = end + (GAP * stretch if i + 1 < len(sentences) else TAIL * stretch), k + 1
        timeline['scenes'].append({'id': scene, 'start': round(start, 3), 'end': round(t, 3), 'cues': cues})
    timeline['scenes'][-1]['end'] = target
    sf.write(os.path.join(output, name + '-voice.wav'), track, RATE)
    with open(os.path.join(output, name + '-timeline.json'), 'w') as f:
        json.dump(timeline, f, indent=1)
    with open(os.path.join(output, name + '.srt'), 'w') as f:
        f.write('\n'.join('%d\n%s --> %s\n%s\n' % (i, stamp(c['start']), stamp(c['end']), c['text'])
                          for i, c in enumerate(timeline['captions'], 1)))


if __name__ == '__main__':
    main()
