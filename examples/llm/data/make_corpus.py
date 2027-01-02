#!/usr/bin/env python3
"""Writes the corpus of the example: short stories for children, made from templates.

    python3 make_corpus.py            # corpus/train.txt and corpus/val.txt

The text is generated, not downloaded: it has no licence to check and is the same on every machine, since the
generator is seeded. Its structure (characters who keep their names, places, events in order, dialogue,
endings) is what a small language model learns in a few hundred steps, so that training visibly progresses
and the generated text can be read. The validation stories come from another seed: the model has not seen them.
Stories are separated by a blank line. Any other text file can replace these.
"""
import argparse
import os
import random

NAMES = ['Lily', 'Tom', 'Mia', 'Ben', 'Sara', 'Max', 'Anna', 'Leo', 'Zoe', 'Sam', 'Lucy', 'Jack', 'Emma', 'Finn',
         'Rosa', 'Theo', 'Nina', 'Omar', 'Ivy', 'Hugo', 'Ella', 'Noah', 'Ada', 'Luca', 'Maya', 'Eli', 'Chloe', 'Kai']
ANIMALS = ['cat', 'dog', 'bunny', 'bird', 'fox', 'bear', 'duck', 'mouse', 'frog', 'owl', 'turtle', 'lamb', 'puppy',
           'kitten', 'squirrel', 'pony', 'hedgehog', 'goat']
KINDS = ['little girl', 'little boy', 'girl', 'boy'] + ['little ' + a for a in ANIMALS]
PLACES = [('a small house', 'near the woods'), ('a big farm', 'by the river'), ('a tiny village', 'on a hill'),
          ('a blue house', 'next to the sea'), ('a quiet town', 'under the mountains'), ('a cozy den', 'in the forest'),
          ('a busy city', 'beside the park'), ('an old barn', 'at the end of the road'), ('a warm nest', 'in a tall tree')]
LIKES = ['play in the garden', 'read books', 'run in the grass', 'sing songs', 'paint pictures', 'look at the stars',
         'build towers of blocks', 'jump in puddles', 'help in the kitchen', 'play with a red ball', 'dance in the rain',
         'count the clouds', 'pick flowers', 'swim in the pond', 'climb trees', 'ride a bike']
ADJECTIVES = ['shiny', 'big', 'small', 'old', 'strange', 'pretty', 'soft', 'bright', 'golden', 'tiny', 'heavy', 'round',
              'colorful', 'sparkly', 'broken', 'magic']
THINGS = ['box', 'key', 'stone', 'ball', 'hat', 'map', 'shell', 'bell', 'feather', 'book', 'kite', 'lamp', 'coin',
          'spoon', 'toy car', 'ring', 'jar', 'flower']
SPOTS = ['a bush', 'the bed', 'a big rock', 'the table', 'a pile of leaves', 'the bridge', 'an old tree', 'the sand',
         'the stairs', 'a blanket', 'the fence', 'a flower pot']
FRIENDS = ['mom', 'dad', 'grandma', 'grandpa', 'a friend', 'big sister', 'big brother', 'the teacher', 'a neighbor']
FEELINGS = ['happy', 'sad', 'scared', 'curious', 'excited', 'surprised', 'worried', 'proud', 'sleepy', 'brave']
PROBLEMS = [('it started to rain', 'they found a dry place under a tree'),
            ('the wind blew the {thing} away', 'they ran after it and caught it'),
            ('the {thing} fell into the water', 'they used a long stick to get it back'),
            ('it got dark', 'they followed the light of the moon home'),
            ('the {thing} was stuck', 'they pulled together and it came out'),
            ('a big dog barked at them', 'they stood still and the dog walked away'),
            ('they got lost', 'a kind {animal} showed them the way'),
            ('the {thing} broke in two', 'they fixed it with some glue'),
            ('they were very hungry', 'they shared an apple and some bread')]
MORALS = ['sharing makes everyone happy', 'it is good to be kind', 'friends help each other', 'being brave is not '
          'always easy, but it is worth it', 'you should always say thank you', 'it is fun to try new things',
          'it is good to tell the truth', 'patience brings good things', 'home is the best place of all']
SAYINGS = ['"Look what I found!"', '"What is this?"', '"Can we keep it?"', '"Let us show it to everyone!"',
           '"I have never seen anything like it."', '"Come and see!"', '"Wow, it is so {adj}!"']
ENDINGS = ['That night, {name} went to bed {feeling} and dreamed about the {thing}.',
           'From that day on, {name} and {friend} were the best of friends.',
           '{Name} put the {thing} on a shelf, where everyone could see it.',
           'They laughed and went home for dinner.',
           'And {name} never forgot that day.',
           'The end.']


def story(r):
    name, friend = r.sample(NAMES, 2)
    kind, (home, near) = r.choice(KINDS), r.choice(PLACES)
    adj, thing, spot = r.choice(ADJECTIVES), r.choice(THINGS), r.choice(SPOTS)
    fill = lambda s: s.format(name=name, Name=name, friend=friend, thing=thing, adj=adj, animal=r.choice(ANIMALS),
                              feeling=r.choice(FEELINGS))
    opening = r.choice(['Once upon a time, there was a {kind} named {name}.', 'There once was a {kind} called {name}.',
                        'One sunny morning, a {kind} named {name} woke up early.'])
    habit = r.choice(['Every day, {name} liked to {like}.', 'Most of all, {name} loved to {like}.',
                      '{name} loved to {like} with {family}.'])
    s = [opening.format(kind=kind, name=name),
         '%s lived in %s %s.' % (name, home, near),
         habit.format(name=name, like=r.choice(LIKES), family=r.choice(FRIENDS))]
    s.append('One day, %s found %s %s %s under %s.' % (name, 'an' if adj[0] in 'aeiou' else 'a', adj, thing, spot))
    s.append('%s felt %s. %s said, %s' % (name, r.choice(FEELINGS), name, fill(r.choice(SAYINGS))))
    s.append('%s ran to find %s. "%s, look at this %s!" said %s.' % (name, friend, friend, thing, name))
    if r.random() < 0.7:
        problem, solution = r.choice(PROBLEMS)
        s.append('They played with the %s all afternoon. But then %s.' % (thing, fill(problem)))
        s.append('%s and %s did not give up. In the end, %s.' % (name, friend, fill(solution)))
    else:
        s.append('%s smiled and said, "We can share it. You can have it tomorrow."' % friend)
        s.append('%s thought about it and nodded. "Yes, that is fair."' % name)
    if r.random() < 0.6:
        s.append('%s learned that %s.' % (name, r.choice(MORALS)))
    s.append(fill(r.choice(ENDINGS)))
    return ' '.join(s).replace('  ', ' ')


def write(path, seed, size):
    r, out, n = random.Random(seed), [], 0
    while n < size:
        out.append(story(r))
        n += len(out[-1]) + 2
    with open(path, 'w') as f:
        f.write('\n\n'.join(out) + '\n')
    return len(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train', type=int, default=4 << 20, help='bytes of training text')
    p.add_argument('--val', type=int, default=256 << 10, help='bytes of validation text')
    p.add_argument('--dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'corpus'))
    a = p.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    for name, seed, size in (('train.txt', 1, a.train), ('val.txt', 2, a.val)):
        print('%s: %d stories' % (name, write(os.path.join(a.dir, name), seed, size)))


if __name__ == '__main__':
    main()
