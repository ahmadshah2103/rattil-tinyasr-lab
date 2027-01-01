// Writes the Hafs sounds of surah al-Ikhlas, as Rattil's phonetizer reads them at a stop.
import { readFileSync, writeFileSync } from 'node:fs';
import { words, splitBasmala, type Word } from '../../../src/lib/tajweed/text.ts';
import { read } from '../../../src/lib/tajweed/phonetize.ts';
import { SYMBOL_ID, SYMBOLS } from '../../../src/lib/engine/align.ts';

const dest = process.argv[2];
const Q = JSON.parse(readFileSync(new URL('../../../public/data/quran.json', import.meta.url), 'utf8'));
let n = 0;
const start = Q.surahs.map((s: { ayahs: number }) => {
  const a = n;
  n += s.ayahs;
  return a;
});
const verse = (s: number, a: number): Word[] => words(splitBasmala(s, a, Q.text[start[s - 1] + a - 1]).text);
const out: Record<string, unknown> = { symbols: SYMBOLS };
for (const a of [1, 2, 3, 4]) {
  const r = read(verse(112, a));
  out[String(a)] = {
    text: Q.text[start[111] + a - 1],
    ids: r.phones.map((p) => SYMBOL_ID.get(p.s)),
    kinds: r.phones.map((p) => p.kind),
    symbols: r.phones.map((p) => p.s),
  };
}
writeFileSync(dest, JSON.stringify(out));
console.log('wrote', dest);
