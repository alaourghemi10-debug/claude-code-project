// Writes src/timings.json: the length in seconds of every voice line.
import {execFileSync} from 'node:child_process'; import fs from 'node:fs';
const ep = JSON.parse(fs.readFileSync('src/episodes.json')); const t = {};
for (const {beats} of Object.values(ep)) for (const b of beats) {
  if (b.vo) t[b.vo] = +execFileSync('ffprobe', ['-v','error','-show_entries','format=duration','-of','csv=p=0',`public/${b.vo}.wav`]);
  if (!b.vo && !b.dur) throw new Error('beat needs vo or dur: ' + JSON.stringify(b));
}
fs.writeFileSync('src/timings.json', JSON.stringify(t, null, 1));
