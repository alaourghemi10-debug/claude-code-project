// Writes src/timings.json (seconds per voice line) and src/mouths.json (one mouth shape 0-3 per video frame).
import {execFileSync} from 'node:child_process'; import fs from 'node:fs';
const ep = JSON.parse(fs.readFileSync('src/episodes.json')); const t = {}, m = {};
const mouth = (f) => {
  const a = execFileSync('ffmpeg', ['-v','error','-i',f,'-ac','1','-ar','12000','-f','f32le','-'], {maxBuffer: 1e8});
  const s = new Float32Array(a.buffer.slice(a.byteOffset, a.byteOffset + a.length)), n = 12000 / 24, r = [];
  for (let i = 0; i < s.length; i += n) r.push(Math.sqrt(s.slice(i, i + n).reduce((x, v) => x + v * v, 0) / n));
  const top = [...r].sort((x, y) => x - y)[Math.floor(r.length * 0.9)];
  return r.map((v) => (v < top * 0.12 ? 0 : v < top * 0.4 ? 1 : v < top * 0.75 ? 2 : 3)).join('');
};
for (const {beats} of Object.values(ep)) for (const b of beats) {
  if (b.who) { m[b.vo] = mouth(`public/${b.vo}.wav`); if (!/0/.test(m[b.vo]) || !/3/.test(m[b.vo])) throw new Error('mouth never moves: ' + b.vo); }
  if (b.vo) t[b.vo] = +execFileSync('ffprobe', ['-v','error','-show_entries','format=duration','-of','csv=p=0',`public/${b.vo}.wav`]);
  if (!b.vo && !b.dur) throw new Error('beat needs vo or dur: ' + JSON.stringify(b));
}
fs.writeFileSync('src/timings.json', JSON.stringify(t, null, 1));
fs.writeFileSync('src/mouths.json', JSON.stringify(m, null, 1));
