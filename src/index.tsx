import React from 'react';
import {AbsoluteFill, Audio, Composition, Easing, Img, OffthreadVideo, Sequence, Still, continueRender, delayRender, interpolate, random, registerRoot, spring, staticFile, useCurrentFrame, useVideoConfig} from 'remotion';
import '@fontsource/baloo-bhaijaan-2/800.css';
import '@fontsource/baloo-bhaijaan-2/600.css';
import '@fontsource/amiri/700.css';
import episodes from './episodes.json';
import timings from './timings.json';
import mouths from './mouths.json';

const wait = delayRender('fonts');
Promise.all(['800 40px "Baloo Bhaijaan 2"', '600 40px "Baloo Bhaijaan 2"', '700 40px Amiri'].map((f) => document.fonts.load(f, 'بيت النور'))).then(() => continueRender(wait));

type Beat = {vo?: string; hook?: boolean; who?: string; bg: string; cap?: string; tease?: string; chars?: string[]; src?: string; sfx?: string; rain?: boolean; title?: string; sub?: string; ayah?: string; dur?: number; side?: string; flip?: boolean; mood?: string; big?: boolean; gap?: number};
type Id = keyof typeof episodes;
const FPS = 24;
const GOLD = '#FFD45E', NIGHT = '#10233F';
const ui = '"Baloo Bhaijaan 2"';
const SCALE: Record<string, number> = {salim: 0.8, ahmad: 1, maryam: 0.95};
const clamp = {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'} as const;
// Ring of shadows: a round text outline without the spikes of -webkit-text-stroke.
const outline = (w: number, c: string) => Array.from({length: 24}, (_, i) => `${(Math.cos(i * Math.PI / 12) * w).toFixed(1)}px ${(Math.sin(i * Math.PI / 12) * w).toFixed(1)}px 0 ${c}`).join(',');
const beatsOf = (id: Id) => episodes[id].beats as Beat[];
const frames = (b: Beat) => Math.round(((b.vo ? (timings as Record<string, number>)[b.vo] : b.dur!) + (b.vo ? b.gap ?? 0.45 : 0)) * FPS);
const total = (id: Id) => beatsOf(id).reduce((n, b) => n + frames(b), 0);

const Bg: React.FC<{b: Beat; k: number}> = ({b, k}) => {
  const f = useCurrentFrame(); const {durationInFrames: d} = useVideoConfig();
  const s = {width: '100%', height: '100%', objectFit: 'cover', filter: 'contrast(1.07) saturate(1.14)'} as const;
  if (b.bg.endsWith('.mp4')) return <OffthreadVideo muted src={staticFile(b.bg)} style={s} />;
  const a = k % 2 ? [1.32, 1.2] : [1.02, 1.12];
  const zoom = b.hook ? interpolate(f, [0, 9, d], [1.9, 1.25, 1.36], {...clamp, easing: Easing.out(Easing.cubic)}) : interpolate(f, [0, d], a);
  return <Img src={staticFile(b.bg)} style={{...s, scale: zoom, translate: `${interpolate(f, [0, d], k % 2 ? [14, -14] : [-14, 14])}px 0px`}} />;
};
const Rain: React.FC = () => {
  const f = useCurrentFrame(); const {width, height} = useVideoConfig();
  return <AbsoluteFill>{Array.from({length: 130}, (_, i) => {
    const y = (random(`y${i}`) * 1.3 + f * (0.05 + 0.03 * random(`v${i}`))) % 1.3 - 0.15;
    return <div key={i} style={{position: 'absolute', left: random(`x${i}`) * width * 1.1 - y * 90, top: y * height, width: 2.5, height: 60 + 50 * random(`h${i}`), background: 'rgba(205,228,255,.42)', rotate: '8deg'}} />;
  })}<AbsoluteFill style={{background: 'white', opacity: [40, 42, 120, 123].includes(f) ? 0.45 : 0}} /></AbsoluteFill>;
};
// Floating particles: bubbles under water, warm dust motes everywhere else.
const Particles: React.FC<{b: Beat}> = ({b}) => {
  const f = useCurrentFrame(); const {width, height} = useVideoConfig(); const sea = b.bg === 'whale.png';
  return <AbsoluteFill>{Array.from({length: 46}, (_, i) => {
    const r = (s: string) => random(`${s}${i}`), size = (sea ? 8 : 4) + 9 * r('s');
    const y = ((r('y') - f * (0.0006 + 0.0016 * r('v')) * (sea ? 2.5 : 1)) % 1 + 1) % 1;
    return <div key={i} style={{position: 'absolute', left: r('x') * width + Math.sin(f / 30 + i) * 28, top: y * height, width: size, height: size, borderRadius: '50%', opacity: 0.25 + 0.4 * Math.abs(Math.sin(f / 22 + i)), ...(sea ? {border: '2px solid rgba(200,240,255,.9)'} : {background: '#FFE9B0', filter: `blur(${1 + 2 * r('b')}px)`})}} />;
  })}</AbsoluteFill>;
};
const Chars: React.FC<{b: Beat; prev?: Beat}> = ({b, prev}) => {
  const f = useCurrentFrame(); const {fps, width, height} = useVideoConfig(); const tall = height > width;
  const H = 800, hot = /^p\d+\.mp4$/.test(b.bg); // clips named p* are the volcano film: bigger characters, lit by the scene behind them
  return <>{(b.chars ?? []).map((c, i, all) => {
    const inn = prev?.chars?.includes(c) ? 1 : spring({frame: f, fps, config: {damping: 14}});
    const talk = b.who === c; const t = f / fps;
    const lift = talk ? Math.abs(Math.sin(t * 7)) * 13 : Math.sin(t * 2 + i) * 3;
    const mouth = talk ? (mouths as Record<string, string>)[b.vo!][f] ?? '0' : '0';
    const size = b.hook ? 1.9 : b.big ? 1.75 : hot ? 1.3 : 1;
    const slot = hot ? (b.big ? 0.34 : all.length === 2 ? [0.24, 0.72][i] : b.side === 'right' ? 0.7 : 0.3) : b.hook ? 0.5 : tall ? (all.length === 1 ? 0.3 : [0.25, 0.64][i]) : b.side === 'left' ? 0.1 : all.length === 1 ? 0.25 : all.length === 2 ? [0.2, 0.8][i] : [0.17, 0.66, 0.85][i];
    return <Img key={c} src={staticFile(`${c}${c === 'ahmad' ? '' : b.mood ?? ''}_${mouth}.png`)} style={{position: 'absolute', height: H * SCALE[c] * size, left: width * slot, bottom: (b.hook ? -560 : b.big ? -430 : hot ? -120 : -30) + lift - (1 - inn) * 900, translate: '-50% 0', transformOrigin: '50% 100%', rotate: `${talk ? Math.sin(t * 5) * 1.6 : 0}deg`, filter: hot && +b.bg.slice(1, -4) < 8 ? 'brightness(.93) sepia(.16) drop-shadow(0 -4px 7px rgba(255,120,30,.9)) drop-shadow(0 12px 14px rgba(0,0,0,.35))' : 'drop-shadow(0 12px 14px rgba(0,0,0,.35))'}} />;
  })}</>;
};
// clips named q* are the full 3D films: captions sit low, clear of the faces and the mountain
const low = (b: Beat) => /^q\d+\.mp4$/.test(b.bg);
const Caption: React.FC<{b: Beat}> = ({b}) => {
  const f = useCurrentFrame(); const {fps, width, height} = useVideoConfig(); const tall = height > width;
  if (!b.cap) return null;
  // what-if explainer title: white line, yellow line, heavy outline over a soft dark band
  if (b.hook) return <AbsoluteFill style={{background: 'linear-gradient(180deg, rgba(0,0,0,.62), transparent 46%)'}}><div dir="rtl" style={{position: 'absolute', top: tall ? 190 : 60, left: 40, right: 40, textAlign: 'center', fontFamily: ui, fontWeight: 800, fontSize: tall ? 120 : 124, lineHeight: 1.28, textWrap: 'balance', textShadow: outline(9, '#0A0A12')}}>
    {b.cap.split('|').map((line, i) => <div key={i} style={{color: i ? GOLD : 'white', scale: spring({frame: f - i * 9, fps, config: {damping: 12, stiffness: 200}})}}>{line}</div>)}
  </div></AbsoluteFill>;
  // ﷺ is one character but a whole spoken phrase
  const spoken = (p: string) => p.length + (p.includes('ﷺ') ? 16 : 0);
  const parts = b.cap.split('|'), sum = parts.reduce((n, p) => n + spoken(p), 0), d = frames(b) - (b.gap ?? 0.45) * fps;
  let at = 0, cur = 0, start = 0;
  parts.forEach((p, i) => { if (f >= at) { cur = i; start = at; } at += (spoken(p) / sum) * d; });
  const pop = spring({frame: f - start, fps, config: {damping: 15, stiffness: 170}});
  return <div dir="rtl" style={{position: 'absolute', left: tall ? 70 : 200, right: tall ? 70 : 200, ...(low(b) ? {top: b.ayah ? 1430 : 1250} : tall ? {top: 250} : {bottom: 54}), textAlign: 'center'}}>
    <span style={{display: 'inline-block', fontFamily: ui, fontWeight: 800, fontSize: (tall ? 82 : 62), lineHeight: 1.35, color: b.who ? 'white' : GOLD, background: 'rgba(16,35,63,.82)', borderRadius: 34, padding: tall ? '20px 42px 24px' : '8px 40px 12px', scale: 0.9 + 0.1 * pop, opacity: interpolate(pop, [0, 0.4], [0, 1], clamp)}}>{parts[cur].split(/(ﷺ)/).map((w, i) => w === 'ﷺ' ? <span key={i} style={{fontFamily: 'Amiri'}}>ﷺ</span> : w)}</span>
  </div>;
};
const Source: React.FC<{b: Beat}> = ({b}) => {
  const {width, height} = useVideoConfig(); const tall = height > width;
  return b.src ? <div dir="rtl" style={{position: 'absolute', ...(tall ? {top: low(b) && !b.ayah ? 1172 : 176, left: 0, right: 0, textAlign: 'center'} : {top: 44, left: 56}), fontFamily: ui, fontWeight: 600, fontSize: tall ? 38 : 34}}><span style={{background: GOLD, color: NIGHT, borderRadius: 20, padding: '4px 22px 7px'}}>{b.src}</span></div> : null;
};
const Neon: React.FC<{text: string; sub?: string; size: number}> = ({text, sub, size}) => {
  const f = useCurrentFrame(); const on = [3, 4, 8].includes(f) || f > 10 ? 1 : 0.12;
  return <AbsoluteFill dir="rtl" style={{justifyContent: 'center', alignItems: 'center', background: 'rgba(8,16,36,.5)'}}>
    <div style={{fontFamily: ui, fontWeight: 800, fontSize: size, lineHeight: 1.25, color: '#FFF6D8', opacity: on, textShadow: `0 0 12px ${GOLD}, 0 0 38px #FF9D2E, 0 0 90px #FF7A00`}}>{text}</div>
    {sub ? <div style={{fontFamily: ui, fontWeight: 600, fontSize: size * 0.28, color: 'white', opacity: interpolate(f, [14, 24], [0, 1], clamp)}}>{sub}</div> : null}
  </AbsoluteFill>;
};
const BeatView: React.FC<{b: Beat; prev?: Beat; k: number}> = ({b, prev, k}) => {
  const f = useCurrentFrame(); const {width, height} = useVideoConfig(); const cut = prev && prev.bg !== b.bg && !low(b); // 3D film: straight cuts, so picture and speech change together
  return <AbsoluteFill style={{clipPath: cut ? `inset(0 0 0 ${interpolate(f, [0, 10], [100, 0], {...clamp, easing: Easing.bezier(0.3, 0, 0.2, 1)})}%)` : undefined}}>
    <Bg b={b} k={k} />
    {/* colour grade: gentle warm-cool split and a vignette, under the characters so their colours stay true */}
    <AbsoluteFill style={{background: 'linear-gradient(180deg, rgba(40,90,170,.22), rgba(255,160,70,.20))', mixBlendMode: 'soft-light'}} />
    <AbsoluteFill style={{background: 'radial-gradient(ellipse at 50% 48%, transparent 55%, rgba(8,14,30,.42) 110%)'}} />
    {b.rain ? <Rain /> : <Particles b={b} />}
    <Chars b={b} prev={prev} />
    {b.title ? <Neon text={b.title} sub={b.sub} size={230} /> : null}
    {b.ayah ? <AbsoluteFill dir="rtl" style={{justifyContent: b.chars || low(b) ? 'flex-start' : 'center', padding: b.chars ? '380px 80px 0' : low(b) ? '250px 70px 0' : 80, background: low(b) ? 'linear-gradient(180deg, rgba(4,20,40,.78) 45%, transparent 62%)' : 'rgba(4,20,40,.45)'}}><div style={{fontFamily: 'Amiri', fontWeight: 700, fontSize: width > height ? 96 : 104, lineHeight: 1.9, textAlign: 'center', color: '#FFF6D8', opacity: interpolate(f, [4, 20], [0, 1], clamp)}}>{b.ayah}</div></AbsoluteFill> : null}
    {b.tease ? <div dir="rtl" style={{position: 'absolute', top: 210, left: 50, right: 50, textAlign: 'center', fontFamily: ui, fontWeight: 800, fontSize: 124, lineHeight: 1.28, color: 'white', textShadow: outline(9, '#0A0A12'), opacity: interpolate(f, [frames(b) - 6, frames(b)], [1, 0], clamp)}}>{b.tease.split('|').map((line, i) => <div key={i} style={{color: i ? GOLD : 'white'}}>{line}</div>)}</div> : null}
    <Caption b={b} /><Source b={b} />
  </AbsoluteFill>;
};
const Episode: React.FC<{id: Id}> = ({id}) => {
  const {width, height} = useVideoConfig(); const beats = beatsOf(id); let at = 0;
  return <AbsoluteFill style={{background: NIGHT}}>
    {beats.map((b, i) => {
      const from = at; at += frames(b); const last = i === beats.length - 1;
      return <React.Fragment key={i}>
        {/* 10 extra frames keep this picture under the next beat's wipe */}
        <Sequence from={from} durationInFrames={frames(b) + (last ? 0 : 10)}><BeatView b={b} prev={beats[i - 1]} k={i} /></Sequence>
        <Sequence from={from} durationInFrames={frames(b)} layout="none">
          {b.vo ? <Audio src={staticFile(`${b.vo}.wav`)} /> : null}
          {b.sfx ? <Audio src={staticFile(`${b.sfx}.wav`)} volume={(f) => interpolate(f, [0, 8, frames(b) - 12, frames(b)], [0, 1, 1, 0].map((v) => v * (b.src ? 0.35 : 1)), clamp)} /> : null}
        </Sequence>
      </React.Fragment>;
    })}
    <div dir="rtl" style={{position: 'absolute', top: height > width ? 96 : 36, ...(height > width ? {left: 0, right: 0, textAlign: 'center'} : {right: 56}), fontFamily: ui, fontWeight: 800, fontSize: 40, color: 'white', textShadow: '0 2px 8px rgba(0,0,0,.6)'}}>سليم وبيت النور</div>
  </AbsoluteFill>;
};
const Head: React.FC<{c: string; h: number; style?: React.CSSProperties}> = ({c, h, style}) => <Img src={staticFile(`${c}.png`)} style={{height: h, position: 'absolute', filter: 'drop-shadow(0 10px 16px rgba(0,0,0,.4))', ...style}} />;
const Avatar: React.FC = () => <AbsoluteFill style={{background: `radial-gradient(circle at 50% 42%, ${GOLD} 0%, #FF9D2E 48%, #C8501B 100%)`}}><Head c="salim" h={1500} style={{left: 118, top: 70}} /></AbsoluteFill>;
const Banner: React.FC = () => <AbsoluteFill style={{background: NIGHT}}>
  <Img src={staticFile('town.png')} style={{width: '100%', height: '100%', objectFit: 'cover'}} /><AbsoluteFill style={{background: 'rgba(8,16,36,.35)'}} />
  {/* shrunk well inside YouTube's 1546x423 safe area, so an off-centre crop in the phone app still shows it all */}
  <AbsoluteFill style={{scale: 0.68}}>
  <div dir="rtl" style={{position: 'absolute', right: 560, top: 505, width: 800, textAlign: 'center', fontFamily: ui, color: '#FFF6D8'}}><div style={{fontWeight: 800, fontSize: 128, lineHeight: 1.3, whiteSpace: 'nowrap', textShadow: `0 0 14px ${GOLD}, 0 0 50px #FF9D2E`}}>سليم وبيت النور</div><div style={{fontWeight: 600, fontSize: 56}}>قصص الأنبياء وآداب الإسلام للعائلة</div></div>
  <Head c="ahmad" h={1150} style={{left: 500, top: 520}} /><Head c="maryam_0" h={1090} style={{left: 900, top: 540}} /><Head c="salim" h={915} style={{left: 690, top: 742}} />
  </AbsoluteFill>
</AbsoluteFill>;
const Thumb: React.FC = () => <AbsoluteFill><Img src={staticFile('storm.png')} style={{width: '100%', height: '100%', objectFit: 'cover', scale: 1.25, translate: '90px 60px'}} />
  <Head c="salim" h={1000} style={{left: 10, top: 130}} />
  <div dir="rtl" style={{position: 'absolute', right: 40, top: 20, fontFamily: ui, fontWeight: 800, fontSize: 150, lineHeight: 1.2, color: GOLD, textShadow: outline(10, NIGHT)}}>صبر 950 سنة!</div></AbsoluteFill>;

registerRoot(() => <>
  {(Object.keys(episodes) as Id[]).map((id) => <Composition key={id} id={id.replace('_', '-')} component={Episode} defaultProps={{id}} fps={FPS} durationInFrames={total(id)} width={id === 'ep1' ? 1920 : 1080} height={id === 'ep1' ? 1080 : 1920} />)}
  <Still id="avatar" component={Avatar} width={800} height={800} /><Still id="banner" component={Banner} width={2560} height={1440} /><Still id="thumb" component={Thumb} width={1280} height={720} />
</>);
