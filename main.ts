// Undervisited Radar: rank eligible games (<25,000 visits) by estimated
// probability of reaching 100,000 visits within 30 days.
// Model: trajectory features (recent level, growth slope, damped-growth
// projection, spike/fade shape, favorites/session staying power) plus a
// platform-drift estimate from established games; a ridge model of log
// final visits blended with a logistic breakout model, both fitted on the
// 12 public practice snapshots. List length maximizes expected score
// under the discounted-gain rule; dead weeks (strong negative drift)
// yield an empty list, viral weeks a full ten.
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const KEYS = ['logv','fav','sess','qual','logage','loglvl','loglast1','loglast7','slope','slope_s','vol','na','new','projlog','projfast','projslow','flatlog','needlog','peakshare','postpeak','spike5','spike','growth','rgrowth','lastshare','wmed','wfrac','wdall','wdest','projXmed','slopeXqual','lvlXmed','qualXmed','ageXlvl','slope7','accel','days_since_peak','hinge_v','hinge_d','projXhv','projXhd','favXsess','logsum14','lvl_ratio','slope7Xqual','slope7Xmed'];
const FEW = ['projlog','projfast','projslow','flatlog','qual','spike5','postpeak','slope_s','loglvl','wmed','projXmed','na','vol','logv','fav','sess','growth','rgrowth','needlog','peakshare','lastshare','wdall','wfrac','slope7','accel','slope7Xqual'];
const RW = [0.03121,0.02751,0.01793,0.02236,-0.03122,-0.08838,0.25436,-0.09801,0.10448,-0.00689,0.02738,0.02702,-0.02039,0.13873,0.23178,0.08329,0.08419,0.04565,0.14508,0.00509,-0.01563,-0.21647,-0.07313,-0.15709,-0.03166,-0.01782,-0.02856,-0.00086,0.00119,-0.03015,0.02054,0.02472,0.01268,0.0756,-0.12274,-0.05805,-0.02126,0.01116,-0.00138,0.02401,-0.00105,-0.0273,0.01591,0.11249,-0.00992,0.00964];
const RMU = [3.50054,0.05247,13.89871,-0.0687,3.57277,2.03445,2.05313,2.00853,0.01525,0.01344,0.34294,11.93161,0.26796,-1.02064,-1.06211,-0.9811,-1.10517,3.39214,0.2059,0.71986,0.78776,0.67794,1.22167,0.36369,0.35174,-0.00342,0.47711,0.19832,0.07178,0.01544,0.00067,-0.00743,-0.00246,0.21555,0.01398,0.00591,5.4628,0.0253,0.01471,-0.22384,-0.16493,0.86782,3.06306,-0.74239,0.00237,0.0172];
const RSD = [0.57109,0.02985,7.74814,0.81161,1.58174,0.66572,0.68228,0.65241,0.08694,0.07294,0.26345,4.02776,0.4429,0.64544,0.5817,0.71355,0.53664,1.60973,0.1832,0.20724,1.36701,0.8026,2.21737,1.79796,0.26643,0.1336,0.28406,0.16247,0.14264,0.15831,0.05781,0.28584,0.1084,0.68385,0.14608,0.15904,4.71219,0.04354,0.02604,0.52663,0.34373,0.8429,0.63908,0.39961,0.11264,0.09857];
const LW = [0.23378,0.19541,0.23754,0.05846,0.15671,0.03251,0.57482,0.30779,0.19589,0.22799,0.07665,-0.07266,0.00201,-0.10533,0.26731,0.09813,-0.04819,0.03649,-0.17022,0.00807,0.08942,0.048,0.21736,-0.07058,-0.51597,-0.01287];
const LMU = [-1.02064,-1.06211,-0.9811,-1.10517,-0.0687,0.78776,0.71986,0.01344,2.03445,-0.00342,0.01544,11.93161,0.34294,3.50054,0.05247,13.89871,1.22167,0.36369,3.39214,0.2059,0.35174,0.19832,0.47711,0.01398,0.00591,0.00237];
const LSD = [0.64544,0.5817,0.71355,0.53664,0.81161,1.36701,0.20724,0.07294,0.66572,0.1336,0.15831,4.02776,0.26345,0.57109,0.02985,7.74814,2.21737,1.79796,1.60973,0.1832,0.26643,0.16247,0.28406,0.14608,0.15904,0.11264];

function num(x: any, d = 0): number { const v = Number(x); return Number.isFinite(v) ? v : d; }
function median(a: number[]): number {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}
function sum(a: number[]): number { let t = 0; for (const v of a) t += v; return t; }
function erf(x: number): number {
  const s = x < 0 ? -1 : 1; const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return s * y;
}
function phi(z: number): number { return 0.5 * (1 + erf(z / Math.SQRT2)); }
function project(level: number, slope: number, drift: number, hl: number): number {
  const r0 = Math.min(1.35, Math.exp(Math.max(-0.25, Math.min(0.3, slope))));
  let tot = 0, cur = level;
  for (let t = 0; t < 30; t++) { const r = drift + (r0 - drift) * Math.pow(0.5, t / hl); cur *= r; tot += cur; }
  return tot;
}
function wslope(pairs: [number, number][], n: number): number {
  if (pairs.length < 3) return 0;
  let sw = 0, mx = 0, my = 0;
  const ws = pairs.map(([i]) => Math.pow(0.82, n - 1 - i));
  pairs.forEach(([, x], j) => { sw += ws[j]!; mx += ws[j]! * pairs[j]![0]; my += ws[j]! * Math.log(x); });
  mx /= sw; my /= sw;
  let num2 = 0, den = 0;
  pairs.forEach(([i, x], j) => { num2 += ws[j]! * (i - mx) * (Math.log(x) - my); den += ws[j]! * (i - mx) * (i - mx); });
  return den > 1e-9 ? num2 / den : 0;
}

type Game = { id: string; visits: number; favorites: number; sess: number; age: number; d: number[] };

function parseGames(raw: any): Game[] {
  const out: Game[] = [];
  if (!raw || !Array.isArray(raw.games)) return out;
  for (const g of raw.games) {
    if (!g || typeof g.id !== 'string') continue;
    const d: number[] = Array.isArray(g.daily_visits) ? g.daily_visits.map((x: any) => Math.max(0, num(x))) : [];
    out.push({ id: g.id, visits: num(g.visits), favorites: num(g.favorites), sess: num(g.avg_session_min), age: Math.max(1, num(g.days_since_release, 1)), d });
  }
  return out;
}

function weekFeats(games: Game[]): [number, number, number, number] {
  const est = games.filter((g) => g.visits >= 25000);
  const lrs: number[] = [];
  // Split each series in half (7/7 for the usual 14 counts; the brief's
  // 7-count example splits 3/4) so drift is estimable on short records.
  const half = (g: Game) => Math.max(1, Math.floor(g.d.length / 2));
  for (const g of est) {
    const h = half(g);
    const x = sum(g.d.slice(0, h)), y = sum(g.d.slice(h));
    if (x > 50 && y > 0) lrs.push(Math.log(y / x));
  }
  const med = lrs.length ? median(lrs) : 0;
  const frac = lrs.length ? lrs.filter((r) => r > 0).length / lrs.length : 0.5;
  const ratio = (gs: Game[]) => {
    const a = sum(gs.map((g) => sum(g.d.slice(0, half(g))))), b = sum(gs.map((g) => sum(g.d.slice(half(g)))));
    return a > 0 && b > 0 ? Math.log(b / a) : 0;
  };
  return [med, frac, ratio(games), ratio(est)];
}

function features(g: Game, wf: [number, number, number, number]): Record<string, number> {
  const [med, frac, dall, dest] = wf;
  const d = g.d, v = g.visits, n = d.length;
  const s = sum(d);
  const act: [number, number][] = [];
  d.forEach((x, i) => { if (x > 0) act.push([i, x]); });
  const na = act.length;
  const last3 = sum(d.slice(-3)) / 3;
  const last4 = median(d.slice(-4));
  const last7 = sum(d.slice(-7)) / 7;
  const lvl = Math.max(0.6 * last3 + 0.4 * last4, 0.5);
  let slope = 0, slopeR = 0, vol = 0.3;
  if (na >= 3) {
    const xs = act.map(([i]) => i), ys = act.map(([, x]) => Math.log(x));
    const mx = sum(xs) / na, my = sum(ys) / na;
    let nn = 0, dd = 0;
    xs.forEach((x, j) => { nn += (x - mx) * (ys[j]! - my); dd += (x - mx) * (x - mx); });
    slope = dd > 0 ? nn / dd : 0;
    vol = Math.sqrt(sum(ys.map((y) => (y - my) * (y - my))) / na);
    slopeR = wslope(act, n);
  }
  const shrink = na / (na + 3);
  const slopeS = slopeR * shrink + (med / 7) * (1 - shrink);
  const fav = g.favorites / Math.max(1, v);
  const qual = (fav - 0.06) * 8 + (g.sess - 14) / 12;
  const drift = Math.exp(med / 7);
  const hl = 6 + 10 / (1 + Math.exp(-qual));
  const proj = project(lvl, slopeS, drift, hl);
  const projF = project(lvl, slopeS, drift, 4);
  const projS = project(lvl, slopeS, drift, 25);
  const peak = d.length ? Math.max(...d) : 0;
  const pi = d.indexOf(peak);
  const medD = na ? median(act.map(([, x]) => x)) : 0;
  const after = pi >= 0 ? d.slice(pi + 1) : [];
  const postpeak = after.length && peak ? sum(after) / after.length / peak : 1;
  const last5 = [...d.slice(-5)].sort((a, b) => a - b);
  const spike5 = last5.length > 1 ? last5[last5.length - 1]! / Math.max(1, median(last5.slice(0, -1))) : 1;
  const slope7 = wslope(act.filter(([i]) => i >= n - 7), n);
  const sEarly = wslope(act.filter(([i]) => i < n - 7), n);
  const projlog = Math.log10((v + proj) / 100000);
  const hv = Math.max(0, med - 0.1), hd = Math.max(0, -med - 0.1);
  return {
    logv: Math.log10(v + 1), fav, sess: g.sess, qual, logage: Math.log(g.age),
    loglvl: Math.log10(lvl + 1), loglast1: Math.log10((d[n - 1] ?? 0) + 1), loglast7: Math.log10(last7 + 1),
    slope, slope_s: slopeS, vol, na, new: g.age <= 14 ? 1 : 0,
    projlog, projfast: Math.log10((v + projF) / 100000), projslow: Math.log10((v + projS) / 100000),
    flatlog: Math.log10((v + lvl * 30) / 100000), needlog: Math.log(((100000 - v) / 30) / lvl),
    peakshare: peak / Math.max(1, s), postpeak, spike5: Math.log(spike5), spike: Math.log(peak / Math.max(1, medD)),
    growth: Math.log((sum(d.slice(-7)) + 3) / (sum(d.slice(0, Math.max(1, n - 7))) + 3)),
    rgrowth: n >= 7 ? Math.log((sum(d.slice(-3)) + 3) / (sum(d.slice(n - 7, n - 3)) + 3)) : 0,
    lastshare: sum(d.slice(-3)) / Math.max(1, s),
    wmed: med, wfrac: frac, wdall: dall, wdest: dest,
    projXmed: projlog * med, slopeXqual: slopeS * qual, lvlXmed: Math.log10(lvl + 1) * med, qualXmed: qual * med,
    ageXlvl: (g.age <= 3 ? 1 : 0) * Math.log10(lvl + 1),
    slope7, accel: slope7 - sEarly, days_since_peak: n - 1 - pi,
    hinge_v: hv, hinge_d: hd, projXhv: projlog * hv * 10, projXhd: projlog * hd * 10,
    favXsess: fav * g.sess, logsum14: Math.log10(s + 1),
    lvl_ratio: Math.log((sum(d.slice(-3)) + 3) / (sum(d.slice(-7)) + 3)),
    slope7Xqual: slope7 * qual, slope7Xmed: slope7 * med * 5,
  };
}

function prob(f: Record<string, number>): number {
  let z = 3.93017;
  KEYS.forEach((k, i) => { z += RW[i]! * ((f[k] ?? 0) - RMU[i]!) / RSD[i]!; });
  const pr = phi((z - 5) / 0.27085);
  let lz = -4.28877;
  FEW.forEach((k, i) => { lz += LW[i]! * ((f[k] ?? 0) - LMU[i]!) / LSD[i]!; });
  const pl = 1 / (1 + Math.exp(-lz));
  return Math.pow(Math.max(pr, 0), 0.65) * Math.pow(Math.max(pl, 0), 0.35);
}

function chooseK(ps: number[]): number {
  const cand = ps.slice(0, 12);
  const gains = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));
  const ideals = [0];
  for (let n = 1; n <= 10; n++) ideals.push(ideals[n - 1]! + gains[n - 1]!);
  const tailMean = Math.max(0.05, sum(ps.slice(12, 40)));
  const tail: number[] = [];
  for (let t = 0; t <= 8; t++) tail.push(Math.exp(-tailMean) * Math.pow(tailMean, t) / [1, 1, 2, 6, 24, 120, 720, 5040, 40320][t]!);
  let pEmpty = Math.exp(-tailMean);
  for (const p of ps.slice(0, 40)) pEmpty *= 1 - p;
  const subsets: [number, number[]][] = [];
  for (let mask = 0; mask < (1 << cand.length); mask++) {
    let pr = 1; const hits: number[] = [];
    cand.forEach((p, i) => { if (mask & (1 << i)) { pr *= p; hits.push(i); } else pr *= 1 - p; });
    subsets.push([pr, hits]);
  }
  let bestK = 0, bestE = pEmpty;
  for (let k = 1; k <= 10; k++) {
    let e = 0;
    for (const [pr, hits] of subsets) {
      const g = sum(hits.filter((i) => i < k).map((i) => gains[i]!));
      tail.forEach((tp, t) => { const nn = Math.max(k, Math.min(hits.length + t, 10)); e += pr * tp * (g / ideals[nn]!); });
    }
    if (e > bestE) { bestE = e; bestK = k; }
  }
  return bestK;
}

function rank(games: Game[]): string[] {
  const wf = weekFeats(games);
  const scored = games
    .filter((g) => g.visits < 25000)
    .map((g) => ({ id: g.id, p: prob(features(g, wf)) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const med = wf[0];
  let k: number;
  if (med < -0.115) k = 0;
  else if (med > 0.105) k = 10;
  else k = chooseK(scored.map((s) => s.p));
  return scored.slice(0, Math.min(k, scored.length)).map((s) => s.id);
}

function solveFile(inPath: string, outPath: string): void {
  let picks: string[] = [];
  try {
    const text = readFileSync(inPath, 'utf8').replace(/^﻿/, '');
    picks = rank(parseGames(JSON.parse(text)));
  } catch { picks = []; }
  writeFileSync(outPath, JSON.stringify({ ranked: picks }) + '\n');
}

const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
mkdirSync(outDir, { recursive: true });
const argIn = process.argv[2];
if (argIn) {
  const base = argIn.split('/').pop()!.replace(/\.in$/, '');
  solveFile(argIn, process.argv[3] ?? join(outDir, base + '.out'));
} else if (existsSync(inDir)) {
  const files = readdirSync(inDir).filter((f) => { try { return statSync(join(inDir, f)).isFile(); } catch { return false; } }).sort();
  const ins = files.filter((f) => f.endsWith('.in'));
  for (const f of ins.length ? ins : files) solveFile(join(inDir, f), join(outDir, f.replace(/\.in$/, '') + '.out'));
}
