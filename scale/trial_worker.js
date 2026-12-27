"use strict";
const T = 64,
  H = 4,
  V = 65;
const single = new Float32Array(1),
  bits = new Uint32Array(single.buffer);
const fhalf = new Float32Array(65536);
for (let u = 0; u < 65536; u++) {
  const v = u & 1023,
    e = (u >> 10) & 31;
  fhalf[u] =
    (u >> 15 ? -1 : 1) *
    (e === 0 ? v * 2 ** -24 : e === 31 ? (v ? NaN : Infinity) : (1 + v / 1024) * 2 ** (e - 15));
}
function ieeeHalf(x) {
  if (Math.f16round) return Math.f16round(x);
  single[0] = x;
  const u = bits[0],
    s = (u >> 16) & 32768,
    mant = u & 8388607,
    e = ((u >>> 23) & 255) - 127;
  if (e > 15) return fhalf[s + 31744 + (mant && e === 128 ? 1 : 0)];
  if (e < -25) return fhalf[s];
  let m = e < -14 ? mant | 8388608 : mant,
    k = e < -14 ? -e - 1 : 13;
  const b = m >> k,
    r = m - (b << k),
    h = 1 << (k - 1);
  const round = r > h || (r === h && b & 1) ? 1 : 0;
  return fhalf[s + (e < -14 ? 0 : (e + 15) << 10) + b + round];
}
function crc32(a) {
  const lut = new Uint32Array(256);
  for (let k = 0; k < 256; k++) {
    let q = k;
    for (let b = 0; b < 8; b++) q = (q >>> 1) ^ (q & 1 ? 0xedb88320 : 0);
    lut[k] = q;
  }
  let x = 0xffffffff;
  for (let i = 0; i < a.length; i++) {
    if (i >= 20 && i < 24) continue;
    x = lut[(x ^ a[i]) & 255] ^ (x >>> 8);
  }
  return (x ^ 0xffffffff) >>> 0;
}
function decode(base64) {
  const raw = atob(base64),
    a = new Uint8Array(raw.length);
  for (let i = 0; i < a.length; i++) a[i] = raw.charCodeAt(i);
  const dv = new DataView(a.buffer),
    d = dv.getUint32(12, true);
  const mode = raw.slice(8, 12).replaceAll("\0", "");
  if (
    raw.slice(0, 8) !== "TDL1gpt\0" ||
    a.length !== dv.getUint32(16, true) + 24 ||
    crc32(a) !== dv.getUint32(20, true) ||
    d % 8 !== 0 ||
    d < 8 ||
    d > 512 ||
    !["FP32", "FP16", "W8", "W4", "T3"].includes(mode)
  )
    throw Error("权重校验失败");
  let cursor = 24;
  const mixed = mode !== "FP32";
  function vector(n, full = false) {
    const f = new Float32Array(n),
      step = mode === "FP16" && !full ? 2 : 4;
    for (let i = 0; i < n; i++, cursor += step)
      f[i] = step === 2 ? fhalf[dv.getUint16(cursor, true)] : dv.getFloat32(cursor, true);
    return f;
  }
  function matrix(rows, cols) {
    const n = rows * cols;
    if (mode === "FP16" || mode === "FP32") return vector(n);
    const g = vector(rows, true),
      w = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let q;
      if (mode === "T3") q = (Math.floor(a[cursor + Math.floor(i / 5)] / [1, 3, 9, 27, 81][i % 5]) % 3) - 1;
      else if (mode === "W4") q = ((a[cursor + (i >> 1)] >> ((i & 1) * 4)) & 15) - 7;
      else q = dv.getInt8(cursor + i);
      w[i] = ieeeHalf(Math.fround(q * g[Math.floor(i / cols)]));
    }
    cursor += Math.ceil(n / (mode === "T3" ? 5 : mode === "W4" ? 2 : 1));
    return w;
  }
  const pos = vector(T * d),
    tok = vector(V * d),
    layers = [];
  for (let i = 0; i < 3; i++)
    layers.push({
      g1: vector(d),
      b1: vector(d),
      qkv: matrix(3 * d, d),
      proj: matrix(d, d),
      g2: vector(d),
      b2: vector(d),
      up: matrix(4 * d, d),
      down: matrix(d, 4 * d),
      kv: new Float32Array(T * d * 2),
    });
  const g = vector(d),
    b = vector(d),
    head = mixed ? tok.map(ieeeHalf) : tok;
  if (cursor !== a.length) throw Error("模型尺寸不一致");
  return { d, mixed, pos, tok, layers, g, b, head, context: [], last: null };
}
function norm(x, g, b) {
  let m = 0,
    v = 0;
  const y = new Float32Array(x.length);
  for (let j = 0; j < x.length; j++) m += x[j];
  m /= x.length;
  for (let j = 0; j < x.length; j++) v += (x[j] - m) ** 2;
  const inv = 1 / Math.sqrt(v / x.length + 1e-5);
  for (let j = 0; j < x.length; j++) y[j] = (x[j] - m) * inv * g[j] + b[j];
  return y;
}
function linear(x, w, mixed) {
  const k = x.length,
    out = new Float32Array(w.length / k);
  if (mixed) for (let i = 0; i < k; i++) x[i] = ieeeHalf(x[i]);
  for (let r = 0; r < out.length; r++) {
    let sum = 0;
    const at = r * k;
    for (let j = 0; j < k; j++) sum += w[at + j] * x[j];
    out[r] = sum;
  }
  return out;
}
function soft(x) {
  let m = -Infinity,
    s = 0;
  for (let i = 0; i < x.length; i++) m = Math.max(m, x[i]);
  for (let i = 0; i < x.length; i++) {
    x[i] = Math.exp(x[i] - m);
    s += x[i];
  }
  for (let i = 0; i < x.length; i++) x[i] /= s;
  return x;
}
function attend(c, kv, d, t) {
  const z = new Float32Array(d),
    hd = d / H;
  kv.set(c.subarray(d), t * d * 2);
  for (let h = 0; h < H; h++) {
    const p = new Float32Array(t + 1),
      o = h * hd;
    for (let k = 0; k <= t; k++) {
      let score = 0;
      for (let j = o; j < o + hd; j++) score += c[j] * kv[k * 2 * d + j];
      p[k] = score / Math.sqrt(hd);
    }
    soft(p);
    for (let j = o; j < o + hd; j++) {
      let v = 0;
      for (let k = 0; k <= t; k++) v += p[k] * kv[(k * 2 + 1) * d + j];
      z[j] = v;
    }
  }
  return z;
}
function gelu(x) {
  const a = Math.abs(x) / Math.SQRT2,
    t = 1 / (1 + 0.3275911 * a);
  const u = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return x * 0.5 * (1 + Math.sign(x) * (1 - u * Math.exp(-a * a)));
}
function token(net, id, t) {
  const d = net.d,
    x = new Float32Array(d),
    mm = (v, w) => linear(v, w, net.mixed);
  for (let j = 0; j < d; j++) x[j] = net.tok[id * d + j] + net.pos[t * d + j];
  for (const l of net.layers) {
    const q = mm(norm(x, l.g1, l.b1), l.qkv);
    const y = mm(attend(q, l.kv, d, t), l.proj);
    for (let j = 0; j < d; j++) x[j] += y[j];
    const u = mm(norm(x, l.g2, l.b2), l.up);
    for (let j = 0; j < u.length; j++) u[j] = gelu(u[j]);
    const z = mm(u, l.down);
    for (let j = 0; j < d; j++) x[j] += z[j];
  }
  return soft(mm(norm(x, net.g, net.b), net.head));
}
function next(net, ids) {
  if (ids.length < 1 || ids.length > 64 || ids.some((i) => i < 0 || i >= V)) throw Error("输入超范围");
  let count = 0;
  while (count < ids.length && ids[count] === net.context[count]) count++;
  if (count === ids.length && count === net.context.length) return net.last;
  count = Math.min(count, ids.length - 1);
  for (; count < ids.length; count++) net.last = token(net, ids[count], count);
  net.context = ids;
  return net.last;
}
let models = {};
self.onmessage = (e) => {
  const { weights, seq, id } = e.data;
  try {
    if (weights) {
      models = {};
      for (const [m, b] of Object.entries(weights)) models[m] = decode(b);
    }
    const answers = {};
    for (const [m, net] of Object.entries(models))
      answers[m] = { d: net.d, probs: Array.from(next(net, seq)) };
    self.postMessage({ id, answers });
  } catch (err) {
    self.postMessage({ id, error: err.message });
  }
};
