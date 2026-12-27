/* TritLab's browser decoder reads TDL1 directly. Math uses JS numbers with FP32 array boundaries. */
const DeepNet = (() => {
  const F = Float32Array;
  const ascii = (b) => String.fromCharCode(...b).replace(/\0/g, "");
  const bytes = (s) => Uint8Array.from(atob(s), (x) => x.charCodeAt(0));
  const crcTable = Uint32Array.from({ length: 256 }, (_, n) => {
    for (let j = 0; j < 8; j++) n = (n >>> 1) ^ (n & 1 ? 0xedb88320 : 0);
    return n >>> 0;
  });
  function crc32(b) {
    let c = -1;
    for (let i = 0; i < b.length; i++) {
      if (i >= 20 && i < 24) continue;
      c = (c >>> 8) ^ crcTable[(c ^ b[i]) & 255];
    }
    return ~c >>> 0;
  }
  function half(n) {
    const sign = n & 32768 ? -1 : 1,
      e = (n >>> 10) & 31,
      f = n & 1023;
    if (e === 31) throw Error("非有限权重");
    return sign * (e ? (1 + f / 1024) * 2 ** (e - 15) : f * 2 ** -24);
  }
  function read64(str) {
    const b = bytes(str),
      v = new DataView(b.buffer);
    const arch = ascii(b.slice(4, 8)),
      kind = ascii(b.slice(8, 12)),
      d = v.getUint32(12, true);
    if (
      ascii(b.slice(0, 4)) !== "TDL1" ||
      v.getUint32(16, true) + 24 !== b.length ||
      v.getUint32(20, true) !== crc32(b) ||
      d > 256 ||
      !d
    )
      throw Error("模型文件校验失败");
    let cursor = 24;
    function vector(n, fp32 = false) {
      let a = new F(n);
      if (kind === "FP16" && !fp32)
        for (let i = 0; i < n; i++, cursor += 2) a[i] = half(v.getUint16(cursor, true));
      else for (let i = 0; i < n; i++, cursor += 4) a[i] = v.getFloat32(cursor, true);
      return a;
    }
    function matrix(m, n) {
      const size = m * n;
      if (kind === "FP32" || kind === "FP16") return vector(size);
      const gain = vector(m, true),
        codes = new Int8Array(size),
        w = new F(size);
      if (kind === "T3") {
        for (let i = 0; i < size; ) {
          let word = b[cursor++];
          if (word > 242) throw Error("三值权重损坏");
          for (let j = 0; j < 5 && i < size; j++, i++) {
            codes[i] = (word % 3) - 1;
            word = Math.floor(word / 3);
          }
        }
      } else if (kind === "W8") {
        for (let i = 0; i < size; i++) codes[i] = v.getInt8(cursor++);
      } else if (kind === "W4") {
        for (let i = 0; i < size; i += 2) {
          let a = b[cursor++];
          codes[i] = (a & 15) - 7;
          if (i + 1 < size) codes[i + 1] = (a >>> 4) - 7;
        }
      } else if (kind === "B1") {
        for (let i = 0; i < size; i++) codes[i] = (b[cursor + (i >>> 3)] >>> (i & 7)) & 1 ? 1 : -1;
        cursor += Math.ceil(size / 8);
      } else throw Error("未知格式");
      for (let i = 0; i < size; i++) w[i] = codes[i] * gain[Math.floor(i / n)];
      return w;
    }
    const net = { arch, kind, d };
    if (arch === "gpt") {
      net.pos = vector(d * 64);
      net.tok = vector(d * 65);
      net.blocks = Array.from({ length: 3 }, () => ({
        g1: vector(d),
        b1: vector(d),
        qkv: matrix(3 * d, d),
        proj: matrix(d, d),
        g2: vector(d),
        b2: vector(d),
        up: matrix(4 * d, d),
        down: matrix(d, 4 * d),
      }));
      net.g = vector(d);
      net.b = vector(d);
    } else if (arch === "cnn") {
      let cin = 1;
      net.blocks = [d, d * 2, d * 4, d * 4].map((cout) => {
        const w = matrix(cout, 9 * cin),
          g = vector(cout),
          a = vector(cout),
          m = vector(cout),
          v = vector(cout);
        const layer = { w, g, a, m, v, cin, cout };
        cin = cout;
        return layer;
      });
      net.fc = matrix(10, 9 * cin);
      net.bias = vector(10);
    } else throw Error("不支持的网络");
    if (cursor !== b.length) throw Error("模型尺寸不一致");
    return net;
  }
  function linear(w, x, bias = null) {
    const n = x.length,
      m = w.length / n,
      out = new F(m);
    for (let i = 0, k = 0; i < m; i++) {
      let a = bias ? bias[i] : 0;
      for (let j = 0; j < n; j++) a += x[j] * w[k++];
      out[i] = a;
    }
    return out;
  }
  function norm(x, g, b) {
    const n = x.length,
      out = new F(n);
    let m = 0,
      s = 0;
    for (let i = 0; i < n; i++) m += x[i];
    m /= n;
    for (let i = 0; i < n; i++) s += (x[i] - m) ** 2;
    let k = 1 / Math.sqrt(s / n + 1e-5);
    for (let i = 0; i < n; i++) out[i] = (x[i] - m) * k * g[i] + b[i];
    return out;
  }
  function softmax(z) {
    const high = Math.max(...z);
    let total = 0;
    const a = Array.from(z, (x) => Math.exp(x - high));
    for (const v of a) total += v;
    return a.map((v) => v / total);
  }
  function gelu(x) {
    let a = Math.abs(x) * Math.SQRT1_2,
      t = 1 / (1 + 0.3275911 * a);
    let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return 0.5 * x * (1 + Math.sign(x) * (1 - p * Math.exp(-a * a)));
  }
  function gpt(m, ids) {
    if (!ids.length || ids.length > 64 || ids.some((id) => id < 0 || id >= 65)) throw Error("输入字符超出词表");
    const { d } = m,
      hd = d / 4,
      scale = 1 / Math.sqrt(hd);
    const cache = m.blocks.map(() => []);
    let h;
    for (let t = 0; t < ids.length; t++) {
      h = new F(d);
      for (let j = 0; j < d; j++) h[j] = m.tok[ids[t] * d + j] + m.pos[t * d + j];
      for (let l = 0; l < 3; l++) {
        const b = m.blocks[l],
          qkv = linear(b.qkv, norm(h, b.g1, b.b1)),
          kv = cache[l];
        kv.push(qkv);
        const a = new F(d);
        for (let at = 0; at < d; at += hd) {
          const score = new F(t + 1);
          for (let s = 0; s <= t; s++) {
            let z = 0;
            for (let j = at; j < at + hd; j++) z += qkv[j] * kv[s][d + j];
            score[s] = z * scale;
          }
          const p = softmax(score);
          for (let j = at; j < at + hd; j++) {
            let z = 0;
            for (let s = 0; s <= t; s++) z += p[s] * kv[s][2 * d + j];
            a[j] = z;
          }
        }
        const add = linear(b.proj, a);
        for (let j = 0; j < d; j++) h[j] += add[j];
        const u = linear(b.up, norm(h, b.g2, b.b2));
        for (let j = 0; j < u.length; j++) u[j] = gelu(u[j]);
        const z = linear(b.down, u);
        for (let j = 0; j < d; j++) h[j] += z[j];
      }
    }
    return linear(m.tok, norm(h, m.g, m.b));
  }
  function conv(layer, x, n) {
    const { cin, cout, w, g, a, m, v } = layer;
    const y = new F(cout * n * n);
    // Explicit zero padding in each channel.
    const row = n + 2,
      len = row * row,
      pad = new F(len * cin);
    for (let c = 0; c < cin; c++)
      for (let i = 0; i < n; i++) {
        let idx = c * n * n + i * n;
        pad.set(x.subarray(idx, idx + n), c * len + (i + 1) * row + 1);
      }
    for (let o = 0; o < cout; o++) {
      const gain = g[o] / Math.sqrt(v[o] + 1e-5);
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
          let sum = 0,
            w0 = o * cin * 9;
          for (let c = 0; c < cin; c++) {
            let p = c * len + i * row + j;
            for (let r = 0; r < 3; r++, p += row) {
              sum += w[w0++] * pad[p] + w[w0++] * pad[p + 1] + w[w0++] * pad[p + 2];
            }
          }
          y[o * n * n + i * n + j] = Math.max(0, (sum - m[o]) * gain + a[o]);
        }
    }
    return y;
  }
  function maxPool(x, n) {
    const out = new F(x.length / 4);
    let k = 0;
    for (let c = 0; c < x.length; c += n * n)
      for (let y = 0; y < n; y += 2)
        for (let j = 0; j < n; j += 2) {
          const a = c + y * n + j;
          out[k++] = Math.max(x[a], x[a + 1], x[a + n], x[a + n + 1]);
        }
    return out;
  }
  function cnn(m, pixels) {
    if (pixels.length !== 784) throw Error("图像大小错误");
    let x = F.from(pixels, (z) => (z / 255 - 0.286) / 0.353),
      n = 28;
    for (let i = 0; i < 4; i++) {
      x = conv(m.blocks[i], x, n);
      if (i < 2) {
        x = maxPool(x, n);
        n /= 2;
      }
    }
    const out = new F(4 * m.d * 9);
    let k = 0;
    for (let c = 0; c < x.length; c += 49)
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) {
          let z = 0;
          for (let r = i * 2; r < i * 2 + 3; r++) for (let q = j * 2; q < j * 2 + 3; q++) z += x[c + r * 7 + q];
          out[k++] = z / 9;
        }
    return linear(m.fc, out, m.bias);
  }
  return { bytes, read64, gpt, cnn, softmax };
})();
if (typeof module !== "undefined" && module.exports) module.exports = DeepNet;
