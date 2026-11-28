// Pure-browser portrait matting, arbitrary-background color decontamination,
// and exact size-limited JPG/PNG export (no backend required).

const MODEL_URL = "./models/modnet.onnx";
const CACHE_NAME = "idphoto-modnet-cache-v1";
const REF_SIZE = 512;

let sessionPromise = null;

function configureOrt() {
  if (typeof ort === "undefined") {
    throw new Error("ONNX Runtime Web 未加载成功，请刷新页面重试");
  }
  ort.env.wasm.wasmPaths = new URL("./vendor/ort/", window.location.href).href;
  // GitHub Pages does not send COOP/COEP headers, so single-threaded SIMD WASM is most reliable
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
}

async function fetchModelBuffer(onProgress) {
  // Try browser Cache API first (available on HTTPS / localhost)
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(MODEL_URL);
      if (cached) {
        if (onProgress) onProgress({ stage: "cache", loaded: 1, total: 1 });
        return await cached.arrayBuffer();
      }
    } catch {
      // Ignore cache access failures in private browsing
    }
  }

  const res = await fetch(MODEL_URL);
  if (!res.ok) {
    throw new Error(`模型下载失败 (HTTP ${res.status})`);
  }

  const total = Number(res.headers.get("content-length")) || 25888640;
  let buffer;

  if (res.body && typeof res.body.getReader === "function") {
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      if (onProgress) onProgress({ stage: "download", loaded, total });
    }
    const merged = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }
    buffer = merged.buffer;
  } else {
    buffer = await res.arrayBuffer();
    if (onProgress) onProgress({ stage: "download", loaded: buffer.byteLength, total: buffer.byteLength });
  }

  // Save to browser Cache API for instant future loads
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        MODEL_URL,
        new Response(buffer.slice(0), {
          headers: { "Content-Type": "application/octet-stream" },
        })
      );
    } catch {
      // Ignore quota / private-mode errors
    }
  }

  return buffer;
}

export async function ensureModelLoaded(onProgress) {
  if (sessionPromise) return sessionPromise;
  sessionPromise = (async () => {
    configureOrt();
    const modelBuffer = await fetchModelBuffer(onProgress);
    if (onProgress) onProgress({ stage: "init", loaded: 1, total: 1 });
    return await ort.InferenceSession.create(modelBuffer, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  })().catch((err) => {
    sessionPromise = null;
    throw err;
  });
  return sessionPromise;
}

export function isModelReady() {
  return sessionPromise !== null;
}

function bilinearResizeAlpha(src, sw, sh, dw, dh) {
  const dst = new Float32Array(dw * dh);
  const xRatio = sw / dw;
  const yRatio = sh / dh;

  for (let y = 0; y < dh; y++) {
    const sy = (y + 0.5) * yRatio - 0.5;
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(sy)));
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = Math.max(0, Math.min(1, sy - y0));
    const fy1 = 1 - fy;
    const row0 = y0 * sw;
    const row1 = y1 * sw;
    const outRow = y * dw;

    for (let x = 0; x < dw; x++) {
      const sx = (x + 0.5) * xRatio - 0.5;
      const x0 = Math.max(0, Math.min(sw - 1, Math.floor(sx)));
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = Math.max(0, Math.min(1, sx - x0));

      const v00 = src[row0 + x0];
      const v10 = src[row0 + x1];
      const v01 = src[row1 + x0];
      const v11 = src[row1 + x1];

      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      let val = top * fy1 + bot * fy;
      if (val < 0) val = 0;
      else if (val > 1) val = 1;
      dst[outRow + x] = val;
    }
  }
  return dst;
}

/**
 * Multi-pass neighborhood diffusion of colors from a seed mask into unknown pixels.
 * Runs quickly in pure JS and works for both uniform and complex backgrounds.
 */
function propagateColor(origRgb, seedMask, w, h, passes) {
  const n = w * h;
  let rA = new Float32Array(n);
  let gA = new Float32Array(n);
  let bA = new Float32Array(n);
  let wA = new Float32Array(n);

  let rB = new Float32Array(n);
  let gB = new Float32Array(n);
  let bB = new Float32Array(n);
  let wB = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    if (seedMask[i]) {
      const p = i * 3;
      rA[i] = origRgb[p];
      gA[i] = origRgb[p + 1];
      bA[i] = origRgb[p + 2];
      wA[i] = 1.0;
    }
  }

  for (let pass = 0; pass < passes; pass++) {
    for (let y = 0; y < h; y++) {
      const yTop = y > 0 ? y - 1 : y;
      const yBot = y < h - 1 ? y + 1 : y;
      const row = y * w;
      const rowT = yTop * w;
      const rowB = yBot * w;

      for (let x = 0; x < w; x++) {
        const idx = row + x;
        if (seedMask[idx]) {
          rB[idx] = rA[idx];
          gB[idx] = gA[idx];
          bB[idx] = bA[idx];
          wB[idx] = 1.0;
          continue;
        }

        const xL = x > 0 ? x - 1 : x;
        const xR = x < w - 1 ? x + 1 : x;

        let sr = 0, sg = 0, sb = 0, sw = 0;
        const neighbors = [
          rowT + xL, rowT + x, rowT + xR,
          row + xL,  idx,      row + xR,
          rowB + xL, rowB + x, rowB + xR,
        ];
        for (let k = 0; k < 9; k++) {
          const ni = neighbors[k];
          const nw = wA[ni];
          if (nw > 0) {
            sr += rA[ni] * nw;
            sg += gA[ni] * nw;
            sb += bA[ni] * nw;
            sw += nw;
          }
        }
        if (sw > 0) {
          rB[idx] = sr / sw;
          gB[idx] = sg / sw;
          bB[idx] = sb / sw;
          wB[idx] = Math.min(1.0, sw / 4.0);
        } else {
          wB[idx] = 0;
        }
      }
    }
    // Swap buffers
    let tmp;
    tmp = rA; rA = rB; rB = tmp;
    tmp = gA; gA = gB; gB = tmp;
    tmp = bA; bA = bB; bB = tmp;
    tmp = wA; wA = wB; wB = tmp;
  }

  return { r: rA, g: gA, b: bA, w: wA };
}

function decontaminateForeground(origRgb, alphaRaw, w, h) {
  const n = w * h;
  const alpha = new Float32Array(alphaRaw);
  const fgHigh = new Uint8Array(n);
  const fgSure = new Uint8Array(n);
  const bgSure = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    let a = alpha[i];
    if (a < 0.015) a = 0.0;
    alpha[i] = a;
    if (a >= 0.96) fgHigh[i] = 1;
    if (a <= 0.02) bgSure[i] = 1;
  }

  // Erode fgHigh by 1px (preserving bottom/left/right frame edges)
  let fgSureCount = 0;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      if (!fgHigh[idx]) continue;
      const topOk = y === 0 ? fgHigh[idx] : fgHigh[idx - w];
      const botOk = y === h - 1 ? 1 : fgHigh[idx + w];
      const leftOk = x === 0 ? 1 : fgHigh[idx - 1];
      const rightOk = x === w - 1 ? 1 : fgHigh[idx + 1];
      if (topOk && botOk && leftOk && rightOk) {
        fgSure[idx] = 1;
        fgSureCount++;
      }
    }
  }
  if (fgSureCount === 0) {
    fgSure.set(fgHigh);
  }

  for (let i = 0; i < n; i++) {
    if (fgSure[i]) alpha[i] = 1.0;
    else if (bgSure[i]) alpha[i] = 0.0;
  }

  const passes = Math.max(10, Math.min(22, Math.round(Math.min(w, h) / 48)));
  const fgProp = propagateColor(origRgb, fgSure, w, h, passes);
  const bgProp = propagateColor(origRgb, bgSure, w, h, passes);

  const fgClean = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const p = i * 3;
    const r0 = origRgb[p];
    const g0 = origRgb[p + 1];
    const b0 = origRgb[p + 2];

    if (fgSure[i]) {
      fgClean[p] = r0;
      fgClean[p + 1] = g0;
      fgClean[p + 2] = b0;
      continue;
    }

    const a = alpha[i];
    if (a <= 0.0) {
      fgClean[p] = fgProp.w[i] > 0 ? fgProp.r[i] : r0;
      fgClean[p + 1] = fgProp.w[i] > 0 ? fgProp.g[i] : g0;
      fgClean[p + 2] = fgProp.w[i] > 0 ? fgProp.b[i] : b0;
      continue;
    }

    const feR = fgProp.w[i] > 0 ? fgProp.r[i] : r0;
    const feG = fgProp.w[i] > 0 ? fgProp.g[i] : g0;
    const feB = fgProp.w[i] > 0 ? fgProp.b[i] : b0;

    if (bgProp.w[i] > 0) {
      const aSafe = Math.max(a, 0.08);
      const oneMinusA = 1.0 - a;
      const fsR = Math.max(0, Math.min(255, (r0 - oneMinusA * bgProp.r[i]) / aSafe));
      const fsG = Math.max(0, Math.min(255, (g0 - oneMinusA * bgProp.g[i]) / aSafe));
      const fsB = Math.max(0, Math.min(255, (b0 - oneMinusA * bgProp.b[i]) / aSafe));

      const t = Math.max(0, Math.min(1, (a - 0.35) / 0.60));
      const wSolved = t * t;
      const wEst = 1.0 - wSolved;
      fgClean[p] = wSolved * fsR + wEst * feR;
      fgClean[p + 1] = wSolved * fsG + wEst * feG;
      fgClean[p + 2] = wSolved * fsB + wEst * feB;
    } else {
      fgClean[p] = feR;
      fgClean[p + 1] = feG;
      fgClean[p + 2] = feB;
    }
  }

  return { fgClean, alpha, fgSure };
}

async function decodeImageFile(file) {
  if (typeof createImageBitmap === "function") {
    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      return {
        source: bitmap,
        width: bitmap.width,
        height: bitmap.height,
        cleanup: () => bitmap.close(),
      };
    } catch {
      // Fallback to HTMLImageElement below
    }
  }
  const url = URL.createObjectURL(file);
  const img = await new Promise((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("图片解码失败，请确认文件未损坏"));
    el.src = url;
  });
  return {
    source: img,
    width: img.naturalWidth,
    height: img.naturalHeight,
    cleanup: () => URL.revokeObjectURL(url),
  };
}

export async function processPortraitFile(file, onProgress) {
  const t0 = performance.now();
  const session = await ensureModelLoaded(onProgress);

  if (onProgress) onProgress({ stage: "infer" });
  const decoded = await decodeImageFile(file);

  try {
    const w = decoded.width;
    const h = decoded.height;

    // Extract original RGB at full resolution
    const origCanvas = document.createElement("canvas");
    origCanvas.width = w;
    origCanvas.height = h;
    const origCtx = origCanvas.getContext("2d", { willReadFrequently: true });
    origCtx.drawImage(decoded.source, 0, 0, w, h);
    const origImageData = origCtx.getImageData(0, 0, w, h);
    const rgba = origImageData.data;

    const origRgb = new Float32Array(w * h * 3);
    for (let i = 0, p = 0, q = 0; i < w * h; i++, p += 3, q += 4) {
      origRgb[p] = rgba[q];
      origRgb[p + 1] = rgba[q + 1];
      origRgb[p + 2] = rgba[q + 2];
    }

    // Prepare MODNet input (aspect-preserving multiple of 32 around 512px)
    let rw, rh;
    if (Math.max(w, h) >= REF_SIZE) {
      if (w >= h) {
        rw = REF_SIZE;
        rh = Math.round((h / w) * REF_SIZE);
      } else {
        rh = REF_SIZE;
        rw = Math.round((w / h) * REF_SIZE);
      }
    } else {
      rw = w;
      rh = h;
    }
    rw = Math.max(32, Math.floor(rw / 32) * 32);
    rh = Math.max(32, Math.floor(rh / 32) * 32);

    const inCanvas = document.createElement("canvas");
    inCanvas.width = rw;
    inCanvas.height = rh;
    const inCtx = inCanvas.getContext("2d", { willReadFrequently: true });
    inCtx.imageSmoothingEnabled = true;
    inCtx.imageSmoothingQuality = "high";
    inCtx.drawImage(origCanvas, 0, 0, rw, rh);
    const inData = inCtx.getImageData(0, 0, rw, rh).data;

    const plane = rw * rh;
    const inputTensorData = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      const q = i * 4;
      inputTensorData[i] = (inData[q] / 255.0 - 0.5) / 0.5;
      inputTensorData[plane + i] = (inData[q + 1] / 255.0 - 0.5) / 0.5;
      inputTensorData[2 * plane + i] = (inData[q + 2] / 255.0 - 0.5) / 0.5;
    }

    const inputName = session.inputNames[0];
    const inputTensor = new ort.Tensor("float32", inputTensorData, [1, 3, rh, rw]);
    const outputs = await session.run({ [inputName]: inputTensor });
    const outTensor = outputs[session.outputNames[0]];
    const alphaSmall = outTensor.data;

    if (onProgress) onProgress({ stage: "decontaminate" });
    // Yield one frame so UI updates smoothly
    await new Promise((r) => setTimeout(r, 0));

    const alphaFull = bilinearResizeAlpha(alphaSmall, rw, rh, w, h);
    const { fgClean, alpha, fgSure } = decontaminateForeground(origRgb, alphaFull, w, h);

    // Compute foreground bounding box (head top, bottom, horizontal center) for smart ID-photo framing
    let minX = w, maxX = 0, minY = h, maxY = 0;
    let foundFg = false;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        if (alpha[row + x] > 0.35) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          foundFg = true;
        }
      }
    }
    const bbox = foundFg
      ? { minX: minX / w, maxX: maxX / w, minY: minY / h, maxY: maxY / h }
      : { minX: 0.15, maxX: 0.85, minY: 0.08, maxY: 1.0 };

    // Build preview cutout PNG URL & original URL
    const cutCanvas = document.createElement("canvas");
    cutCanvas.width = w;
    cutCanvas.height = h;
    const cutCtx = cutCanvas.getContext("2d");
    const cutImgData = cutCtx.createImageData(w, h);
    const cd = cutImgData.data;
    for (let i = 0, p = 0, q = 0; i < w * h; i++, p += 3, q += 4) {
      cd[q] = Math.round(Math.max(0, Math.min(255, fgClean[p])));
      cd[q + 1] = Math.round(Math.max(0, Math.min(255, fgClean[p + 1])));
      cd[q + 2] = Math.round(Math.max(0, Math.min(255, fgClean[p + 2])));
      cd[q + 3] = Math.round(Math.max(0, Math.min(255, alpha[i] * 255.0)));
    }
    cutCtx.putImageData(cutImgData, 0, 0);

    const [cutoutBlob, originalBlob] = await Promise.all([
      canvasToBlob(cutCanvas, "image/png"),
      canvasToBlob(origCanvas, "image/jpeg", 0.92),
    ]);

    const processMs = Math.round(performance.now() - t0);
    const rawName = (file.name || "证件照").replace(/\.[^.]+$/, "") || "证件照";

    return {
      origRgb,
      fgClean,
      alpha,
      fgSure,
      width: w,
      height: h,
      bbox,
      processMs,
      filenameStem: rawName,
      cutoutUrl: URL.createObjectURL(cutoutBlob),
      originalUrl: URL.createObjectURL(originalBlob),
    };
  } finally {
    decoded.cleanup();
  }
}

function parseHexColor(hex) {
  const s = hex.trim().replace(/^#/, "");
  const full = s.length === 3 ? s.split("").map((c) => c + c).join("") : s;
  return [
    parseInt(full.slice(0, 2), 16),
    parseInt(full.slice(2, 4), 16),
    parseInt(full.slice(4, 6), 16),
  ];
}

function renderCompositeCanvas(result, hexColor) {
  const [br, bg, bb] = parseHexColor(hexColor);
  const { origRgb, fgClean, alpha, fgSure, width: w, height: h } = result;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(w, h);
  const d = imgData.data;

  for (let i = 0, p = 0, q = 0; i < w * h; i++, p += 3, q += 4) {
    if (fgSure[i]) {
      d[q] = origRgb[p];
      d[q + 1] = origRgb[p + 1];
      d[q + 2] = origRgb[p + 2];
      d[q + 3] = 255;
    } else {
      const a = alpha[i];
      if (a <= 0.0) {
        d[q] = br;
        d[q + 1] = bg;
        d[q + 2] = bb;
        d[q + 3] = 255;
      } else {
        const inv = 1.0 - a;
        d[q] = Math.round(Math.max(0, Math.min(255, a * fgClean[p] + inv * br)));
        d[q + 1] = Math.round(Math.max(0, Math.min(255, a * fgClean[p + 1] + inv * bg)));
        d[q + 2] = Math.round(Math.max(0, Math.min(255, a * fgClean[p + 2] + inv * bb)));
        d[q + 3] = 255;
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);
  return canvas;
}

function canvasToBlob(canvas, mime, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("导出图片失败"))),
      mime,
      quality
    );
  });
}

async function binarySearchJpeg(canvas, limitBytes, lo, hi) {
  let best = null;
  for (let step = 0; step < 8; step++) {
    const mid = (lo + hi) * 0.5;
    const blob = await canvasToBlob(canvas, "image/jpeg", mid);
    if (blob.size <= limitBytes) {
      best = blob;
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return best;
}

/**
 * Compute default smart framing (zoom, panX, panY) for a target ID-photo aspect ratio.
 */
export function computeSmartCrop(srcW, srcH, targetW, targetH, bbox) {
  if (!targetW || !targetH) {
    return { zoom: 1.0, panX: 0.0, panY: 0.0 };
  }
  const baseScale = Math.max(targetW / srcW, targetH / srcH);
  const drawW = srcW * baseScale;
  const drawH = srcH * baseScale;

  // Center portrait horizontally using bbox center
  const cx = bbox ? (bbox.minX + bbox.maxX) * 0.5 : 0.5;
  let panX = ((0.5 - cx) * drawW) / targetW;
  // Clamp panX gently so image stays well positioned
  const maxPanX = Math.max(0.15, Math.abs(drawW - targetW) / (2 * targetW) + 0.08);
  panX = Math.max(-maxPanX, Math.min(maxPanX, panX));

  // Position top of head around ~9% from top while keeping bottom edge flush when possible
  const headTop = bbox ? bbox.minY : 0.08;
  const desiredHeadY = 0.09 * targetH;
  const centeredTop = (targetH - drawH) * 0.5;
  let desiredTop = desiredHeadY - headTop * drawH;
  // Avoid leaving an empty gap at the bottom if image touches bottom edge
  const minTop = targetH - drawH;
  if (desiredTop > minTop && bbox && bbox.maxY > 0.94) {
    desiredTop = Math.min(desiredTop, minTop);
  }
  const panY = (desiredTop - centeredTop) / targetH;
  return { zoom: 1.0, panX, panY };
}

function renderCroppedCanvas(baseCanvas, hexColor, crop) {
  if (!crop || !crop.targetW || !crop.targetH) {
    return baseCanvas;
  }
  const tw = crop.targetW;
  const th = crop.targetH;
  const zoom = crop.zoom || 1.0;
  const panX = crop.panX || 0.0;
  const panY = crop.panY || 0.0;

  const out = document.createElement("canvas");
  out.width = tw;
  out.height = th;
  const ctx = out.getContext("2d");
  ctx.fillStyle = hexColor;
  ctx.fillRect(0, 0, tw, th);

  const baseScale = Math.max(tw / baseCanvas.width, th / baseCanvas.height);
  const scale = baseScale * zoom;
  const drawW = baseCanvas.width * scale;
  const drawH = baseCanvas.height * scale;
  const left = (tw - drawW) * 0.5 + panX * tw;
  const top = (th - drawH) * 0.5 + panY * th;

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(baseCanvas, left, top, drawW, drawH);
  return out;
}

/**
 * Exact Float32 composite + optional ID-photo crop + optional max_kb size-limited JPEG encoding.
 */
export async function exportResultBlob(result, hexColor, fmt, maxKb = null, crop = null) {
  const fullCanvas = renderCompositeCanvas(result, hexColor);
  const baseCanvas = renderCroppedCanvas(fullCanvas, hexColor, crop);

  if (fmt === "png") {
    const blob = await canvasToBlob(baseCanvas, "image/png");
    return { blob, width: baseCanvas.width, height: baseCanvas.height };
  }

  const hqBlob = await canvasToBlob(baseCanvas, "image/jpeg", 0.98);
  if (!maxKb) {
    return { blob: hqBlob, width: baseCanvas.width, height: baseCanvas.height };
  }

  const limitBytes = maxKb * 1024;
  if (hqBlob.size <= limitBytes) {
    return { blob: hqBlob, width: baseCanvas.width, height: baseCanvas.height };
  }

  // 1. Keep full dimensions, search quality in [0.35, 0.97]
  const lowCheck = await canvasToBlob(baseCanvas, "image/jpeg", 0.35);
  if (lowCheck.size <= limitBytes) {
    const best = (await binarySearchJpeg(baseCanvas, limitBytes, 0.35, 0.97)) || lowCheck;
    return { blob: best, width: baseCanvas.width, height: baseCanvas.height };
  }

  // 2. Smoothly downscale proportionally for tight size limits on huge photos
  let scale = 0.84;
  for (let attempt = 0; attempt < 10; attempt++) {
    const nw = Math.max(120, Math.round(baseCanvas.width * scale));
    const nh = Math.max(120, Math.round(baseCanvas.height * scale));
    const small = document.createElement("canvas");
    small.width = nw;
    small.height = nh;
    const ctx = small.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(baseCanvas, 0, 0, nw, nh);

    const testLow = await canvasToBlob(small, "image/jpeg", 0.58);
    if (testLow.size <= limitBytes) {
      const best = (await binarySearchJpeg(small, limitBytes, 0.58, 0.94)) || testLow;
      return { blob: best, width: nw, height: nh };
    }
    scale *= 0.82;
  }

  const nw = Math.max(120, Math.round(baseCanvas.width * scale));
  const nh = Math.max(120, Math.round(baseCanvas.height * scale));
  const fallback = document.createElement("canvas");
  fallback.width = nw;
  fallback.height = nh;
  fallback.getContext("2d").drawImage(baseCanvas, 0, 0, nw, nh);
  const blob = await canvasToBlob(fallback, "image/jpeg", 0.35);
  return { blob, width: nw, height: nh };
}
