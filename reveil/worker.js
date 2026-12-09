/* Écoute d'un mot de réveil avec les modèles libres openWakeWord, dans un fil séparé de la page. */
var mel, emb, cls, pret = false;
var brut = new Float32Array(0), melBuf = [], feats = [];
var file = [], occupe = false;

function ajouter(a, b) { var r = new Float32Array(a.length + b.length); r.set(a); r.set(b, a.length); return r; }

async function init(base, mot) {
  importScripts(base + 'ort.min.js');
  ort.env.wasm.wasmPaths = base;
  ort.env.wasm.numThreads = 1;
  var o = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  mel = await ort.InferenceSession.create('models/melspectrogram.onnx', o);
  emb = await ort.InferenceSession.create('models/embedding_model.onnx', o);
  cls = await ort.InferenceSession.create('models/' + mot + '.onnx', o);
  for (var i = 0; i < 76; i++) melBuf.push(new Float32Array(32).fill(1));
  for (var j = 0; j < 16; j++) feats.push(new Float32Array(96));
  pret = true;
  postMessage({ type: 'pret', simd: !!(ort.env.wasm.simd) });
}

async function traiter(bloc) {
  var t0 = performance.now();
  brut = ajouter(brut, bloc); if (brut.length > 16000) brut = brut.slice(brut.length - 16000);
  var seg = brut.length > 1760 ? brut.slice(brut.length - 1760) : brut;
  var m = (await mel.run({ input: new ort.Tensor('float32', seg, [1, seg.length]) }))[mel.outputNames[0]];
  var n = m.dims[2], d = m.data;
  for (var i = 0; i < n; i++) { var l = new Float32Array(32); for (var k = 0; k < 32; k++) l[k] = d[i * 32 + k] / 10 + 2; melBuf.push(l); }
  if (melBuf.length > 200) melBuf = melBuf.slice(melBuf.length - 200);
  var x = new Float32Array(76 * 32), dep = melBuf.length - 76;
  for (var a = 0; a < 76; a++) x.set(melBuf[dep + a], a * 32);
  var e = (await emb.run({ [emb.inputNames[0]]: new ort.Tensor('float32', x, [1, 76, 32, 1]) }))[emb.outputNames[0]];
  feats.push(Float32Array.from(e.data)); if (feats.length > 16) feats.shift();
  var f = new Float32Array(16 * 96); for (var b = 0; b < 16; b++) f.set(feats[b], b * 96);
  var s = (await cls.run({ [cls.inputNames[0]]: new ort.Tensor('float32', f, [1, 16, 96]) }))[cls.outputNames[0]];
  return { score: s.data[0], ms: performance.now() - t0 };
}

async function vider() {
  if (occupe) return; occupe = true;
  while (file.length) {
    var bloc = file.shift();
    try { var r = await traiter(bloc); postMessage({ type: 'score', score: r.score, ms: r.ms, attente: file.length }); }
    catch (err) { postMessage({ type: 'erreur', message: String(err && err.message || err) }); }
  }
  occupe = false;
}

onmessage = function (ev) {
  var m = ev.data;
  if (m.type === 'init') init(m.base, m.mot).catch(function (err) { postMessage({ type: 'erreur', message: 'Chargement impossible : ' + String(err && err.message || err) }); });
  else if (m.type === 'bloc' && pret) { file.push(m.bloc); vider(); }
};
