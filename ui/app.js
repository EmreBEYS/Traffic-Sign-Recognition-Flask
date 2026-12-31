'use strict';
const $ = selector => document.querySelector(selector);
const root = document.documentElement;
const form = $('#upload');
const input = form.elements.image;
const drop = $('#drop');
const theme = $('#theme');
const button = form.querySelector('button');
const errorBox = $('#error');

function setTheme(value) {
  root.dataset.theme = value;
  theme.setAttribute('aria-label', value === 'dark' ? 'Açık temaya geç' : 'Koyu temaya geç');
  drawCharts();
}
theme.onclick = () => {
  setTheme(root.dataset.theme === 'dark' ? 'light' : 'dark');
  try { localStorage.setItem('theme', root.dataset.theme); } catch {}
};

function showPage() {
  const performance = location.hash === '#performans';
  $('#analiz').hidden = performance;
  $('#performans').hidden = !performance;
  document.querySelectorAll('nav a').forEach(a => {
    if ((a.hash === '#performans') === performance) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  if (performance) drawCharts();
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', showPage);

function drawCharts() {
  if ($('#performans').hidden || !$('#history')) return;
  const rows = Array.from($('#history').rows, row => Array.from(row.cells, c => Number(c.textContent)));
  const color = key => getComputedStyle(root).getPropertyValue('--' + key);
  document.querySelectorAll('canvas').forEach((canvas, index) => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    const col = 1 + index * 2;
    const max = index ? rows.reduce((m, r) => Math.max(m, r[col], r[col + 1]), 0.01) * 1.05 : 1;
    const x = i => rows.length === 1 ? w / 2 : 49 + i * (w - 67) / (rows.length - 1);
    const y = v => 18 + (1 - v / max) * (h - 56);
    ctx.font = '12px Segoe UI, sans-serif';
    ctx.fillStyle = color('muted');
    ctx.strokeStyle = color('line');
    for (let i = 0; i <= 4; i++) {
      const v = i * max / 4;
      ctx.fillText(index ? v.toFixed(2) : '%' + (25 * i), 0, y(v) + 4);
      ctx.beginPath(); ctx.moveTo(46, y(v)); ctx.lineTo(w - 10, y(v)); ctx.stroke();
    }
    ctx.textAlign = 'center';
    const stride = Math.max(1, Math.ceil(rows.length / Math.max(1, Math.floor(w / 65))));
    rows.forEach((r, i) => {
      if (i === rows.length - 1 || (i % stride === 0 && rows.length - 1 - i >= stride))
        ctx.fillText(r[0], x(i), h - 18);
    });
    ['teal', 'orange'].forEach((key, j) => {
      ctx.strokeStyle = ctx.fillStyle = color(key);
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      rows.forEach((r, i) => ctx.lineTo(x(i), y(r[col + j])));
      ctx.stroke();
      if (rows.length < 30) rows.forEach((r, i) => {
        ctx.beginPath(); ctx.arc(x(i), y(r[col + j]), 3, 0, 2 * Math.PI); ctx.fill();
      });
    });
  });
}
window.addEventListener('resize', drawCharts);
let initialTheme;
try { initialTheme = localStorage.getItem('theme'); } catch {}
setTheme(initialTheme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
showPage();

// Browsers do not reliably decode PPM. Render a local thumbnail without uploading.
async function ppmPreview(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let pos = 0;
  const token = () => {
    while (pos < bytes.length) {
      if (bytes[pos] === 35) while (pos < bytes.length && bytes[pos] !== 10) pos++;
      else if (bytes[pos] <= 32) pos++;
      else break;
    }
    const start = pos;
    while (bytes[pos] > 32 && bytes[pos] !== 35) pos++;
    if (pos === start || pos - start > 12) throw Error();
    return String.fromCharCode(...bytes.subarray(start, pos));
  };
  const type = token(), width = +token(), height = +token(), max = +token();
  if (!['P3','P6'].includes(type) || ![width, height, max].every(n => Number.isInteger(n) && n > 0)
      || width * height > 12000000 || max > 65535 || bytes[pos] > 32) throw Error();
  pos++;
  const binary = type === 'P6';
  const count = width * height * 3;
  const step = max > 255 ? 2 : 1;
  if (binary && bytes.length - pos < count * step) throw Error();
  const scale = Math.min(1, 360 / Math.max(width, height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.floor(width * scale));
  canvas.height = Math.max(1, Math.floor(height * scale));
  const ctx = canvas.getContext('2d');
  const pixels = ctx.createImageData(canvas.width, canvas.height);
  let next = 0;
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      const src = 3 * (Math.floor(y / scale) * width + Math.floor(x / scale));
      const dst = 4 * (y * canvas.width + x);
      if (!binary) while (next < src) { token(); next++; }
      for (let c = 0; c < 3; c++) {
        const offset = pos + (src + c) * step;
        const value = binary ? (step === 2 ? bytes[offset] * 256 + bytes[offset+1] : bytes[offset]) : +token();
        if (!Number.isInteger(value) || value < 0 || value > max) throw Error();
        pixels.data[dst + c] = value * 255 / max;
        next++;
      }
      pixels.data[dst + 3] = 255;
    }
  }
  ctx.putImageData(pixels, 0, 0);
  return canvas.toDataURL();
}

let previewUrl, sequence = 0;
async function selectFile() {
  const id = ++sequence;
  const file = input.files[0];
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  errorBox.hidden = true;
  $('#preview').hidden = true;
  $('.prompt').hidden = false;
  if ($('#prediction')) $('#prediction').hidden = true;
  $('#empty').hidden = false;
  button.disabled = false;
  button.querySelector('span').textContent = 'Levhayı analiz et';
  if (!file) return;
  if (input.files.length !== 1 || !/\.(jpe?g|png|ppm)$/i.test(file.name)
      || !file.size || file.size > 5 * 1024 * 1024) {
    return reject('Tek bir PNG, JPG veya PPM dosyası seç. Boyut en fazla 5 MiB olabilir.');
  }
  button.disabled = true;
  try {
    const url = /\.ppm$/i.test(file.name) ? await ppmPreview(file) :
      (previewUrl = URL.createObjectURL(file));
    if (id !== sequence) return;
    const img = $('#preview img');
    img.src = url;
    await img.decode();
    if (id !== sequence) return;
    if (img.naturalWidth * img.naturalHeight > 12000000) return reject('Görsel 12 megapikseli aşıyor.');
    $('#filename').textContent = file.name + ' · Değiştir';
    $('#preview').hidden = false;
    $('.prompt').hidden = true;
  } catch {
    if (id === sequence) reject('Önizleme açılamadı. Geçerli bir görsel seç.');
  } finally {
    if (id === sequence) button.disabled = false;
  }
}
function reject(message) {
  input.value = '';
  button.disabled = false;
  errorBox.textContent = message;
  errorBox.hidden = false;
}
input.addEventListener('change', selectFile);
drop.ondragover = e => { e.preventDefault(); drop.classList.add('drag'); };
drop.ondragleave = () => drop.classList.remove('drag');
drop.ondrop = e => {
  e.preventDefault();
  drop.classList.remove('drag');
  input.files = e.dataTransfer.files;
  selectFile();
};

if ($('#prediction')) {
  button.querySelector('span').textContent = 'Yeni görsel seç';
  button.onclick = e => {
    if (!input.files.length) {
      e.preventDefault();
      input.click();
    }
  };
}

form.onsubmit = () => {
  button.disabled = true;
  $('#loading').hidden = false;
  $('#empty').hidden = true;
  if ($('#prediction')) $('#prediction').hidden = true;
  if (matchMedia('(max-width:800px)').matches) $('#sonuc').scrollIntoView({block: 'center'});
};
window.addEventListener('pageshow', () => {
  button.disabled = false;
  if (!errorBox.hidden) errorBox.scrollIntoView({block: 'center'});
  else if ($('#prediction') && !$('#prediction').hidden && !$('#analiz').hidden)
    $('#sonuc').scrollIntoView({block: 'nearest'});
  if (!$('#loading').hidden) {
    $('#loading').hidden = true;
    $('#empty').hidden = false;
  }
});
