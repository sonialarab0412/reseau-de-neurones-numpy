// Le même calcul que Reseau.avant() en Python, dans le navigateur.
const COUCHES = window.MODELE.map(c => {
  const octets = atob(c.poids), W = new Float32Array(octets.length);
  for (let i = 0; i < octets.length; i++) W[i] = (octets.charCodeAt(i) << 24 >> 24) * c.echelle;
  return { ...c, W };
});

// Renvoie les activations de chaque couche ; la dernière contient les 10 probabilités.
function predire(pixels) {
  const activations = [pixels];
  COUCHES.forEach((c, n) => {
    const x = activations[n], z = Float32Array.from(c.biais);
    for (let i = 0; i < c.entrees; i++) {
      if (x[i]) for (let j = 0; j < c.sorties; j++) z[j] += x[i] * c.W[i * c.sorties + j];
    }
    if (n < COUCHES.length - 1) activations.push(z.map(v => Math.max(v, 0)));
    else {
      const max = Math.max(...z), e = Array.from(z, v => Math.exp(v - max)), total = e.reduce((a, b) => a + b);
      activations.push(e.map(v => v / total));
    }
  });
  return activations;
}

// Met le dessin au format de MNIST : chiffre dans un carré de 20 x 20, centré sur son centre de masse dans 28 x 28.
function preparer(ctx) {
  const { width: L, height: H } = ctx.canvas, a = ctx.getImageData(0, 0, L, H).data;
  let x0 = L, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < L; x++) {
    if (a[(y * L + x) * 4 + 3] > 40) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  }
  const image = new Float32Array(784);
  if (x1 < 0) return image;
  const cote = Math.max(x1 - x0, y1 - y0) + 1, pas = cote / 20, bx = x0 - (cote - (x1 - x0 + 1)) / 2, by = y0 - (cote - (y1 - y0 + 1)) / 2;
  const petit = new Float32Array(400);
  let masse = 0, mx = 0, my = 0;
  for (let i = 0; i < 20; i++) for (let j = 0; j < 20; j++) {
    let s = 0, n = 0;
    for (let y = Math.floor(by + i * pas); y < by + (i + 1) * pas; y++) for (let x = Math.floor(bx + j * pas); x < bx + (j + 1) * pas; x++) {
      n++;
      if (x >= 0 && y >= 0 && x < L && y < H) s += a[(y * L + x) * 4 + 3] / 255;
    }
    const v = petit[i * 20 + j] = n ? s / n : 0;
    masse += v; mx += v * j; my += v * i;
  }
  const dx = Math.round(13.5 - mx / masse), dy = Math.round(13.5 - my / masse);
  for (let i = 0; i < 20; i++) for (let j = 0; j < 20; j++) {
    const y = i + dy, x = j + dx;
    if (y >= 0 && y < 28 && x >= 0 && x < 28) image[y * 28 + x] = petit[i * 20 + j];
  }
  return image;
}
