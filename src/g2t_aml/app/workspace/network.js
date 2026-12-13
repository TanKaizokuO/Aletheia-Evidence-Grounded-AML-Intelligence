const TAU = 2 * Math.PI;
const COLORS = {
  idle: '#82999e', focal: '#efb376', selected: '#e5f3f0',
  activeEdge: '#ba8b62', otherEdge: '#52676c', text: '#b7c6c7',
  plot: '#111719',
};

function arrange(nodes, edges, focal, compact) {
  const outgoing = new Set();
  const incoming = new Set();
  for (const {src, dst} of edges) {
    if (src === focal) outgoing.add(dst);
    if (dst === focal) incoming.add(src);
  }
  const downstream = new Set(), upstream = new Set();
  for (const {src, dst} of edges) {
    if (outgoing.has(src)) downstream.add(dst);
    if (incoming.has(dst)) upstream.add(src);
  }
  const groups = {in: [], out: [], upstream: [], downstream: [], both: [], other: []};
  for (const id of nodes) {
    if (id === focal) continue;
    const group = incoming.has(id) ? (outgoing.has(id) ? 'both' : 'in')
      : outgoing.has(id) ? 'out' : downstream.has(id) === upstream.has(id)
        ? 'other' : downstream.has(id) ? 'downstream' : 'upstream';
    groups[group].push(id);
  }
  const points = new Map([[focal, {id: focal, x: 0, y: 0}]]);
  // Lay out focal inflow and outflow left to right, with a second column for
  // one-sided indirect accounts. Arrowheads, not placement, encode direction.
  for (const [direction, ids] of Object.entries(groups)) {
    ids.sort();
    const indirect = direction === 'upstream' || direction === 'downstream';
    const side = indirect || direction === 'in' || direction === 'out';
    const stride = indirect ? 54 : 36;
    const lanes = side ? 8 : 16;
    const spread = compact ? .52 : 1;
    for (const [i, id] of ids.entries()) {
      const ring = Math.floor(i / lanes);
      const entry = i % lanes;
      const count = Math.min(lanes, ids.length - ring * lanes);
      let x, y;
      if (side) {
        y = stride * (entry - (count - 1) / 2);
        const sign = direction === 'in' || direction === 'upstream' ? -1 : 1;
        const directColumns = Math.ceil(Math.max(groups.in.length, groups.out.length) / lanes);
        const offset = indirect ? 335 + (directColumns - 1) * 88 : 172;
        x = sign * spread * (offset + ring * 88 - Math.abs(y) * .28);
      } else {
        const peripheral = direction === 'other';
        const angle = TAU * (entry + (ring % 2 ? .5 : 0)) / count - Math.PI / 2;
        x = Math.cos(angle) * spread * (peripheral ? 270 + ring * 74 : 108 + ring * 66);
        y = Math.sin(angle) * (peripheral ? 192 + ring * 66 : 96 + ring * 66);
      }
      points.set(id, {id, x, y});
    }
  }
  return points;
}

const at = (a, m, b, f) => (1 - f) ** 2 * a + 2 * (1 - f) * f * m + f * f * b;

function geometry(edges, nodes, focal) {
  const pairs = new Map();
  const result = [];
  for (const [index, edge] of edges.entries()) {
    const a = nodes.get(edge.src), b = nodes.get(edge.dst);
    if (!a || !b) continue;
    const pair = JSON.stringify(a.id < b.id ? [a.id, b.id] : [b.id, a.id]);
    let group = pairs.get(pair);
    if (!group) pairs.set(pair, group = []);
    group.push({edge, a, b, index});
  }
  for (const group of pairs.values()) {
    for (const [i, item] of group.entries()) {
      const {a, b} = item;
      const ra = a.id === focal ? 13 : 7, rb = b.id === focal ? 13 : 7;
      const path = new Path2D();
      let tip, samples, angle;
      if (a === b) {
        const radius = 11 + i * 4;
        const x = a.x + ra + radius * .6, y = a.y - radius;
        const start = .43 * Math.PI, end = 2.22 * Math.PI;
        path.arc(x, y, radius, start, end);
        const point = f => [x + radius * Math.cos(f), y + radius * Math.sin(f)];
        samples = Array.from({length: 13}, (_, j) => point(start + (end - start) * j / 12));
        tip = point(end);
        angle = end + Math.PI / 2;
      } else {
        const dx = b.x - a.x, dy = b.y - a.y;
        const length = Math.hypot(dx, dy) || 1;
        const bend = (i - (group.length - 1) / 2) * Math.min(23, 125 / group.length)
          * (a.id < b.id ? 1 : -1);
        const mx = (a.x + b.x) / 2 - dy / length * bend;
        const my = (a.y + b.y) / 2 + dx / length * bend;
        const startAngle = Math.atan2(my - a.y, mx - a.x);
        angle = Math.atan2(b.y - my, b.x - mx);
        const sx = a.x + Math.cos(startAngle) * ra, sy = a.y + Math.sin(startAngle) * ra;
        const tx = b.x - Math.cos(angle) * rb, ty = b.y - Math.sin(angle) * rb;
        path.moveTo(sx, sy);
        path.quadraticCurveTo(mx, my, tx, ty);
        tip = [tx, ty];
        samples = Array.from({length: 9}, (_, j) => [at(sx, mx, tx, j / 8), at(sy, my, ty, j / 8)]);
      }
      result.push({...item, path, tip, angle, samples});
    }
  }
  return result;
}

function distance(x, y, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const f = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(x - a[0] - f * dx, y - a[1] - f * dy);
}

export class TransactionNetwork {
  #canvas;
  #ctx;
  #pick;
  #nodes = new Map();
  #edges = [];
  #visible = [];
  #data;
  #compact;
  #direction = 'all';
  #focal;
  #account;
  #transfer;
  #position = {x: 0, y: 0, scale: 1};
  #size = {w: 0, h: 0, ratio: 1};
  #pointer;
  #frame;

  constructor(canvas, onPick) {
    this.#canvas = canvas;
    this.#ctx = canvas.getContext('2d');
    this.#pick = onPick;
    new ResizeObserver(() => this.#resize()).observe(canvas);
    canvas.addEventListener('wheel', (event) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const [x, y] = this.#coordinates(event);
      this.zoom(Math.exp(-Math.max(-60, Math.min(60, event.deltaY)) / 125), x, y);
    }, {passive: false});
    canvas.addEventListener('pointerdown', (event) => this.#start(event));
    canvas.addEventListener('pointermove', (event) => this.#move(event));
    canvas.addEventListener('pointerup', (event) => this.#finish(event));
    canvas.addEventListener('lostpointercapture', () => {
      this.#pointer = null;
      canvas.classList.remove('dragging');
    });
  }

  set(data) {
    this.#data = data;
    this.#focal = data.focal_account;
    this.#account = null;
    this.#transfer = null;
    this.#direction = 'all';
    this.#layout(this.#canvas.clientWidth < 580);
  }

  #layout(compact) {
    this.#compact = compact;
    const {nodes, edges} = this.#data;
    this.#nodes = arrange(nodes, edges, this.#focal, compact);
    this.#edges = geometry(edges, this.#nodes, this.#focal);
    this.filter(this.#direction);
    this.fit();
  }

  filter(direction) {
    this.#direction = direction;
    const focal = this.#focal;
    this.#visible = direction === 'all' ? this.#edges : this.#edges.filter(({edge}) => (
      direction === 'in' ? edge.dst === focal && edge.src !== focal : edge.src === focal && edge.dst !== focal
    ));
    this.#drawSoon();
    return this.#visible.length;
  }

  highlight(account, transfer = null) {
    this.#account = account;
    this.#transfer = transfer;
    this.#drawSoon();
  }

  fit() {
    const {w, h} = this.#size;
    if (!w || !h || !this.#nodes.size) return;
    let xmin = 0, xmax = 0, ymin = 0, ymax = 0;
    for (const {x, y} of this.#nodes.values()) {
      xmin = Math.min(xmin, x); xmax = Math.max(xmax, x);
      ymin = Math.min(ymin, y); ymax = Math.max(ymax, y);
    }
    const scale = Math.min(1.38, Math.max(1, w - 96) / (xmax - xmin + 66), Math.max(1, h - 64) / (ymax - ymin + 48));
    this.#position = {x: w / 2 - (xmin + xmax) / 2 * scale, y: h / 2 - (ymin + ymax) / 2 * scale, scale};
    this.#drawSoon();
  }

  zoom(factor, x = this.#size.w / 2, y = this.#size.h / 2) {
    const old = this.#position;
    const scale = Math.max(Math.min(.16, old.scale), Math.min(5, old.scale * factor));
    const ratio = scale / old.scale;
    this.#position = {x: x - (x - old.x) * ratio, y: y - (y - old.y) * ratio, scale};
    this.#drawSoon();
  }

  #resize() {
    const {width: w, height: h} = this.#canvas.getBoundingClientRect();
    if (!w || !h) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (w === this.#size.w && h === this.#size.h && ratio === this.#size.ratio) return;
    this.#size = {w, h, ratio};
    this.#canvas.width = Math.round(w * ratio);
    this.#canvas.height = Math.round(h * ratio);
    const compact = w < 580;
    if (this.#data && compact !== this.#compact) this.#layout(compact);
    else this.fit();
  }

  #coordinates(event) {
    const {left, top} = this.#canvas.getBoundingClientRect();
    return [event.clientX - left, event.clientY - top];
  }

  #start(event) {
    if (!event.isPrimary || event.button !== 0) return;
    const [x, y] = this.#coordinates(event);
    this.#pointer = {id: event.pointerId, x, y, old: {...this.#position}, moved: false};
    this.#canvas.setPointerCapture(event.pointerId);
  }

  #move(event) {
    const pointer = this.#pointer;
    if (pointer?.id !== event.pointerId) return;
    const [x, y] = this.#coordinates(event);
    const dx = x - pointer.x, dy = y - pointer.y;
    if (!pointer.moved && Math.hypot(dx, dy) < 5) return;
    pointer.moved = true;
    this.#canvas.classList.add('dragging');
    this.#position = {...pointer.old, x: pointer.old.x + dx, y: pointer.old.y + dy};
    this.#drawSoon();
  }

  #finish(event) {
    const pointer = this.#pointer;
    if (pointer?.id !== event.pointerId || pointer.moved) return;
    const [sx, sy] = this.#coordinates(event);
    const {x: ox, y: oy, scale} = this.#position;
    const x = (sx - ox) / scale, y = (sy - oy) / scale;
    let hit, nearest = Infinity;
    for (const node of this.#nodes.values()) {
      const dist = Math.hypot(x - node.x, y - node.y);
      if (dist < nearest && dist <= (node.id === this.#focal ? 13 : 7) + 6 / scale) {
        hit = node.id; nearest = dist;
      }
    }
    if (hit !== undefined) {
      this.#pick(hit, null);
      return;
    }
    nearest = 9 / scale;
    for (const link of this.#visible) {
      for (let i = 1; i < link.samples.length; i++) {
        const d = distance(x, y, link.samples[i - 1], link.samples[i]);
        if (d < nearest) { hit = link.index; nearest = d; }
      }
    }
    this.#pick(null, hit ?? null);
  }

  #drawSoon() {
    if (this.#frame !== undefined) return;
    this.#frame = requestAnimationFrame(() => {
      this.#frame = undefined;
      this.#draw();
    });
  }

  #draw() {
    const {w, h, ratio} = this.#size;
    if (!w || !h) return;
    const ctx = this.#ctx, {x, y, scale} = this.#position;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.translate(x, y);
    ctx.scale(scale, scale);
    const focal = this.#focal, account = this.#account;
    const focused = new Set(account ? [account] : []);
    for (const link of this.#visible) {
      const {a, b, index, path, tip, angle} = link;
      const active = index === this.#transfer;
      const related = a.id === account || b.id === account;
      const central = a.id === focal || b.id === focal;
      if (active || related) { focused.add(a.id); focused.add(b.id); }
      ctx.globalAlpha = active || related || (!account && this.#transfer === null) ? 1 : .2;
      ctx.strokeStyle = active ? COLORS.selected : central || related ? COLORS.activeEdge : COLORS.otherEdge;
      ctx.lineWidth = (active ? 2.3 : central || related ? 1.35 : 1) / scale;
      ctx.stroke(path);
      const arrow = Math.min(10, 7 / scale);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath();
      ctx.moveTo(...tip);
      ctx.lineTo(tip[0] - arrow * Math.cos(angle - .44), tip[1] - arrow * Math.sin(angle - .44));
      ctx.lineTo(tip[0] - arrow * Math.cos(angle + .44), tip[1] - arrow * Math.sin(angle + .44));
      ctx.closePath();
      ctx.fill();
    }
    const small = !this.#compact && this.#nodes.size <= 22 && scale > .6;
    ctx.textAlign = 'center';
    for (const node of this.#nodes.values()) {
      const center = node.id === focal, selected = focused.has(node.id);
      ctx.globalAlpha = center || selected || (!account && this.#transfer === null) ? 1 : .38;
      const radius = center ? 13 : 6;
      if (center || node.id === account) {
        ctx.beginPath();
        ctx.arc(node.x, node.y, radius + 5, 0, TAU);
        ctx.strokeStyle = center ? COLORS.focal : COLORS.selected;
        ctx.lineWidth = 1 / scale;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius, 0, TAU);
      ctx.fillStyle = center ? COLORS.focal : selected ? COLORS.selected : COLORS.idle;
      ctx.fill();
      if (!center && !selected && !small) continue;
      ctx.font = `${center ? 650 : 500} ${Math.min(26, (center ? 13 : 11) / scale)}px "IBM Plex Sans", sans-serif`;
      ctx.strokeStyle = COLORS.plot;
      ctx.lineWidth = 4 / scale;
      const name = node.id.split('|').at(-1);
      const label = name.length > 18 ? `${name.slice(0, 15)}…` : name;
      const labelY = node.y + radius + 15 / scale;
      ctx.strokeText(label, node.x, labelY);
      ctx.fillStyle = center ? COLORS.focal : COLORS.text;
      ctx.fillText(label, node.x, labelY);
    }
    ctx.globalAlpha = 1;
  }
}
