export const $ = id => document.getElementById(id);

export function el(tag, text = '', className = '') {
  const node = document.createElement(tag);
  if (text !== '') node.textContent = text;
  if (className) node.className = className;
  return node;
}

export function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS(svg.namespaceURI, 'use');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', `#i-${name}`);
  svg.append(use);
  return svg;
}

const numberFormat = new Intl.NumberFormat(undefined, {maximumFractionDigits: 6});
const percentFormat = new Intl.NumberFormat(undefined, {style: 'percent', maximumFractionDigits: 1});
const hoursFormat = new Intl.NumberFormat(undefined, {maximumFractionDigits: 2});
export const number = value => value == null ? 'Unavailable' : numberFormat.format(value);
const label = name => String(name).replaceAll('_', ' ');
const time = value => value ? String(value).replace('T', ' ') : 'Unavailable';
const amount = (value, currency) => value == null ? 'Unavailable' : `${number(value)} ${currency ?? '(currency unavailable)'}`;

function metrics(root, pairs) {
  root.replaceChildren(...pairs.map(([key, value]) => {
    const box = el('div');
    box.append(el('dt', key), el('dd', value));
    return box;
  }));
}

export function showUpload(report) {
  const root = $('input-notices');
  root.hidden = !report;
  root.replaceChildren();
  if (!report) return;
  root.append(el('p', `${number(report.n_rows_accepted)} of ${number(report.n_rows_read)} rows accepted.`));
  if (!report.issues.length && !report.n_issues_omitted) return;
  const details = el('details');
  const list = el('ul');
  for (const issue of report.issues) {
    const where = issue.row === null ? '' : `Row ${issue.row}: `;
    list.append(el('li', where + issue.message));
  }
  const count = report.issues.length + report.n_issues_omitted;
  details.open = !report.ok;
  details.append(el('summary', `${count} validation ${count === 1 ? 'notice' : 'notices'}`), list);
  if (report.n_issues_omitted) details.append(el('p', `${report.n_issues_omitted} more issues not shown.`, 'hint'));
  root.append(details);
}

function table(headers, rows, empty) {
  if (!rows.length) return el('p', empty, 'hint');
  const wrap = el('div', '', 'table-wrap');
  const grid = el('table'), head = el('thead'), tr = el('tr'), body = el('tbody');
  for (const key of headers) {
    const th = el('th', key);
    th.scope = 'col';
    tr.append(th);
  }
  head.append(tr);
  for (const row of rows) {
    const line = el('tr');
    for (const item of row) line.append(el('td', item));
    body.append(line);
  }
  grid.append(head, body);
  wrap.append(grid);
  return wrap;
}

function currencyGroup(title, rows, key, open = false) {
  const details = el('details');
  details.open = open;
  details.append(el('summary', title));
  details.append(table(['Currency', 'Transfers', 'Amount'], rows.map(row => [
    row.currency, number(row.n_transactions), number(row[key]),
  ]), 'No transactions in this group.'));
  return details;
}

export function showAnalysis({case_id, focal_account, score, stats, notes, window}, source, fileName) {
  const badge = $('source-badge');
  badge.hidden = false;
  badge.textContent = {sample: 'Synthetic sample', upload: 'Uploaded transactions', dataset: 'Held-out AMLworld'}[source];
  $('case-context').replaceChildren(document.createTextNode('Focal account '), el('code', focal_account));
  metrics($('case-stats'), [
    ['Accounts', number(stats.n_accounts)], ['Transactions', number(stats.n_transactions)],
    ['Counterparties in / out', `${number(stats.n_counterparties_in)} / ${number(stats.n_counterparties_out)}`],
    ['Observed span', stats.span_hours == null ? 'Unavailable' : `${hoursFormat.format(stats.span_hours)} h`],
  ]);
  $('score-card').hidden = false;
  $('score').textContent = score.score == null ? 'Unavailable' : score.score.toFixed(3);
  $('score-detail').textContent = score.score == null ? score.reason : [score.model_version, score.note].filter(Boolean).join(' · ');
  const facts = $('facts-content'), patterns = el('div');
  patterns.append(el('h3', 'Detected patterns'));
  if (stats.patterns.length) {
    const list = el('ul');
    for (const pattern of stats.patterns) {
      const descriptors = Object.entries(pattern.descriptors).map(([key, value]) => `${label(key)}: ${value}`);
      list.append(el('li', `${label(pattern.name)}${descriptors.length ? ` (${descriptors.join(', ')})` : ''}`));
    }
    patterns.append(list);
  } else patterns.append(el('p', 'No patterns detected in this case.', 'hint'));
  const typology = stats.typology?.label;
  if (typology && typology.available !== false) patterns.append(el('p', `Recorded typology: ${label(typology)}.`, 'hint'));
  facts.replaceChildren(
    el('p', 'Amounts are grouped by currency. No totals are combined across currencies.', 'hint'),
    currencyGroup('Whole case · amounts paid', stats.case_by_currency, 'total_paid', true),
    currencyGroup('Focal inflow · amounts received', stats.focal_inflow, 'total'),
    currencyGroup('Focal outflow · amounts paid', stats.focal_outflow, 'total'),
    patterns,
  );
  const scope = $('case-notes');
  scope.replaceChildren(el('p', `Case ID: ${case_id}${fileName ? ` · File: ${fileName}` : ''}`, 'mono'));
  if (stats.time_start) scope.append(el('p', `Observed transactions: ${time(stats.time_start)} to ${time(stats.time_end)}.`));
  if (window.start) scope.append(el('p', `Analysis window: ${time(window.start)} to ${time(window.end)} (${label(window.rule)}).`));
  if (stats.n_self_loops) scope.append(el('p', `Includes ${stats.n_self_loops} transfers from an account to itself.`));
  const signal = score.score == null ? `Unavailable. ${score.reason ?? ''}` : score.score.toFixed(3);
  scope.append(el('p', `Encoder triage signal: ${signal}. Not proof of wrongdoing.`));
  for (const note of notes) scope.append(el('p', note));
}

export function showInspection(root, edges, account, transfer, gotoTransactions) {
  root.replaceChildren();
  if (transfer != null) {
    const row = edges[transfer];
    root.append(el('strong', `${row.src} → ${row.dst}`), el('p', `${time(row.timestamp)} · Paid ${amount(row.amount_paid, row.payment_currency)} · Received ${amount(row.amount_received, row.receiving_currency)}`));
  } else if (account) {
    let sent = 0, received = 0, loops = 0;
    for (const {src, dst} of edges) {
      if (src === account && dst === account) loops++;
      else if (src === account) sent++;
      else if (dst === account) received++;
    }
    const button = el('button', 'View account transactions', 'button quiet');
    button.type = 'button';
    button.addEventListener('click', () => gotoTransactions(account));
    const counts = `${number(sent)} sent · ${number(received)} received${loops ? ` · ${number(loops)} self-transfers` : ''}`;
    root.append(el('strong', account), el('p', counts), button);
  } else root.append(el('p', 'Select an account or click a transfer arrow to see its details.'));
}

export function selectTransactions(rows, query, account) {
  const needle = query.trim().toLowerCase();
  if (!needle && !account) return rows;
  return rows.filter(row => (!account || row.src === account || row.dst === account)
    && (!needle || [row.src, row.dst, row.payment_currency, row.receiving_currency]
      .some(value => value?.toLowerCase().includes(needle))));
}

export function showTransactions(rows, page, pageSize) {
  const start = page * pageSize;
  $('transaction-table').replaceChildren(table(['Sent from', 'Received by', 'Timestamp', 'Paid', 'Received'], rows.slice(start, start + pageSize).map(row => [
    row.src, row.dst, time(row.timestamp), amount(row.amount_paid, row.payment_currency), amount(row.amount_received, row.receiving_currency),
  ]), 'No transfers match the current filter.'));
  $('tx-prev').disabled = page === 0;
  $('tx-next').disabled = start + pageSize >= rows.length;
  $('tx-page').textContent = rows.length ? `${start + 1}–${Math.min(start + pageSize, rows.length)} of ${number(rows.length)}` : '0 transfers';
}

function highlighted(text, claims) {
  // Python's spans count code points, not JavaScript's UTF-16 code units.
  const points = Array.from(text);
  const marks = new Uint8Array(points.length);
  const precedence = {supported: 1, unverifiable: 2, contradicted: 3};
  const classes = ['', 'supported', 'unverifiable', 'contradicted'];
  for (const {span, verdict} of claims) {
    for (let i = Math.max(0, span[0]); i < Math.min(span[1], points.length); i++) {
      marks[i] = Math.max(marks[i], precedence[verdict]);
    }
  }
  const fragment = document.createDocumentFragment();
  for (let start = 0; start < points.length;) {
    let end = start + 1;
    while (end < points.length && marks[end] === marks[start]) end++;
    const chunk = points.slice(start, end).join('');
    fragment.append(marks[start] ? el('mark', chunk, classes[marks[start]]) : document.createTextNode(chunk));
    start = end;
  }
  return fragment;
}

function evidence(value) {
  return typeof value === 'object' ? JSON.stringify(value) : String(value);
}

export function showClaims(claims, filter) {
  const subset = filter === 'all' ? claims : claims.filter(claim => claim.verdict === filter);
  $('claim-count').textContent = `${number(subset.length)} of ${number(claims.length)}`;
  const list = el('ul', '', 'explanations');
  for (const claim of subset) {
    const item = el('li');
    item.append(el('span', claim.verdict, `verdict-label ${claim.verdict}`), el('strong', claim.text));
    if (claim.field_path || claim.hallucination_class) {
      item.append(el('p', [claim.field_path, claim.hallucination_class].filter(Boolean).join(' · '), 'mono'));
    }
    if (claim.reason) item.append(el('p', claim.reason, 'hint'));
    if (claim.evidence != null) item.append(el('p', `Recorded evidence: ${evidence(claim.evidence)}`, 'hint'));
    list.append(item);
  }
  $('claim-list').replaceChildren(subset.length ? list : el('p', 'No claims match this verdict.', 'hint'));
}

export function showReview({narrative: n, verification: v}, base) {
  const origin = n.precomputed ? 'Precomputed' : n.method === 'template' ? 'Local template'
    : n.model_info?.stub ? 'Wiring test · template text' : 'Live inference';
  const latency = n.latency_s == null ? '' : ` · ${number(n.latency_s)} s`;
  $('narrative-source').textContent = `${n.system === 'template' ? 'Template' : n.system} · ${origin}${latency}`;
  const provenance = $('narrative-note');
  provenance.hidden = !n.precomputed && !n.model_info?.stub;
  provenance.dataset.tone = 'caution';
  provenance.textContent = n.precomputed ? 'Genuine model output generated previously for this held-out case, not live.'
    : n.model_info?.stub ? 'The inference server is in test mode. This is template text, not LLM output.' : '';
  $('narrative-text').replaceChildren(highlighted(n.text, v.claims));
  const verdict = v.n_claims === 0 ? 'Inconclusive: no checkable claims extracted.'
    : v.zhr === 1 ? 'No contradicted claims were detected.' : 'The draft contains contradicted claims.';
  const message = el('p', verdict, 'notice');
  message.dataset.tone = v.n_claims === 0 ? 'caution' : v.zhr === 1 ? 'good' : 'error';
  const status = $('verdict');
  status.replaceChildren(message);
  if (v.critical_error) {
    const critical = el('p', 'Critical error: guilt, regulatory or entity finding.', 'notice');
    critical.dataset.tone = 'error';
    status.append(critical);
  }
  const h9 = v.omissions.filter(item => item.hallucination_class === 'H9').length;
  if (h9) {
    const caution = el('p', `${h9} exculpatory ${h9 === 1 ? 'omission' : 'omissions'} (H9). Review the facts that weaken suspicion.`, 'notice');
    caution.dataset.tone = 'caution';
    status.append(caution);
  }
  metrics($('verdict-stats'), [['Claims checked', number(v.n_claims)], ['Supported', number(v.n_supported)],
    ['Contradicted', number(v.n_contradicted)], ['Unverifiable', number(v.n_unverifiable)]]);
  $('coverage').textContent = `Salient-field coverage: ${percentFormat.format(v.recall)}. Verification cannot establish wrongdoing.`;
  $('claim-filter').value = 'all';
  $('claim-details').open = false;
  $('omission-details').open = false;
  showClaims(v.claims, 'all');
  $('omission-count').textContent = number(v.omissions.length);
  const omissions = el('ul', '', 'explanations');
  for (const item of v.omissions) {
    const entry = el('li');
    entry.append(el('strong', `${item.hallucination_class ? `${item.hallucination_class} · ` : ''}${label(item.kind)} omission`),
      el('p', item.field_path, 'mono'), el('p', item.description, 'hint'));
    if (item.evidence != null) entry.append(el('p', `Recorded evidence: ${evidence(item.evidence)}`, 'hint'));
    omissions.append(entry);
  }
  $('omission-list').replaceChildren(v.omissions.length ? omissions : el('p', 'No omissions found.', 'hint'));
  $('exports').replaceChildren(...['sar.txt', 'investigation.json', 'claims.csv', 'evidence.zip'].map(name => {
    const link = el('a', '', 'button quiet');
    link.download = name;
    link.href = name === 'evidence.zip' ? `${base}/bundle` : `${base}/exports/${name}`;
    link.append(icon('download'), document.createTextNode(name));
    return link;
  }));
}
