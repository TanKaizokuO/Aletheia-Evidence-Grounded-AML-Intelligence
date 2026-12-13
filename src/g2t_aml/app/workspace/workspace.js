import {TransactionNetwork} from './network.js';
import {
  $, el, icon, selectTransactions, showAnalysis, showClaims, showInspection, showReview,
  showTransactions, showUpload,
} from './presentation.js';

const SAMPLE_ACCOUNT = '011|8SYN0001A';
const METHODS = [
  ['Template', 'Deterministic Bronze template. Runs locally without a GPU.'],
  ['S1', 'Fine-tuned Llama 3.1 8B with graph tokens and serialised case facts.'],
  ['B7', 'Fine-tuned Llama 3.1 8B with serialised facts, without graph tokens.'],
  ['B6', 'Untuned Llama 3.1 8B, prompted to draft from the case facts.'],
];
const PAGE_SIZE = 20;
const stages = Array.from(document.querySelectorAll('.steps [data-view]'));
const state = {
  session: '', source: 'sample', cases: [], accounts: [], account: '', caseId: '', file: null,
  analysis: null, graph: null, methods: null, method: 'Template', review: null,
  view: 'investigate', busy: false,
  txPage: 0, txAccount: null, txRows: [], busyText: '', healthVersion: 0,
};

class ApiError extends Error {
  constructor(message, report) {
    super(message);
    this.report = report;
  }
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {...options, cache: 'no-store'});
  } catch {
    throw new ApiError('Could not reach Aletheia. Check the local server and try again.');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    throw new ApiError(typeof detail === 'string' ? detail : detail?.message
      ?? (response.status >= 500 ? 'The server could not complete this request. Try again.'
        : `Request failed (HTTP ${response.status}). Check the selection and retry.`), detail?.report);
  }
  return response;
}
const json = async (path, options) => (await api(path, options)).json();
const post = (path, body) => json(path, {
  method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
});
const base = () => `/api/sessions/${encodeURIComponent(state.session)}`;

function stageControls() {
  for (const button of stages) {
    const view = button.dataset.view;
    button.disabled = state.busy || (view === 'draft' && !state.analysis)
      || (view === 'review' && !state.review);
    if (view === state.view) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  }
  $('view-review').hidden = !state.review;
  $('view-review').disabled = state.busy;
  document.querySelector('.next').disabled = state.busy;
}

function controls() {
  $('inputs').disabled = state.busy;
  $('account').disabled = !$('account').value;
  $('analyse').disabled = !state.account;
  $('new-case').disabled = state.busy;
  $('progress').hidden = !state.busy;
  $('progress-text').textContent = state.busyText;
  $('methods').disabled = state.busy;
  $('generate').disabled = state.busy || !state.analysis;
  $('recheck').disabled = state.busy;
  stageControls();
}

function setError(message = '') {
  const error = $('error');
  error.textContent = message;
  error.hidden = !message;
}

async function run(text, action) {
  if (state.busy) return;
  state.busy = true;
  state.busyText = text;
  setError();
  controls();
  try {
    await action();
  } catch (error) {
    if (error.report) showUpload(error.report);
    setError(error.message);
  } finally {
    state.busy = false;
    state.busyText = '';
    controls();
  }
}

function progress(text) {
  state.busyText = text;
  $('progress-text').textContent = text;
}

function activate(view, focus = false) {
  state.view = view;
  for (const name of ['investigate', 'draft', 'review']) {
    const panel = $(name);
    panel.hidden = name !== view;
    panel.dataset.viewPanel = '';
    panel.classList.toggle('enter', name === view);
  }
  stageControls();
  if (focus) {
    const target = view === 'investigate' ? document.querySelector('.graph-heading h2')
      : $(view).querySelector('h2');
    if (target) {
      target.tabIndex = -1;
      target.focus({preventScroll: true});
    }
    if (matchMedia('(max-width: 730px)').matches) document.querySelector('.steps').scrollIntoView({block: 'start'});
  }
}

function clearCase(message = 'Choose a focal account, then analyse its transactions.') {
  state.analysis = null;
  state.graph = null;
  state.methods = null;
  state.method = 'Template';
  state.review = null;
  $('evidence').hidden = true;
  $('score-card').hidden = true;
  $('source-badge').hidden = true;
  $('case-empty').hidden = false;
  $('case-empty-copy').textContent = message;
  $('case-context').textContent = 'Trace the network. Draft from the evidence.';
  $('exports').replaceChildren();
  $('narrative-text').replaceChildren();
  $('claim-list').replaceChildren();
  $('omission-list').replaceChildren();
  activate('investigate');
}

function pickerOption(value, title) {
  const option = el('option', title);
  option.value = value;
  return option;
}

function accounts(list, preferred) {
  const hasAccounts = list.length > 0;
  const account = $('account');
  state.accounts = list;
  account.replaceChildren(...(hasAccounts ? list.map(a => pickerOption(a.account,
    `${a.account}${a.account === preferred && state.source === 'dataset' ? ' · case seed' : ''}`))
    : [pickerOption('', 'No account selected')]));
  if (list.some(a => a.account === preferred)) account.value = preferred;
  state.account = account.value;
  describeAccount();
  controls();
}

function describeAccount() {
  const picked = state.accounts.find(item => item.account === state.account);
  if (!picked) {
    $('account-help').textContent = 'Choose a source to list accounts.';
    return;
  }
  const peers = picked.n_counterparties, transfers = picked.n_transactions;
  const counts = `${peers} ${peers === 1 ? 'counterparty' : 'counterparties'} · ${transfers} ${transfers === 1 ? 'transfer' : 'transfers'}`;
  $('account-help').textContent = state.accounts.length === 500 && state.source !== 'dataset'
    ? `${counts}. Showing up to 500 accounts, busiest first.` : counts;
}

function setSetup(open) {
  const button = $('setup-toggle');
  button.setAttribute('aria-expanded', String(open));
  button.replaceChildren('Case setup', icon(open ? 'minus' : 'plus'));
  $('setup-body').dataset.collapsed = String(!open);
}

function showCaseOptions() {
  const term = $('case-search').value.trim().toLowerCase();
  const results = state.cases.filter(item => [item.case_id, item.label, item.typology?.replaceAll('_', ' ')]
    .some(value => value?.toLowerCase().includes(term)));
  const picker = $('case-id');
  picker.replaceChildren(pickerOption('', 'Choose a case'), ...results.map(item => pickerOption(item.case_id,
    `${item.case_id} · ${item.label} · ${item.typology?.replaceAll('_', ' ') ?? 'no typology'} · ${item.n_nodes} accounts, ${item.n_edges} transfers`)));
  picker.disabled = !results.length;
  const keep = results.some(item => item.case_id === state.caseId);
  if (!keep && state.caseId) {
    state.caseId = '';
    accounts([]);
    clearCase('Choose a held-out case from the filtered list.');
  }
  picker.value = state.caseId;
  $('case-match').textContent = state.cases.length ? `${results.length} of ${state.cases.length} cases shown.`
    : 'No held-out cases available. Run make data and make cases, or choose another source.';
}

async function ensureSession() {
  if (!state.session) state.session = (await json('/api/sessions', {method: 'POST'})).session_id;
}

async function upload(file, skipInvalid = false) {
  await ensureSession();
  const body = new FormData();
  body.append('file', file);
  const result = await json(`${base()}/upload?limit=500&skip_invalid_rows=${skipInvalid}`, {method: 'POST', body});
  showUpload(result.report);
  accounts(result.accounts, state.source === 'sample' ? SAMPLE_ACCOUNT : null);
}

async function prepareSource(source, autoAnalyse = false) {
  state.source = source;
  setSetup(true);
  state.caseId = '';
  state.file = null;
  showUpload(null);
  accounts([]);
  clearCase({sample: 'Load the built-in sample to explore a synthetic transaction network.',
    upload: 'Upload a transaction file and select a focal account.',
    dataset: 'Choose a held-out AMLworld case and select a focal account.'}[source]);
  for (const item of document.querySelectorAll('[data-source]')) {
    item.setAttribute('aria-pressed', String(item.dataset.source === source));
  }
  $('sample-info').hidden = source !== 'sample';
  $('upload-controls').hidden = source !== 'upload';
  $('case-controls').hidden = source !== 'dataset';
  $('file').value = '';
  $('skip-invalid').checked = false;
  $('case-search').value = '';
  if (source === 'sample') {
    const [response] = await Promise.all([api('/api/sample'), ensureSession()]);
    const sample = await response.blob();
    await upload(new File([sample], 'sample_transactions.csv', {type: 'text/csv'}));
    if (autoAnalyse && state.account) await analyse();
  } else if (source === 'dataset') {
    showCaseOptions();
    if (!state.cases.length) state.cases = (await json('/api/cases')).cases;
    showCaseOptions();
  }
}

async function selectCase(caseId) {
  state.caseId = caseId;
  accounts([]);
  clearCase('Choose an account in the held-out case.');
  if (!caseId) return;
  const {accounts: found, seed_node} = await json(`/api/cases/${encodeURIComponent(caseId)}/accounts`);
  accounts(found, seed_node);
}

async function selectFile(file) {
  state.file = file;
  accounts([]);
  showUpload(null);
  clearCase('Choose an account from the validated transaction file.');
  await upload(file, $('skip-invalid').checked);
}

const network = new TransactionNetwork($('graph'), inspect);

async function analyse(focus = false) {
  clearCase('Building the case around the selected focal account.');
  $('case-empty').dataset.loading = 'true';
  progress('Extracting the case, computing facts and scoring the account…');
  try {
    await ensureSession();
    const input = {account: state.account};
    if (state.source === 'dataset') input.case_id = state.caseId;
    const analysis = await post(`${base()}/analyse`, input);
    const graph = await json(`${base()}/graph-data`);
    state.analysis = analysis;
    state.graph = graph;
    showAnalysis(analysis, state.source, state.file?.name);
    const accountPicker = $('inspect-account');
    accountPicker.replaceChildren(pickerOption('', 'All accounts'), ...graph.nodes.map(id => pickerOption(id,
      id === graph.focal_account ? `${id} · focal` : id)));
    $('flow').value = 'all';
    $('plot-note').hidden = true;
    $('case-empty').hidden = true;
    $('evidence').hidden = false;
    $('evidence').classList.remove('enter');
    state.txAccount = null;
    $('transaction-search').value = '';
    setEvidence('network');
    network.set(graph);
    inspect(null, null);
    $('evidence').classList.add('enter');
    setSetup(false);
    activate('investigate', focus);
  } catch (error) {
    $('case-empty-copy').textContent = 'The case could not be loaded. Check the source and try again.';
    throw error;
  } finally {
    delete $('case-empty').dataset.loading;
  }
}

function inspect(account, transfer) {
  $('inspect-account').value = account ?? '';
  network.highlight(account, transfer);
  showInspection($('inspection'), state.graph.edges, account, transfer, (id) => {
    $('transaction-search').value = id;
    state.txAccount = id;
    setEvidence('transactions');
    $('transaction-search').focus();
  });
}

function setEvidence(view) {
  for (const section of ['network', 'transactions', 'facts']) $(section).hidden = section !== view;
  for (const button of document.querySelectorAll('[data-evidence]')) {
    button.setAttribute('aria-pressed', String(button.dataset.evidence === view));
  }
  if (view === 'transactions') filterTransactions();
}

function filterTransactions() {
  state.txRows = selectTransactions(state.graph.edges, $('transaction-search').value, state.txAccount);
  state.txPage = 0;
  showTransactions(state.txRows, state.txPage, PAGE_SIZE);
}

function setHealth(status) {
  const service = $('service-state');
  service.dataset.tone = status?.reachable && !status.stub ? 'good' : 'offline';
  service.textContent = !status ? 'Inference status unknown' : status.stub ? 'Inference test mode'
    : status.reachable ? 'Inference server reachable' : 'Local inference only';
}

async function checkServer() {
  const version = ++state.healthVersion;
  let status;
  try { status = await json('/api/health'); } catch { status = null; }
  if (version === state.healthVersion) setHealth(status);
}

function renderMethods(status) {
  const live = new Set(status?.methods ?? ['Template']);
  const cached = new Set(status?.precomputed ?? []);
  const choices = METHODS.flatMap(([id, description]) => {
    const available = live.has(id);
    const main = {id, description, enabled: available,
      tag: id === 'Template' ? 'Local' : available ? (status.stub ? 'Test mode' : 'Live')
        : status?.reachable ? 'Not loaded' : 'Unavailable'};
    if (!cached.has(id)) return [main];
    const saved = {id: `cache:${id}`, description: 'Genuine prior model output for the original held-out account.',
      enabled: true, tag: 'Precomputed'};
    return available ? [main, saved] : [saved];
  });
  if (!choices.some(choice => choice.id === state.method && choice.enabled)) state.method = 'Template';
  $('method-list').replaceChildren(...choices.map(choice => {
    const row = el('label', '', 'method');
    const radio = el('input');
    radio.type = 'radio';
    radio.name = 'generation-method';
    radio.value = choice.id;
    radio.disabled = !choice.enabled;
    radio.checked = choice.id === state.method;
    const copy = el('span');
    copy.append(el('strong', choice.id.replace('cache:', '')), el('span', choice.description, 'hint'));
    row.append(radio, copy, el('span', choice.tag, 'method-state'));
    return row;
  }));
  const summary = !status ? 'Template is available while model availability is checked.'
    : status.stub ? 'The inference server is in wiring-test mode. It returns template text, not LLM output.'
      : status.reachable ? 'Live methods are enabled only when their model is loaded.'
        : 'GPU server unreachable. Template and any eligible precomputed output remain available.';
  $('method-status').textContent = summary;
  $('connection-info').textContent = status ? `${status.generator_url} · ${status.detail}` : 'No inference status received yet.';
}

async function refreshMethods() {
  const version = ++state.healthVersion;
  try {
    const status = await json(`${base()}/methods`);
    state.methods = status;
    if (version === state.healthVersion) setHealth(status);
    renderMethods(status);
  } catch (error) {
    state.methods = null;
    if (version === state.healthVersion) setHealth(null);
    renderMethods(null);
    $('method-status').textContent = 'Could not load model availability. Re-check the server to retry.';
    throw error;
  }
}

async function go(view) {
  if (state.busy || (view === 'draft' && !state.analysis) || (view === 'review' && !state.review)) return;
  setError();
  activate(view, true);
  if (view === 'draft' && !state.methods) {
    renderMethods(null);
    await run('Checking available methods…', refreshMethods);
  }
}

async function generate() {
  const method = state.method;
  state.review = null;
  stageControls();
  const result = await post(`${base()}/generate`, method.startsWith('cache:')
    ? {method: 'precomputed', system: method.slice(6)} : {method});
  state.review = result;
  showReview(result, base());
  activate('review', true);
}

for (const button of document.querySelectorAll('[data-source]')) {
  button.addEventListener('click', () => {
    const source = button.dataset.source;
    if (source === state.source && (state.account || source === 'upload')) return;
    return run(source === 'sample' ? 'Loading the synthetic sample…' : 'Opening evidence source…',
      () => prepareSource(source, source === 'sample'));
  });
}
for (const button of document.querySelectorAll('[data-view]')) {
  button.addEventListener('click', () => go(button.dataset.view));
}
for (const button of document.querySelectorAll('[data-evidence]')) {
  button.addEventListener('click', () => setEvidence(button.dataset.evidence));
}
$('new-case').addEventListener('click', async () => {
  await run('Starting a new investigation…', async () => {
    const previous = state.session;
    state.session = '';
    await prepareSource('upload');
    if (previous) await api(`/api/sessions/${encodeURIComponent(previous)}`, {method: 'DELETE'});
  });
  $('file').focus();
});
$('file').addEventListener('change', () => {
  const file = $('file').files[0];
  if (file) run('Validating transactions…', () => selectFile(file));
});
$('skip-invalid').addEventListener('change', () => {
  if (state.file) run('Revalidating transactions…', () => selectFile(state.file));
});
$('case-search').addEventListener('input', showCaseOptions);
$('case-id').addEventListener('change', () => run('Loading accounts from the held-out case…', () => selectCase($('case-id').value)));
$('setup-toggle').addEventListener('click', () => {
  setSetup($('setup-toggle').getAttribute('aria-expanded') !== 'true');
});
$('account').addEventListener('change', () => {
  state.account = $('account').value;
  describeAccount();
  setError();
  clearCase();
  controls();
});
$('analyse').addEventListener('click', () => run('Analysing transactions…', () => analyse(true)));
$('recheck').addEventListener('click', () => run('Re-checking the inference server…', refreshMethods));
$('method-list').addEventListener('change', (event) => { state.method = event.target.value; });
$('generate').addEventListener('click', () => run('Generating the narrative and verifying claims…', generate));
$('flow').addEventListener('change', () => {
  const shown = network.filter($('flow').value);
  $('plot-note').hidden = shown > 0;
  $('plot-note').textContent = 'No transfers in this direction.';
  inspect(null, null);
});
$('inspect-account').addEventListener('change', () => inspect($('inspect-account').value || null, null));
$('zoom-in').addEventListener('click', () => network.zoom(1.25));
$('zoom-out').addEventListener('click', () => network.zoom(.8));
$('fit').addEventListener('click', () => network.fit());
$('transaction-search').addEventListener('input', () => {
  state.txAccount = null;
  filterTransactions();
});
for (const [id, offset] of [['tx-prev', -1], ['tx-next', 1]]) {
  $(id).addEventListener('click', () => showTransactions(state.txRows, state.txPage += offset, PAGE_SIZE));
}
$('claim-filter').addEventListener('change', () => showClaims(state.review.verification.claims, $('claim-filter').value));

controls();
checkServer();
run('Loading the synthetic sample…', () => prepareSource('sample', true));
