/* Torchy — app shell: workspace, live code, lessons, save/open/export. */
(function () {
  'use strict';
  const T = window.Torchy;
  const gen = T.generator;
  const $ = (id) => document.getElementById(id);
  const STORE = 'torchy.project.v1';
  const PREFS = 'torchy.prefs.v1';
  const prefs = Object.assign({ theme: 'light', side: null, tab: 'code' }, safeJSON(localStorage.getItem(PREFS)) || {});

  function safeJSON(s) { try { return JSON.parse(s); } catch (e) { return null; } }
  function savePrefs() { try { localStorage.setItem(PREFS, JSON.stringify(prefs)); } catch (e) { /* private mode */ } }

  // ------------------------------------------------------------ workspace
  document.documentElement.dataset.theme = prefs.theme;
  const ws = Blockly.inject('blockly', {
    toolbox: T.toolbox,
    theme: prefs.theme === 'dark' ? T.themes.dark : T.themes.light,
    renderer: 'thrasos',
    media: 'vendor/blockly/media/',
    sounds: false,
    trashcan: true,
    grid: { spacing: 24, length: 2, colour: '#dcdcdc', snap: true },
    zoom: { controls: true, wheel: false, startScale: 0.85, maxScale: 2, minScale: 0.35, scaleSpeed: 1.15 },
    move: { scrollbars: true, drag: true, wheel: true },
  });

  // Grey swatches next to category names (the default colour stripe is hidden).
  function addSwatches() {
    document.querySelectorAll('.blocklyToolboxCategoryLabel, .blocklyTreeLabel').forEach((label) => {
      const colour = T.categoryColour[label.textContent.trim()];
      if (!colour || label.previousElementSibling?.classList.contains('torchy-swatch')) return;
      const sw = document.createElement('span');
      sw.className = 'torchy-swatch';
      sw.style.background = colour;
      label.parentNode.insertBefore(sw, label);
    });
  }
  addSwatches();

  // ------------------------------------------------------------ code gen
  function snake(s) { return (s || 'torchy_project').toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '') || 'torchy_project'; }
  function projectName() { return $('projectName').value.trim() || 'My Torchy project'; }

  function generate() {
    gen.init(ws);
    const parts = [];
    const cells = [];
    for (const block of ws.getTopBlocks(true)) {
      if (block.outputConnection) {
        const c = gen.blockToCode(block);
        const code = Array.isArray(c) && c[0] ? gen.scrubNakedValue(c[0]).trimEnd() : '';
        if (code) { parts.push(code); cells.push(code); }
        continue;
      }
      // Walk the stack one block at a time so notebooks get one cell per section.
      let stackCode = '', cell = '', last = null;
      for (let b = block; b; b = b.getNextBlock()) {
        const code = gen.blockToCode(b, true);
        if (typeof code !== 'string' || !code) continue;
        const sec = sectionOf(b);
        if (cell && (b.type === 'torchy_comment' || (sec && last && sec !== last))) { cells.push(cell.trimEnd()); cell = ''; }
        if (sec) last = sec;
        cell += code;
        stackCode += code;
      }
      if (cell.trim()) cells.push(cell.trimEnd());
      if (stackCode.trim()) parts.push(stackCode.trimEnd());
    }
    const header = gen.finish('').trim().replace(/\n+(?=(def|class) )/g, '\n\n\n');
    return { header, parts, cells };
  }
  // Which notebook section a top-level block starts (null keeps the current one).
  function sectionOf(b) {
    if (b.type === 'variables_set') { const v = b.getInputTargetBlock('VALUE'); return v ? sectionOf(v) : null; }
    if (b.type === 'torchy_seed' || b.type === 'torchy_device') return 'setup';
    if (b.type === 'model_class') return 'class';
    if (/^model_(sequential|new|to_device)$/.test(b.type)) return 'model';
    if (b.type.startsWith('data_') && b.type !== 'data_for_batch' && b.type !== 'data_len') return 'data';
    if (b.type === 'train_loss' || b.type === 'train_optim') return 'opt';
    if (b.type === 'train_fit' || b.type === 'data_for_batch' || b.type.startsWith('controls_for') || b.type === 'controls_repeat_ext' || b.type === 'controls_whileUntil') return 'train';
    if (/^(train_(evaluate|nograd|plot)|model_(save|load))$/.test(b.type)) return 'eval';
    return null;
  }
  function fullPython(g) {
    const title = `# ${projectName()}\n# Made with Torchy: PyTorch built from blocks.\n`;
    const sep = /^(def|class) /m.test(g.header) ? '\n\n\n' : '\n\n';
    const body = (g.header ? g.header + (g.parts.length ? sep : '') : '') + g.parts.join('\n\n');
    return title + (body ? '\n' + body + '\n' : '\n# Drag some blocks onto the canvas to start.\n');
  }

  // Friendly checks shown as warning icons on blocks.
  function check() {
    for (const b of ws.getAllBlocks(false)) {
      let warn = null;
      if (b.type.startsWith('layer_') && !b.getSurroundParent()) warn = 'Layers only work inside a Sequential model or a "self. =" block.';
      if (b.type.startsWith('fwd_')) {
        const top = b.getSurroundParent();
        let p = b.getSurroundParent();
        while (p && p.type !== 'model_class') p = p.getSurroundParent();
        if (!top || !p) warn = 'This block belongs inside the forward( ) part of a model class.';
      }
      if ((b.type === 'model_sequential' || b.type === 'model_attr')) {
        let lastOut = null;
        for (let l = b.getInputTargetBlock(b.type === 'model_sequential' ? 'LAYERS' : 'LAYER'); l; l = l.getNextBlock()) {
          if (l.type === 'layer_linear') {
            const inN = Number(l.getFieldValue('IN'));
            l.setWarningText(lastOut !== null && lastOut !== inN ? `The layer above gives ${lastOut} numbers, but this one expects ${inN}. Set "in" to ${lastOut}.` : null);
            lastOut = Number(l.getFieldValue('OUT'));
          } else if (l.type === 'layer_conv2d' || l.type === 'layer_flatten' || l.type === 'layer_embedding' || l.type === 'layer_custom') {
            lastOut = null;
            if (l.type !== 'layer_custom') l.setWarningText(null);
          }
        }
      }
      if (b.type.startsWith('layer_') && b.type !== 'layer_linear') b.setWarningText(warn);
      else if (b.type === 'layer_linear' && warn) b.setWarningText(warn);
      else if (b.type.startsWith('fwd_')) b.setWarningText(warn);
    }
  }

  let lastCode = '';
  function render() {
    const g = generate();
    const code = fullPython(g);
    lastCode = code;
    const el = $('code');
    el.innerHTML = window.hljs ? hljs.highlight(code, { language: 'python' }).value : escapeHTML(code);
    const lines = code.split('\n').length - (code.endsWith('\n') ? 1 : 0);
    let gutter = '';
    for (let i = 1; i <= lines; i++) gutter += i + '\n';
    $('gutter').textContent = gutter;
    const count = ws.getAllBlocks(false).length;
    $('stat').textContent = `${count} block${count === 1 ? '' : 's'} · ${lines} lines`;
    $('fileName').textContent = snake(projectName()) + '.py';
    $('canvasHint').hidden = count > 0;
  }
  function escapeHTML(s) { return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

  // ------------------------------------------------------------ persistence
  function snapshot() {
    return { format: 'torchy', version: 1, name: projectName(), savedAt: new Date().toISOString(), workspace: Blockly.serialization.workspaces.save(ws) };
  }
  function autosave() {
    try { localStorage.setItem(STORE, JSON.stringify(snapshot())); } catch (e) { /* storage full or blocked */ }
  }
  function loadProject(p) {
    Blockly.Events.disable();
    try {
      ws.clear();
      if (p.workspace) Blockly.serialization.workspaces.load(p.workspace, ws);
    } finally { Blockly.Events.enable(); }
    if (p.name) $('projectName').value = p.name;
    ws.clearUndo();
    showTopLeft();
    refresh();
  }

  // Put the first stack near the top-left corner, so long programs start readable.
  function showTopLeft() {
    const first = ws.getTopBlocks(true)[0];
    if (!first) { ws.scrollCenter(); return; }
    const xy = first.getRelativeToSurfaceXY();
    const m = ws.getMetrics();
    ws.scroll(-xy.x * ws.scale + 40 - m.absoluteLeft * 0, -xy.y * ws.scale + 30);
  }

  let timer = 0;
  function refresh() { check(); render(); autosave(); }
  ws.addChangeListener((e) => {
    if (e.isUiEvent && e.type !== Blockly.Events.BLOCK_DRAG) return;
    clearTimeout(timer);
    timer = setTimeout(refresh, 120);
  });
  $('projectName').addEventListener('input', () => { render(); autosave(); });

  // ------------------------------------------------------------ downloads
  // Inside a claude.ai artifact, files go through the platform's downloads capability,
  // which only accepts some extensions; elsewhere a normal link download is used.
  const inArtifact = !!(window.claude && typeof window.claude.use === 'function');
  let artifactDownloads = null;
  if (inArtifact) window.claude.use('downloads').then((d) => { artifactDownloads = d; }).catch(() => {});
  const SAFE_NAME = { py: (n) => n + '.txt', ipynb: (n) => n + '.json', torchy: (n) => n + '.json' };
  function download(name, text, type) {
    if (inArtifact) {
      const ext = name.split('.').pop();
      const safe = SAFE_NAME[ext] ? SAFE_NAME[ext](name) : name;
      if (!artifactDownloads) { toast('Downloads are not available here. Use Copy code instead.'); return false; }
      artifactDownloads.save({ filename: safe, data: text })
        .then(() => toast(safe === name ? `Saved ${name}` : `Saved ${safe}. Rename it to ${name}.`))
        .catch((e) => toast(e && e.code === 'declined' ? 'Download cancelled' : 'Could not save the file. Use Copy code instead.'));
      return false;
    }
    const blob = new Blob([text], { type: type || 'text/plain' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
    return true;
  }
  function notebook() {
    const g = generate();
    const src = (s) => { const lines = s.split('\n'); return lines.map((l, i) => (i < lines.length - 1 ? l + '\n' : l)); };
    const cells = [{ cell_type: 'markdown', metadata: {}, source: src(`# ${projectName()}\n\nMade with **Torchy**: PyTorch built from blocks. Run the cells from top to bottom (in Colab: *Runtime → Run all*).`) }];
    const code = (s) => ({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: src(s) });
    if (g.header) cells.push(code(g.header));
    for (const p of g.cells) cells.push(code(p));
    return JSON.stringify({
      cells,
      metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' }, accelerator: 'GPU', colab: { provenance: [] } },
      nbformat: 4, nbformat_minor: 5,
    }, null, 1);
  }
  function doExport(kind) {
    render();
    const base = snake(projectName());
    const files = {
      py: [base + '.py', () => lastCode, 'text/x-python'],
      ipynb: [base + '.ipynb', notebook, 'application/x-ipynb+json'],
      torchy: [base + '.torchy', () => JSON.stringify(snapshot(), null, 1), 'application/json'],
    };
    const [name, make, type] = files[kind];
    if (download(name, make(), type)) toast(`Downloaded ${name}`);
  }

  // ------------------------------------------------------------ UI bits
  let toastTimer = 0;
  function toast(msg) {
    const t = $('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove('show'), 2600);
  }
  function confirmBox(title, text, okLabel) {
    return new Promise((resolve) => {
      $('modalTitle').textContent = title;
      $('modalText').textContent = text;
      $('modalOk').textContent = okLabel || 'OK';
      $('modal').hidden = false;
      $('modalOk').focus();
      const done = (v) => { $('modal').hidden = true; $('modalOk').onclick = $('modalCancel').onclick = null; document.removeEventListener('keydown', esc); resolve(v); };
      const esc = (e) => { if (e.key === 'Escape') done(false); };
      document.addEventListener('keydown', esc);
      $('modalOk').onclick = () => done(true);
      $('modalCancel').onclick = () => done(false);
    });
  }

  $('btnNew').onclick = async () => {
    if (ws.getAllBlocks(false).length && !(await confirmBox('Start a new project?', 'This clears the canvas. Export a .torchy file first if you want to keep this one.', 'Clear canvas'))) return;
    loadProject({ name: 'My Torchy project', workspace: null });
    toast('New project');
  };
  $('btnOpen').onclick = () => $('fileOpen').click();
  $('fileOpen').onchange = async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    const p = safeJSON(await f.text());
    if (!p || p.format !== 'torchy' || !p.workspace) { toast('That is not a Torchy project file.'); return; }
    try { loadProject(p); toast(`Opened ${f.name}`); } catch (err) { console.error(err); toast('Could not open that project.'); }
  };

  const menu = $('exportMenu');
  const setMenu = (open) => { menu.hidden = !open; $('btnExport').setAttribute('aria-expanded', String(open)); };
  $('btnExport').onclick = (e) => { e.stopPropagation(); setMenu(menu.hidden); };
  menu.addEventListener('click', (e) => { const b = e.target.closest('[data-export]'); if (b) { setMenu(false); doExport(b.dataset.export); } });
  document.addEventListener('click', (e) => { if (!menu.hidden && !e.target.closest('.menu-wrap')) setMenu(false); });
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); doExport('torchy'); }
    if (e.key === 'Escape') setMenu(false);
  });

  $('btnCopy').onclick = async () => {
    try { await navigator.clipboard.writeText(lastCode); toast('Python copied to the clipboard'); }
    catch (e) {
      const r = document.createRange(); r.selectNodeContents($('code'));
      const s = getSelection(); s.removeAllRanges(); s.addRange(r);
      toast('Press Ctrl+C to copy the selected code');
    }
  };

  $('btnTheme').onclick = () => {
    prefs.theme = prefs.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = prefs.theme;
    ws.setTheme(prefs.theme === 'dark' ? T.themes.dark : T.themes.light);
    savePrefs();
  };

  // tabs
  function showTab(name) {
    prefs.tab = name; savePrefs();
    document.querySelectorAll('.tab').forEach((t) => { const on = t.dataset.tab === name; t.classList.toggle('active', on); t.setAttribute('aria-selected', String(on)); });
    $('panel-code').hidden = name !== 'code';
    $('panel-learn').hidden = name !== 'learn';
  }
  document.querySelectorAll('.tab').forEach((t) => (t.onclick = () => showTab(t.dataset.tab)));

  // splitter
  const side = $('side');
  if (prefs.side) side.style.width = prefs.side + 'px';
  (function () {
    const sp = $('splitter');
    let drag = false;
    sp.addEventListener('pointerdown', (e) => { drag = true; sp.setPointerCapture(e.pointerId); document.body.classList.add('resizing'); });
    sp.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const w = Math.min(Math.max(window.innerWidth - e.clientX, 300), window.innerWidth - 360);
      side.style.width = w + 'px';
      Blockly.svgResize(ws);
    });
    sp.addEventListener('pointerup', () => { if (!drag) return; drag = false; document.body.classList.remove('resizing'); prefs.side = side.offsetWidth; savePrefs(); Blockly.svgResize(ws); });
    sp.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      side.style.width = Math.max(300, side.offsetWidth + (e.key === 'ArrowLeft' ? 40 : -40)) + 'px';
      prefs.side = side.offsetWidth; savePrefs(); Blockly.svgResize(ws);
    });
  })();
  new ResizeObserver(() => Blockly.svgResize(ws)).observe($('blockly'));

  // ------------------------------------------------------------ lessons
  const done = new Set(safeJSON(localStorage.getItem('torchy.done')) || []);
  function lessonList() {
    const list = $('lessonList');
    list.innerHTML = `<div class="learn-head"><h2>Learn PyTorch with blocks</h2><p>Short lessons, each with a ready-made example you can load and change.</p></div>` +
      '<ol class="lessons">' + T.lessons.map((l, i) => `
        <li><button class="lesson-item${done.has(l.id) ? ' done' : ''}" data-lesson="${i}">
          <span class="num">${done.has(l.id) ? '✓' : i}</span>
          <span class="t"><b>${l.title}</b><small>${l.minutes} min${l.example ? ' · has an example' : ''}</small></span>
          <span class="go">›</span>
        </button></li>`).join('') + '</ol>';
    list.querySelectorAll('[data-lesson]').forEach((b) => (b.onclick = () => openLesson(Number(b.dataset.lesson))));
  }
  function openLesson(i) {
    const l = T.lessons[i];
    const el = $('lesson');
    el.innerHTML = `
      <div class="lesson-nav"><button class="btn small" id="lessonBack">‹ All lessons</button><span>Lesson ${i} of ${T.lessons.length - 1}</span></div>
      <h2>${l.title}</h2>
      <div class="lesson-body">${l.body}</div>
      <div class="lesson-actions">
        ${l.example ? '<button class="btn primary" id="lessonLoad">Load example</button>' : ''}
        ${i < T.lessons.length - 1 ? `<button class="btn" id="lessonNext">Next: ${T.lessons[i + 1].title} ›</button>` : ''}
      </div>`;
    $('lessonList').hidden = true;
    el.hidden = false;
    $('panel-learn').scrollTop = 0;
    done.add(l.id);
    try { localStorage.setItem('torchy.done', JSON.stringify([...done])); } catch (e) { /* ignore */ }
    $('lessonBack').onclick = () => { el.hidden = true; $('lessonList').hidden = false; lessonList(); };
    if (l.example) $('lessonLoad').onclick = () => loadExample(l);
    if ($('lessonNext')) $('lessonNext').onclick = () => openLesson(i + 1);
  }
  async function loadExample(l) {
    if (ws.getAllBlocks(false).length && !(await confirmBox(`Load the "${l.title}" example?`, 'It replaces the blocks on the canvas. Export a .torchy file first if you want to keep them.', 'Load example'))) return;
    loadProject({ name: l.title, workspace: T.examples[l.example]() });
    toast('Example loaded. Switch to the Python tab to see the code.');
  }
  $('hintLesson').onclick = () => { showTab('learn'); openLesson(0); };
  T.openLesson = openLesson;
  T.loadExampleNow = (key) => loadProject({ name: (T.lessons.find((l) => l.example === key) || {}).title, workspace: T.examples[key]() });

  // ------------------------------------------------------------ start
  lessonList();
  const saved = safeJSON(localStorage.getItem(STORE));
  if (saved && saved.workspace) {
    try { loadProject(saved); } catch (e) { console.error(e); loadProject({ name: 'Your first tensor', workspace: T.examples.hello() }); }
    showTab(prefs.tab === 'learn' ? 'learn' : 'code');
  } else {
    loadProject({ name: 'Your first tensor', workspace: T.examples.hello() });
    showTab('learn');
    openLesson(0);
  }
  T.ws = ws;
  T.generate = () => fullPython(generate());
})();
