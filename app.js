const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
let gallery, featured = [], selected = null, cmpSelected = null, view = "front", cmpView = "front";
const state = {
  theme: params.get("theme") || "",
  task: params.get("task") || "",
  page: Math.max(1, Number.parseInt(params.get("page"), 10) || 1),
};
const cmpState = {
  theme: "", page: 1,
  methods: new Set(["trellis2", "pixal3d", "sparc3d", "ultrashape", "ours"]),
};
let pageSize = 0;
let cmpPageSize = 0;

document.querySelectorAll(".interactive-panel").forEach(panel => {
  const centerOnClick = event => {
    if (!event.target.closest("button")) return;
    const bounds = panel.getBoundingClientRect();
    window.scrollTo({ top: Math.round(window.scrollY + bounds.top + (bounds.height - window.innerHeight) / 2), behavior: "instant" });
  };
  panel.addEventListener("click", centerOnClick, true);
  panel.addEventListener("click", centerOnClick);
});

function fitPage(container, pageState, previousSize, columns, itemHeight, metadataHeight) {
  const gap = parseFloat(getComputedStyle(container).rowGap) || 0;
  const panel = container.parentElement;
  const panelStyle = getComputedStyle(panel);
  let chrome = ["paddingTop", "paddingBottom", "borderTopWidth", "borderBottomWidth"]
    .reduce((sum, key) => sum + parseFloat(panelStyle[key]), 0);
  for (const child of panel.children) {
    const style = getComputedStyle(child);
    if (child === container || style.display === "none") continue;
    chrome += child.getBoundingClientRect().height + parseFloat(style.marginTop) + parseFloat(style.marginBottom);
  }
  const available = Math.max(0, window.innerHeight - chrome);
  const mobile = matchMedia("(max-width:600px), (pointer:coarse)").matches;
  if (mobile) itemHeight = Math.min(itemHeight, Math.max(metadataHeight + 80, (available - gap) / 2));
  const rows = Math.max(mobile ? 2 : 1, Math.floor((available + gap) / (itemHeight + gap)));
  const size = columns * rows;
  if (previousSize && size !== previousSize) {
    pageState.page = Math.floor((pageState.page - 1) * previousSize / size) + 1;
  }
  container.style.setProperty("--item-height", `${itemHeight}px`);
  container.style.height = `${rows * itemHeight + (rows - 1) * gap}px`;
  container.dataset.pageSize = size;
  return size;
}
const tasks = {
  generation: "Generation", editing: "Editing",
  refinement: "Refinement", reconstruction: "Reconstruction",
};
const viewNames = {
  front: "Front", front_left: "Front left", left: "Left",
  back: "Back", right: "Right", front_right: "Front right", top: "Top",
};
const text = pair => pair[1];
const caption = record => text(record.caption || record.title);
const displayId = record => record.id;
function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}
function syncURL() {
  const query = new URLSearchParams();
  for (const key of ["theme", "task"]) if (state[key]) query.set(key, state[key]);
  if (selected && $("detail").open) query.set("case", displayId(selected));
  if (state.page > 1) query.set("page", state.page);
  history.replaceState(null, "", `${location.pathname}${query.size ? `?${query}` : ""}${location.hash}`);
}
function tabs(container, dictionary, current, onChange) {
  container.replaceChildren();
  for (const [key, label] of Object.entries({"": "All", ...dictionary})) {
    const button = element("button", "", label);
    button.setAttribute("aria-pressed", String(key === current));
    button.onclick = () => onChange(key);
    container.append(button);
  }
}
function image(src, alt, lazy = true) {
  const img = element("img");
  img.src = src;
  img.alt = alt;
  img.width = img.height = 384;
  img.loading = lazy ? "lazy" : "eager";
  img.decoding = "async";
  return img;
}
function renderGallery() {
  const grid = $("results");
  const style = getComputedStyle(grid);
  const columns = style.gridTemplateColumns.split(" ").length;
  const imageSize = parseFloat(style.gridTemplateColumns) - 18;
  pageSize = fitPage(grid, state, pageSize, columns, imageSize + 50, 50);
  grid.style.setProperty("--thumb-size", `${parseFloat(grid.style.getPropertyValue("--item-height")) - 50}px`);
  const records = gallery.records.filter(record =>
    !state.theme || record.theme === state.theme);
  const pages = Math.max(1, Math.ceil(records.length / pageSize));
  state.page = Math.min(state.page, pages);
  $("result-count").textContent = `${records.length} results / ${gallery.records.length} total`;
  $("page").textContent = `${state.page} / ${pages}`;
  $("prev").disabled = state.page === 1;
  $("next").disabled = state.page === pages;
  const fragment = document.createDocumentFragment();
  for (const record of records.slice((state.page - 1) * pageSize, state.page * pageSize)) {
    const button = element("button", "result");
    button.dataset.promptId = displayId(record);
    const label = element("div", "result-caption");
    label.title = `${displayId(record)} · ${caption(record)}`;
    label.append(element("p", "", displayId(record)), element("h3", "", caption(record)));
    button.append(image(record.media.thumb, caption(record)), label);
    button.onclick = () => openDetail(record);
    fragment.append(button);
  }
  if (!records.length) fragment.append(element("p", "empty",
    "No results in this theme."));
  $("results").replaceChildren(fragment);
  syncURL();
}
function renderControls() {
  tabs($("theme-tabs"), gallery.themes, state.theme, theme => {
    state.theme = theme; state.page = 1; renderControls(); renderGallery();
  });
}
function showLightbox(src, alt) {
  $("large-image").src = src;
  $("large-image").alt = alt;
  $("lightbox").showModal();
}
function openDetail(record) {
  selected = record; view = "front";
  renderDetail();
  $("detail").showModal();
  syncURL();
}
function renderDetail() {
  const record = selected;
  $("detail-title").textContent = caption(record);
  $("detail-id").textContent = displayId(record);
  $("detail-id").title = record.id;
  let records = gallery.records.filter(r => !state.theme || r.theme === state.theme);
  let idx = records.findIndex(r => r.id === record.id);
  if (idx < 0) {
    records = gallery.records;
    idx = records.findIndex(r => r.id === record.id);
  }
  if ($("detail-prev") && $("detail-next")) {
    $("detail-prev").disabled = idx <= 0;
    $("detail-next").disabled = idx < 0 || idx >= records.length - 1;
    $("detail-prev").onclick = () => {
      if (idx > 0) { selected = records[idx - 1]; renderDetail(); syncURL(); }
    };
    $("detail-next").onclick = () => {
      if (idx >= 0 && idx < records.length - 1) { selected = records[idx + 1]; renderDetail(); syncURL(); }
    };
  }
  $("rgb").src = record.media.color;
  $("rgb").alt = "RGB input reference";
  $("render").src = record.media[view];
  $("render").alt = `Generated mesh render · ${viewNames[view]}`;
  $("prompt").textContent = text(record.prompt);
  $("views").replaceChildren();
  for (const key of gallery.views) {
    const button = element("button", "", viewNames[key]);
    button.setAttribute("aria-pressed", String(key === view));
    button.onclick = () => {
      view = key;
      $("render").src = record.media[view];
      $("render").alt = `Generated mesh render · ${viewNames[view]}`;
      [...$("views").children].forEach((node, i) =>
        node.setAttribute("aria-pressed", String(gallery.views[i] === view)));
    };
    $("views").append(button);
  }
}
function renderFeatured() {
  if (!$("task-tabs")) return;
  tabs($("task-tabs"), tasks, state.task, task => {
    state.task = task; renderFeatured(); syncURL();
  });
  document.querySelectorAll("video").forEach(video => video.pause());
  document.querySelectorAll(".case-block").forEach(block => {
    const supported = (block.dataset.tasks || "").split(/\s+/);
    block.hidden = Boolean(state.task && !supported.includes(state.task));
  });
  document.querySelectorAll("[data-task]").forEach(node => {
    node.hidden = Boolean(state.task && node.dataset.task !== state.task);
  });
}

(function initShowcaseTabs() {
  function bindTabGroup(tabsId, tabAttr, panelAttr) {
    const bar = $(tabsId);
    if (!bar) return;
    const buttons = [...bar.querySelectorAll(`[data-${tabAttr}]`)];
    const container = bar.closest(".showcase-shell") || document;
    const panels = [...container.querySelectorAll(`[data-${panelAttr}]`)];
    function activate(key) {
      buttons.forEach(btn => {
        const on = btn.getAttribute(`data-${tabAttr}`) === key;
        btn.classList.toggle("is-active", on);
        btn.setAttribute("aria-pressed", String(on));
      });
      panels.forEach(panel => {
        const on = panel.getAttribute(`data-${panelAttr}`) === key;
        if (!on) panel.querySelectorAll("video").forEach(v => v.pause());
        panel.hidden = !on;
      });
    }
    buttons.forEach(btn => btn.addEventListener("click", () => activate(btn.getAttribute(`data-${tabAttr}`))));
  }
  bindTabGroup("wf-tabs", "wf", "wf-panel");
  bindTabGroup("cap-tabs", "cap", "cap-panel");

  document.querySelectorAll("[data-subtabs]").forEach(bar => {
    const group = bar.getAttribute("data-subtabs");
    const buttons = [...bar.querySelectorAll("[data-sub]")];
    const panels = [...document.querySelectorAll(`[data-subpanel^="${group}:"]`)];
    buttons.forEach(btn => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-sub");
        buttons.forEach(b => {
          const on = b.getAttribute("data-sub") === key;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-pressed", String(on));
        });
        panels.forEach(p => {
          p.hidden = p.getAttribute("data-subpanel") !== `${group}:${key}`;
        });
      });
    });
  });

  document.querySelectorAll("[data-ba]").forEach(slider => {
    const range = slider.querySelector(".ba-range");
    if (!range) return;
    const update = () => slider.style.setProperty("--pos", `${range.value}%`);
    range.addEventListener("input", update);
    update();
  });
})();
function renderHero() {
  const strip = $("hero-strip");
  if (!strip) return;
  const chosen = ["dio_015", "chr_058", "rob_003", "dio_006"]
    .map(id => gallery.records.find(record => record.id === id)).filter(Boolean);
  strip.replaceChildren();
  for (const record of chosen) {
    const item = element("div", "teaser-item");
    item.append(image(record.media.front, caption(record), false));
    strip.append(item);
  }
}
function getFilteredCmpRecords() {
  return gallery.records.filter(record =>
    !cmpState.theme || record.theme === cmpState.theme);
}
function renderCmpControls() {
  if (!$("cmp-theme-tabs")) return;
  tabs($("cmp-theme-tabs"), gallery.themes, cmpState.theme, theme => {
    cmpState.theme = theme; cmpState.page = 1; renderCmpControls(); renderComparison();
  });
  const methodsBar = $("cmp-methods");
  methodsBar.replaceChildren();
  for (const m of (gallery.baseline_methods || [])) {
    const active = cmpState.methods.has(m.id);
    const btn = element("button", "", text(m.label));
    btn.setAttribute("aria-pressed", String(active));
    btn.onclick = () => {
      if (cmpState.methods.has(m.id) && cmpState.methods.size > 1) {
        cmpState.methods.delete(m.id);
      } else {
        cmpState.methods.add(m.id);
      }
      renderCmpControls();
      renderComparison();
    };
    methodsBar.append(btn);
  }
}
function renderComparison() {
  if (!$("cmp-list") || !gallery.baseline_methods) return;
  const records = getFilteredCmpRecords();
  const visibleMethods = gallery.baseline_methods.filter(m => cmpState.methods.has(m.id));
  const list = $("cmp-list");
  const imageSize = Math.min(250, Math.max(100, (list.clientWidth - 30) / (visibleMethods.length + 1) - 24));
  cmpPageSize = fitPage(list, cmpState, cmpPageSize, 1, imageSize + 62, 62);
  list.style.setProperty("--image-size", `${parseFloat(list.style.getPropertyValue("--item-height")) - 62}px`);
  const pages = Math.max(1, Math.ceil(records.length / cmpPageSize));
  cmpState.page = Math.min(cmpState.page, pages);
  $("cmp-count").textContent = `${records.length} cases · comparing ${visibleMethods.length} methods side-by-side`;
  $("cmp-page").textContent = `${cmpState.page} / ${pages}`;
  $("cmp-prev").disabled = cmpState.page === 1;
  $("cmp-next").disabled = cmpState.page === pages;

  const fragment = document.createDocumentFragment();
  const pageRecords = records.slice((cmpState.page - 1) * cmpPageSize, cmpState.page * cmpPageSize);
  for (const record of pageRecords) {
    const row = element("article", "cmp-row");
    row.dataset.promptId = displayId(record);
    const titleWrap = element("h3", "cmp-row-title");
    titleWrap.append(
      element("span", "cmp-row-id", displayId(record)),
      element("span", "", caption(record))
    );
    row.append(titleWrap);

    const grid = element("div", "cmp-grid");
    grid.style.setProperty("--cmp-cols", String(1 + visibleMethods.length));

    const inputCell = element("button", "cmp-cell");
    inputCell.type = "button";
    inputCell.append(
      element("span", "cmp-cell-name", "RGB Input"),
      image(record.media.color, `${caption(record)} RGB`)
    );
    inputCell.onclick = () => openCmpModal(record);
    grid.append(inputCell);

    for (const m of visibleMethods) {
      const b = (record.baselines && record.baselines[m.id]) || {};
      const cell = element("button", `cmp-cell${m.is_ours ? " is-ours" : ""}`);
      cell.type = "button";
      const imgNode = image(b.thumb || b.front || record.media.thumb, `${caption(record)} - ${text(m.label)}`);
      cell.append(element("span", "cmp-cell-name", text(m.label)), imgNode);
      cell.onclick = () => openCmpModal(record);
      grid.append(cell);
    }
    row.append(grid);
    fragment.append(row);
  }
  if (!pageRecords.length) {
    fragment.append(element("p", "empty",
      "No cases in this theme."));
  }
  $("cmp-list").replaceChildren(fragment);
}
function openCmpModal(record) {
  cmpSelected = record;
  cmpView = "front";
  renderCmpModal();
  if (!$("cmp-modal").open) $("cmp-modal").showModal();
}
function renderCmpModal() {
  const record = cmpSelected;
  if (!record || !$("cmp-modal")) return;
  $("cmp-modal-id").textContent = displayId(record);
  $("cmp-modal-id").title = record.id;
  $("cmp-modal-title").textContent = caption(record);

  const viewsBar = $("cmp-modal-views");
  if (viewsBar) {
    viewsBar.replaceChildren();
    for (const key of gallery.views) {
      const button = element("button", "", viewNames[key]);
      button.setAttribute("aria-pressed", String(key === cmpView));
      button.onclick = () => { cmpView = key; renderCmpModal(); };
      viewsBar.append(button);
    }
  }

  const records = getFilteredCmpRecords();
  const idx = records.findIndex(r => r.id === record.id);
  $("cmp-modal-prev").disabled = idx <= 0;
  $("cmp-modal-next").disabled = idx < 0 || idx >= records.length - 1;
  $("cmp-modal-prev").onclick = () => { if (idx > 0) { cmpSelected = records[idx - 1]; renderCmpModal(); } };
  $("cmp-modal-next").onclick = () => { if (idx >= 0 && idx < records.length - 1) { cmpSelected = records[idx + 1]; renderCmpModal(); } };

  const grid = $("cmp-modal-grid");
  grid.replaceChildren();

  const inCard = element("div", "cmp-modal-card");
  const inBtn = element("button", "image-button");
  inBtn.type = "button";
  const inImg = image(record.media.color, `${caption(record)} RGB`, false);
  inImg.width = inImg.height = 768;
  inBtn.append(inImg);
  inBtn.onclick = () => showLightbox(record.media.color, `${caption(record)} · RGB Input`);
  inCard.append(element("strong", "", "RGB Input Reference"), inBtn);
  grid.append(inCard);

  const viewLabel = viewNames[cmpView];
  for (const m of (gallery.baseline_methods || [])) {
    const b = (record.baselines && record.baselines[m.id]) || {};
    const card = element("div", `cmp-modal-card${m.is_ours ? " is-ours" : ""}`);
    const btn = element("button", "image-button");
    btn.type = "button";
    const fullSrc = b[cmpView] || b.front || record.media[cmpView] || record.media.front;
    const imgNode = image(fullSrc, `${caption(record)} · ${text(m.label)} · ${viewLabel}`, false);
    imgNode.width = imgNode.height = 768;
    btn.append(imgNode);
    btn.onclick = () => showLightbox(fullSrc, `${caption(record)} · ${text(m.label)} · ${viewLabel}`);
    card.append(element("strong", "", text(m.label)), btn);
    grid.append(card);
  }
}
function renderAll() {
  renderControls(); renderGallery(); renderCmpControls(); renderComparison(); renderFeatured(); renderHero();
  if (selected) renderDetail();
  if (cmpSelected) renderCmpModal();
}
for (const [id, delta] of [["prev", -1], ["next", 1]]) $(id).onclick = () => {
  state.page += delta; renderGallery();
};
for (const [id, delta] of [["cmp-prev", -1], ["cmp-next", 1]]) if ($(id)) $(id).onclick = () => {
  cmpState.page += delta; renderComparison();
};
if ($("close-cmp-modal")) $("close-cmp-modal").onclick = () => $("cmp-modal").close();
$("rgb-zoom").onclick = () => showLightbox($("rgb").src, $("rgb").alt);
$("render-zoom").onclick = () => showLightbox($("render").src, $("render").alt);
document.querySelectorAll(".zoomable").forEach(button => {
  button.onclick = () => {
    const img = button.querySelector("img.is-active") || button.querySelector("img");
    if (img) showLightbox(img.dataset.zoomSrc || img.src, img.alt);
  };
});

(function initHeroTaskShowcase() {
  const stage = $("hero-stage");
  const tabsWrap = $("hero-task-tabs");
  const activeTaskLabel = $("hero-active-task");
  if (!stage || !tabsWrap) return;
  const HERO_TASKS = [
    { key: "asset", en: "Asset Generation" },
    { key: "scene", en: "Scene Generation" },
    { key: "part",  en: "Part Decomposition" },
    { key: "edit",  en: "Multi-Turn Editing" },
    { key: "recon", en: "Generative Reconstruction" },
  ];
  const chips = [...tabsWrap.querySelectorAll(".hero-task-chip")];
  const slides = [...stage.querySelectorAll(".hero-task-slide")];
  const bgPanels = [...stage.querySelectorAll(".hero-bg-panel")];
  let idx = 0;
  let timer = null;
  const INTERVAL_MS = 4500;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  function setTask(nextIdx) {
    idx = (nextIdx + HERO_TASKS.length) % HERO_TASKS.length;
    const item = HERO_TASKS[idx];
    stage.dataset.heroTask = item.key;
    chips.forEach((chip, i) => {
      const on = i === idx;
      chip.classList.toggle("is-active", on);
      chip.setAttribute("aria-pressed", String(on));
      if (on) {
        // Restart progress bar animation cleanly
        chip.style.animation = "none";
        void chip.offsetWidth;
        chip.style.animation = "";
      }
    });
    slides.forEach(slide => {
      slide.classList.toggle("is-active", slide.dataset.taskKey === item.key);
    });
    bgPanels.forEach(panel => {
      panel.classList.toggle("is-active", panel.dataset.taskKey === item.key);
    });
    if (activeTaskLabel) activeTaskLabel.textContent = item.en;
  }
  function startTimer() {
    if (reducedMotion) return;
    if (timer) clearInterval(timer);
    timer = setInterval(() => setTask(idx + 1), INTERVAL_MS);
  }

  chips.forEach((chip, i) => {
    chip.addEventListener("click", () => {
      setTask(i);
      clearInterval(timer);
      stage.classList.add("is-manual");
    });
  });
  setTask(0);
  startTimer();
})();
$("close-detail").onclick = () => $("detail").close();
$("detail").addEventListener("close", syncURL);
$("close-lightbox").onclick = () => $("lightbox").close();
$("lightbox").addEventListener("close", () => $("large-image").removeAttribute("src"));
for (const id of ["detail", "cmp-modal", "lightbox"]) if ($(id)) $(id).addEventListener("click", event => {
  const rect = $(id).getBoundingClientRect();
  if (event.target === $(id) &&
      (event.clientX < rect.left || event.clientX > rect.right ||
       event.clientY < rect.top || event.clientY > rect.bottom)) $(id).close();
});
async function loadJSON(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}
function drawBlockDomains() {
  // Project the three visible faces of each occupied block, back to front.
  const faces = [
    [1, 0, 0, "M10 1l-4 3v-10l4-3Z"],
    [0, 1, 0, "M-4 3l10 1v-10l-10-1Z"],
    [0, 0, 1, "M0-10l10 1l-4 3l-10-1Z"],
  ];
  const colors = {
    target: ["#b8c7bb", "#dce8da", "#f1f3ed", "#2f6156"],
    context: ["#183e34", "#2f6156", "#48796a", "#b8c7bb"],
    host: ["#d1d3cd", "#eceee9", "#fcfbf8", "#a4aaa3"],
  };
  function draw(id, width, depth, height, block) {
    const cells = [];
    for (let z = 0; z < height; z++) {
      for (let y = 0; y < depth; y++) {
        for (let x = 0; x < width; x++) {
          const kind = block(x, y, z);
          if (kind) cells.push({x, y, z, kind, order: x + y + z});
        }
      }
    }
    const scale = Math.min(148 / (10 * width + 4 * depth), 106 / (width + 3 * depth + 10 * height));
    const cx = (10 * width - 4 * depth) / 2;
    const cy = (width + 3 * depth - 10 * height) / 2;
    const group = $(id);
    group.setAttribute("transform", `translate(80 60) scale(${scale}) translate(${-cx} ${-cy})`);
    for (const {x, y, z, kind} of cells.sort((a, b) => a.order - b.order)) {
      faces.forEach(([dx, dy, dz, path], i) => {
        if (x+dx < width && y+dy < depth && z+dz < height && block(x+dx, y+dy, z+dz)) return;
        const face = document.createElementNS("http://www.w3.org/2000/svg", "path");
        face.setAttribute("d", path);
        face.setAttribute("transform", `translate(${10*x - 4*y} ${x + 3*y - 10*z})`);
        face.setAttribute("fill", colors[kind][i]);
        face.setAttribute("stroke", colors[kind][3]);
        group.appendChild(face);
      });
    }
  }

  draw("target-box", 8, 8, 8, () => "target");
  draw("handle-blocks", 5, 3, 7, () => "target");
  function cupWall(x, y, z) {
    const radius = 5 + z / 10;
    const r = Math.hypot(x - 6, y - 6);
    return Math.abs(r - radius) <= .65 || (z === 0 && r < radius);
  }
  function roundHandle(x, y, z) {
    return x >= 12 && y === 6 && Math.abs(Math.hypot(x - 13, z - 5) - 3.5) <= .65;
  }
  draw("surface-shell", 18, 13, 11, (x, y, z) =>
    cupWall(x, y, z) || roundHandle(x, y, z) ? "target" : null);
  draw("handle-edit", 18, 13, 11, (x, y, z) => {
    const joint = z === 2 || z === 8;
    if (y === 6 && x >= 11 && x <= 16 && (joint || (x === 16 && z > 2 && z < 8))) return "target";
    if (!cupWall(x, y, z)) return null;
    const nearJoint = Math.abs(z - 2) <= 1 || Math.abs(z - 8) <= 1;
    return x >= 10 && Math.abs(y - 6) <= 2 && nearJoint ? "context" : "host";
  });
  draw("context-halo", 18, 13, 11, (x, y, z) => {
    if (roundHandle(x, y, z)) return "host";
    if (!cupWall(x, y, z)) return null;
    const offset = Math.max(Math.abs(x - 7), Math.abs(z - 5));
    if (y < 9 || offset > 3) return "host";
    return offset === 3 ? "context" : "target";
  });

  // Extend a hollow pitched-roof building across the shared x = 7/8 boundary.
  function building(x, y, z) {
    const roof = 9 - Math.abs(y - 4);
    const wall = x === 0 || x === 15 || y === 0 || y === 8;
    const window = y === 8 && x % 4 >= 1 && x % 4 <= 2 && (z === 2 || z === 3);
    return z === roof || (wall && z < roof && !window);
  }
  draw("building-start", 16, 9, 10, (x, y, z) => x < 8 && building(x, y, z) ? "host" : null);
  draw("extension", 16, 9, 10, (x, y, z) =>
    building(x, y, z) ? (x < 7 ? "host" : x === 7 ? "context" : "target") : null);
  draw("building-end", 16, 9, 10, (x, y, z) => building(x, y, z) ? "host" : null);
}

drawBlockDomains();
Promise.all([loadJSON("data/gallery.json"), loadJSON("data/featured.json")])
  .then(([data, selections]) => {
    gallery = data; featured = selections;
    gallery.themes = Object.fromEntries(Object.entries(data.themes).map(([key, labels]) => [key, text(labels)]));
    for (const [key, dictionary] of [["theme", data.themes], ["task", tasks]]) {
      if (!Object.hasOwn(dictionary, state[key])) state[key] = "";
    }
    $("load-status").hidden = true; renderAll();
    let lastW = window.innerWidth, lastH = window.innerHeight;
    const resizeBoards = () => {
      lastW = window.innerWidth;
      lastH = window.innerHeight;
      renderGallery();
      renderComparison();
    };
    const observer = new ResizeObserver(resizeBoards);
    observer.observe($("results"));
    observer.observe($("cmp-list"));
    window.addEventListener("resize", resizeBoards);
    setInterval(() => {
      if (window.innerWidth !== lastW || window.innerHeight !== lastH) resizeBoards();
    }, 40);
    const caseId = params.get("case");
    const target = caseId && gallery.records.find(r =>
      r.id === caseId || r.source_path?.replace(/^assets\/eval\//, "") === caseId
      || r.source_path?.split("/").at(-1) === caseId);
    if (target) openDetail(target);
  }).catch(error => {
    $("load-status").textContent = "Unable to load results. Please refresh.";
    console.error(error);
  });
