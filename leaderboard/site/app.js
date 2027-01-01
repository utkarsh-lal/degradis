/* Degradis leaderboard. Renders data/leaderboard.json (built by leaderboard/build_leaderboard.py).
   Everything that comes from a submission is inserted as text, never as HTML. */
"use strict";

const BIBTEX = `@misc{lal2026degradis,
  author       = {Lal, Utkarsh and Hegde, Anusha and Chikkankod, Arjun Vinayak},
  title        = {Degradis: A Severity-Controlled Corruption-Robustness Benchmark for
                  Visual Document Retrieval},
  year         = {2026},
  note         = {Data and code: doi:10.5281/zenodo.24406003}
}`;

const TYPE_LABEL = {
  defocus_blur: "Defocus blur", motion_blur: "Motion blur", ink_bleed: "Ink bleed", pixelate: "Pixelate",
  rotation: "Rotation", resolution_loss: "Resolution loss", contrast: "Contrast", perspective: "Perspective",
  brightness: "Brightness", jpeg_compression: "JPEG", shadow_lighting: "Shadow lighting", bad_photocopy: "Bad photocopy",
};
// three rankings: visual systems, those trained on damaged pages, and the OCR pipelines (shown without a rank)
const groupOf = e => e.ranking;
const GROUPS = { main: "Visual retrievers", trained_on_damage: "Trained on damaged pages: ranked separately" };
const YESNO = { yes: "yes", no: "no", unknown: "not stated" };
const GRID_TEXT = { main: "main: clean pages and the seven heavy conditions", reduced: "reduced: severities 2 and 4 of all 12 types",
                    full: "full: severities 1–4 of all 12 types" };
const VECTORS = { multi: "multi-vector", single: "single-vector", keyword: "keyword" };

// ---------------------------------------------------------------- small DOM helpers
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) node.append(c);
  return node;
}
function safeLink(url, text) {
  if (typeof url !== "string" || !url.startsWith("https://")) return document.createTextNode(text || "");
  return el("a", { href: url, rel: "noopener", text: text || url });
}
const fmt = (v, d = 3) => (v === null || v === undefined ? "—" : v.toFixed(d));

// ---------------------------------------------------------------- tables
/* columns: {key, label, get(entry) -> number|null, num, left, render(entry) -> Node, title}
   options: {defaultKey, defaultDir, groupOf(entry) -> string|null, groupLabel(group), ranked(entry)} */
function sortableTable(host, entries, columns, options) {
  let sortKey = options.defaultKey, sortDir = options.defaultDir || "desc";
  const open = new Set();
  const table = el("table");
  if (options.caption) table.append(el("caption", { text: options.caption }));
  const thead = el("thead"), tbody = el("tbody");
  table.append(thead, tbody);
  host.replaceChildren(table);

  function header() {
    const tr = el("tr");
    for (const col of columns) {
      const th = el("th", { scope: "col", class: col.left ? "left" : null, title: col.title || null });
      if (col.get) {
        const b = el("button", { type: "button", text: col.label });
        b.addEventListener("click", () => {
          if (sortKey === col.key) sortDir = sortDir === "desc" ? "asc" : "desc";
          else { sortKey = col.key; sortDir = col.lowerIsBetter ? "asc" : "desc"; }
          draw();
        });
        th.append(b);
        if (sortKey === col.key) th.setAttribute("aria-sort", sortDir === "desc" ? "descending" : "ascending");
      } else th.textContent = col.label;
      tr.append(th);
    }
    thead.replaceChildren(tr);
  }

  function body() {
    const col = columns.find(c => c.key === sortKey);
    const cmp = (a, b) => {
      const va = col.get(a), vb = col.get(b);
      if (va === null && vb === null) return a.name.localeCompare(b.name);
      if (va === null) return 1;
      if (vb === null) return -1;
      return sortDir === "desc" ? vb - va : va - vb;
    };
    const groups = new Map();
    for (const e of entries) {
      const g = options.groupOf ? options.groupOf(e) : "";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(e);
    }
    for (const g of options.always || []) if (!groups.has(g)) groups.set(g, []);  // shown even without entries
    const rows = [];
    const order = Object.keys(GROUPS);
    const inOrder = [...groups].sort((a, b) => (order.indexOf(a[0]) + 1 || 99) - (order.indexOf(b[0]) + 1 || 99));
    for (const [g, list] of inOrder) {
      if (g && options.groupLabel) {
        rows.push(el("tr", { class: "group" }, el("td", { colspan: String(columns.length), text: options.groupLabel(g) })));
        if (!list.length) rows.push(el("tr", { class: "none" }, el("td", { colspan: String(columns.length), text: "No entries yet" })));
      }
      let rank = 0;
      for (const e of [...list].sort(cmp)) {
        const ranked = (!options.ranked || options.ranked(e)) && col.get(e) !== null;
        if (ranked) rank += 1;
        const tr = el("tr");
        for (const c of columns) {
          if (c.key === "rank") { tr.append(el("td", { class: "rank num", text: ranked ? String(rank) : "" })); continue; }
          if (c.key === "system") { tr.append(el("td", { class: "left" }, systemCell(e, open, draw))); continue; }
          if (c.render) { tr.append(el("td", { class: c.left ? "left" : null }, c.render(e))); continue; }
          const v = c.get(e);
          tr.append(el("td", { class: "num" + (v === null ? " na" : ""), text: fmt(v, c.digits ?? 3),
                               "aria-label": v === null ? "not available" : null }));
        }
        rows.push(tr);
        if (open.has(e.slug)) {
          rows.push(el("tr", { class: "details" }, el("td", { colspan: String(columns.length) }, details(e))));
        }
      }
    }
    tbody.replaceChildren(...rows);
  }

  function draw() { header(); body(); }
  draw();
}

function systemCell(e, open, redraw) {
  const isOpen = open.has(e.slug);
  const btn = el("button", { type: "button", class: "expand", "aria-expanded": isOpen ? "true" : "false",
                             "aria-label": `Details of ${e.name}`, text: isOpen ? "▾" : "▸" });
  btn.addEventListener("click", () => {
    if (open.has(e.slug)) open.delete(e.slug); else open.add(e.slug);
    redraw();
  });
  const parts = [btn, el("span", { class: "name", text: e.name })];
  return el("div", { class: "sys" }, parts);
}

function statusTag(e) {
  const label = { paper: "paper", verified: "verified", recalculated: "recalculated", "self-reported": "self-reported" }[e.verification] || e.verification;
  const title = {
    paper: "Run by the authors for the paper",
    verified: "Re-run and confirmed by the maintainers",
    recalculated: "The check worked out the hard-set scores again from the model's ten best pages for each question. The model was not run again.",
    "self-reported": "Submitted results; checked for completeness, not re-run",
  }[e.verification] || "";
  return el("span", { class: `tag ${e.verification}`, title, text: label });
}

function details(e) {
  const dl = el("dl");
  const add = (k, v) => { if (v !== null && v !== undefined && v !== "") dl.append(el("dt", { text: k }), el("dd", {}, v)); };
  add("Model", e.model_id);
  add("Backbone", e.backbone + (e.parameters_billion ? ` · ${e.parameters_billion}B parameters` : ""));
  add("Checkpoint", safeLink(e.url, e.url));
  if (e.revision) add("Revision", e.revision);
  if (e.paper_url) add("Paper", safeLink(e.paper_url, e.paper_url));
  add("License", e.license);
  add("Conditions run", e.kind === "ocr" ? null : GRID_TEXT[e.grid]);
  const d = e.disclosure || {};
  add("Trained on hard-set data", YESNO[d.hard_set_test_overlap]);
  add("Trained on ViDoRe V1 test data", YESNO[d.vidore_v1_test_overlap]);
  add("Trained on damaged pages", YESNO[d.corruption_augmented_training]);
  add("Damage used in training", d.corruption_training_details);
  add("Submitted by", `${e.submitted_by} · ${e.date}`);
  if (e.lookalike) add("Look-alike source", e.lookalike.source);
  if (e.notes) add("Notes", e.notes);
  return el("div", { class: "details" }, dl);
}

// ---------------------------------------------------------------- views
function vidoreView(data) {
  const cols = [
    { key: "rank", label: "#" },
    { key: "system", label: "System", left: true },
    { key: "vectors", label: "Type", left: true, render: e => document.createTextNode(VECTORS[e.vectors] || e.vectors) },
    { key: "heavy", label: "nDCG@5 under heavy damage", get: e => e.vidore.heavy,
      title: "Retrieval quality averaged over the seven heavy conditions: level s4 of the types that make text hardest to read" },
    { key: "damaged", label: "nDCG@5, all 48 conditions", get: e => e.vidore.damaged,
      title: "Retrieval quality averaged over all 48 corrupted conditions" },
    { key: "clean", label: "Clean nDCG@5", get: e => e.vidore.clean, title: "Retrieval quality on undamaged pages" },
    { key: "mean_r", label: "Mean R", get: e => (e.kind === "visual" ? e.vidore.mean_r : null),
      title: "Share of clean quality kept, averaged over all 48 corrupted conditions" },
    { key: "mean_r_s24", label: "Mean R (s2, s4)", get: e => e.vidore.mean_r_s24, title: "The same over severities 2 and 4 only" },
    { key: "r_def", label: "R, strongest defocus", get: e => e.vidore.r_defocus_s4, title: "R under defocus blur at severity 4" },
    { key: "mce", label: "retr-mCE", get: e => e.vidore.retr_mce, lowerIsBetter: true,
      title: "Error relative to Tesseract → BM25 (lower is better)" },
    { key: "rmce", label: "Rel. mCE", get: e => e.vidore.rel_mce, lowerIsBetter: true,
      title: "Added error relative to Tesseract → BM25 (lower is better)" },
    { key: "status", label: "Status", left: true, render: statusTag },
  ];
  const ocrCols = cols.map(c => (c.key === "mean_r" ? { ...c, get: e => e.vidore.mean_r } : c));
  sortableTable(document.getElementById("t-vidore"), data.entries.filter(e => e.vidore), ocrCols, {
    defaultKey: "heavy", groupOf,
    groupLabel: g => GROUPS[g] || "OCR pipelines: on their own subsets of ViDoRe V1, not ranked with the visual systems",
    ranked: e => e.kind === "visual",
  });
}

function hardView(data) {
  const entries = data.entries.filter(e => e.hard);
  const cols = [
    { key: "rank", label: "#" },
    { key: "system", label: "System", left: true },
    { key: "vectors", label: "Type", left: true, render: e => document.createTextNode(VECTORS[e.vectors] || e.vectors) },
    { key: "heavy", label: "nDCG@5 under heavy damage", get: e => e.hard.heavy,
      title: "Retrieval quality averaged over the seven heavy conditions: level s4 of the types that make text hardest to read" },
    { key: "d1", label: "Clean nDCG@5, D1", get: e => e.hard.clean_d1 },
    { key: "d2", label: "Clean nDCG@5, D2", get: e => e.hard.clean_d2 },
    { key: "r_heavy", label: "R under heavy damage", get: e => e.hard.r_heavy,
      title: "Share of clean quality kept, averaged over the seven heavy conditions" },
    { key: "real", label: "R on real captures", get: e => e.real_captures,
      title: "Share of clean quality kept on real scans and photos (Real5-OmniDocBench). For non-commercial research only" },
    { key: "damaged", label: "nDCG@5, all 48 conditions", get: e => e.hard.damaged,
      title: "Retrieval quality averaged over all 48 corrupted conditions; needs the full grid" },
    { key: "mean_r", label: "Mean R", get: e => e.hard.mean_r, title: "Share of clean quality kept over all conditions run; needs the full or the reduced grid" },
    { key: "status", label: "Status", left: true, render: statusTag },
  ];
  sortableTable(document.getElementById("t-hard"), entries, cols, {
    defaultKey: "heavy", groupOf, always: ["trained_on_damage"],
    groupLabel: g => GROUPS[g] || "OCR pipelines: seven conditions, only three of them heavy, so no rank",
    ranked: e => e.kind === "visual",
  });
}

function lookalikeView(data) {
  const entries = data.entries.filter(e => e.lookalike);
  const bar = v => el("span", { class: "bar", style: `width:${Math.round(v * 60)}px`, "aria-hidden": "true" });
  const cols = [
    { key: "rank", label: "#" },
    { key: "system", label: "System", left: true },
    { key: "vectors", label: "Type", left: true, render: e => document.createTextNode(VECTORS[e.vectors] || e.vectors) },
    { key: "clean", label: "Accuracy, clean", get: e => e.lookalike.clean,
      render: e => el("span", {}, bar(e.lookalike.clean), el("span", { class: "num", text: fmt(e.lookalike.clean) })) },
    { key: "s2", label: "Defocus s2", get: e => e.lookalike.defocus_s2 },
    { key: "s4", label: "Defocus s4", get: e => e.lookalike.defocus_s4 },
    { key: "status", label: "Status", left: true, render: statusTag },
  ];
  sortableTable(document.getElementById("t-lookalike"), entries, cols, { defaultKey: "clean" });
}

function typesView(data, set, hostId, ocrLabel) {
  const entries = data.entries.filter(e => e[set]);
  const visual = entries.filter(e => e.kind === "visual");
  const types = data.corruptions.map(c => c.name);
  const average = t => {
    const v = visual.map(e => e[set].per_type_s4[t]).filter(x => x !== null);
    return v.reduce((a, b) => a + b, 0) / v.length;
  };
  types.sort((a, b) => average(a) - average(b));
  const shade = v => {
    const t = Math.min(1, Math.max(0, 1 - v));
    const s = getComputedStyle(document.documentElement);
    const c0 = s.getPropertyValue("--damage-0").split(",").map(Number);
    const c1 = s.getPropertyValue("--damage-1").split(",").map(Number);
    const mix = c0.map((x, i) => Math.round(x + (c1[i] - x) * Math.sqrt(t)));
    return `rgb(${mix.join(",")})`;
  };
  const cols = [
    { key: "system", label: "System", left: true },
    ...types.map(t => ({
      key: t, label: TYPE_LABEL[t] || t, get: e => e[set].per_type_s4[t],
      render: e => {
        const v = e[set].per_type_s4[t];
        const span = el("span", { text: fmt(v) });
        return span;
      },
    })),
  ];
  sortableTable(document.getElementById(hostId), entries, cols, {
    defaultKey: types[0], groupOf,
    groupLabel: g => GROUPS[g] || ocrLabel,
  });
  // colour the cells after rendering (keeps the table logic generic)
  const paint = () => {
    for (const td of document.querySelectorAll(`#${hostId} tbody td:not(.left)`)) {
      const v = parseFloat(td.textContent);
      if (Number.isNaN(v)) continue;
      td.className = "heat";
      td.style.background = shade(v);
    }
  };
  paint();
  new MutationObserver(paint).observe(document.querySelector(`#${hostId} tbody`), { childList: true });
}

function submitView(data) {
  const host = document.getElementById("submit");
  host.replaceChildren(
    el("h2", { text: "Add your model to the leaderboard" }),
    el("p", { text: "Submissions are pull requests on GitHub. You run the benchmark yourself with the released harness; " +
      "an automatic check then validates your results and previews your row, and a maintainer reviews and merges." }),
    el("h3", { text: "Steps" }),
    el("ol", {},
      el("li", {}, "Wrap your retriever in the harness's ", el("code", { text: "Retriever" }), " interface (see ",
        safeLink(data.links.code + "#adding-a-retriever", "Adding a retriever"), ")."),
      el("li", {}, "Build the damaged pages of the hard set (annual reports and earnings slides) with ",
        el("code", { text: "scripts/build_shards.py" }), " at JPEG quality 85: the strongest level of seven damage types. The images may not be redistributed, so they are rebuilt from the originals; " +
        "the seeds are fixed, so the pixels match the paper's."),
      el("li", {}, "Run your model on the clean pages and on these seven conditions with ", el("code", { text: "scripts/run_matrix.py" }),
        ": about 47,000 page images. This is all the main ranking needs."),
      el("li", { text: "If you like, add more: all 12 types and levels, the ten ViDoRe V1 subsets, the look-alike pages, or real scans " +
        "and photos. They fill the other columns and tables." }),
      el("li", {}, "Create your submission folder from the run:", el("pre", { text:
        "python leaderboard/build_leaderboard.py new my-retriever \\\n    --model-id org/my-retriever --results results/results.jsonl" })),
      el("li", { text: "Fill in the form, submission.toml: name, checkpoint and revision, license, and three questions about the " +
        "training data (hard set, ViDoRe V1, damaged pages)." }),
      el("li", {}, "Run the same check the pull request runs:", el("pre", { text: "python leaderboard/build_leaderboard.py" })),
      el("li", { text: "Open a pull request that adds only your folder under leaderboard/submissions/." }),
    ),
    el("h3", { text: "The form" }),
    el("pre", { class: "form", text: data.form || "" }),
    el("h3", { text: "Models trained on damaged pages" }),
    el("p", { text: "They are welcome and have their own ranking, because anyone can train on the public damage code. They also need a " +
      "score on real scans and photos (scripts/run_realcapture.py), which shows whether the training helps beyond our own damage." }),
    el("h3", { text: "What the check verifies" }),
    el("ul", {},
      el("li", { text: "The clean pages and the seven heavy conditions are present for both parts of the hard set, with exactly one row each. ViDoRe V1 and the look-alike pages are optional, but not in part." }),
      el("li", { text: "Query and page counts match the benchmark, so a shortened smoke run cannot enter." }),
      el("li", { text: "The dataset revisions, the corruption code and the taxonomy are the pinned versions." }),
      el("li", { text: "Scores are valid, the model is not already listed, and the metrics are computed the same way as for the paper's systems." }),
    ),
    el("h3", { text: "Status labels" }),
    el("ul", {},
      el("li", {}, statusTag({ verification: "paper" }), " run by the authors for the paper."),
      el("li", {}, statusTag({ verification: "verified" }), " re-run and confirmed by the maintainers."),
      el("li", {}, statusTag({ verification: "recalculated" }), " The check worked out the hard-set scores again from the model's ten best pages for each question. The model was not run again."),
      el("li", {}, statusTag({ verification: "self-reported" }), " submitted results, checked for completeness but not re-run."),
    ),
    el("p", {}, "Full instructions: ", safeLink(data.links.submit, "CONTRIBUTING.md"), "."),
  );
}

function metricsView() {
  const host = document.getElementById("metrics");
  const item = (t, d) => [el("dt", { text: t }), el("dd", { text: d })];
  host.replaceChildren(
    el("h2", { text: "What the numbers mean" }),
    el("dl", {},
      item("Hard set", "Annual reports (D1) and earnings slides (D2): 5,222 pages and 1,361 queries. It sets the main ranking, " +
        "because current systems find most ViDoRe V1 pages easy."),
      item("nDCG@5", "How highly a system ranks the correct pages within its top five results, from 0 to 1."),
      item("nDCG@5 under heavy damage", "The same score, averaged over seven conditions of each subset, then over subsets with equal " +
        "weight: the strongest level of defocus blur, motion blur, ink bleed, rotation, perspective, pixelate and resolution loss. At " +
        "that level, these seven types raise docTR's character error by more than 0.1. We chose them after the main analysis. The visual " +
        "systems are ranked by this score, because it rewards both a good system and a robust one."),
      item("nDCG@5, all 48 conditions", "The same over every type and level. Most conditions are mild, so this average stays close to the " +
        "clean score."),
      item("Severity (s1–s4)", "Four strengths of each corruption type. The levels are fixed parameter settings, " +
        "checked with an independent OCR engine (docTR) that no evaluated system uses: its reading never improves as the level rises."),
      item("R (relative robustness)", "nDCG@5 on the corrupted pages divided by nDCG@5 on the clean pages. 1 means no loss."),
      item("R under heavy damage", "R averaged over the seven heavy conditions."),
      item("R on real captures", "R on scans and photos of real pages: 3,105 captures of 621 English pages (Real5-OmniDocBench) in five " +
        "conditions. Under that dataset's terms, these values are for non-commercial research only."),
      item("Main entry", "The clean pages and the seven heavy conditions of the hard set. It is enough for the main ranking; columns that " +
        "average over more conditions stay empty."),
      item("Trained on damaged pages", "Models trained on blurred, noisy or otherwise damaged pages have their own ranking and need a score " +
        "on real captures. Where the training data is not stated, the model stays in the main ranking; its details say so."),
      item("Mean R", "R averaged over the corrupted conditions of each subset, then over subsets with equal weight."),
      item("retr-mCE", "Retrieval error (1 − nDCG@5) summed over the four levels and divided by that of Tesseract → BM25, " +
        "a weak reference pipeline; averaged over the corruption types where that reference's error is large enough to divide by. " +
        "It is computed on the five subsets the reference ran on. Lower is better; it reflects clean quality as well as robustness."),
      item("Relative mCE", "The same, counting only the error that the corruption adds to the clean error."),
      item("Within-family accuracy", "On the look-alike pages: how often the answering page outranks its seven look-alike siblings. Chance is 0.125."),
      item("Reduced grid", "Severities 2 and 4 only. Two systems were run this way; heavy damage is level 4, so they have a rank. On ViDoRe V1, compare their mean R in the column Mean R (s2, s4)."),
    ),
    el("p", { text: "Every value is computed from the released result files by leaderboard/build_leaderboard.py, " +
      "which also checks that the paper's systems reproduce the paper's tables." }),
  );
}

// ---------------------------------------------------------------- page
function masthead(data) {
  const L = data.links;
  const links = document.getElementById("links");
  const add = (url, text, cls) => { if (url) { const a = safeLink(url, text); if (cls) a.className = cls; links.append(a); } };
  add(L.paper, "Paper");
  add(L.code, "Code on GitHub");
  add(L.data, "Dataset on Hugging Face");
  add(L.archive, "Archive (DOI)");
  add(L.submit, "Submit a model", "primary");
  const facts = document.getElementById("facts");
  const fact = (k, v) => facts.append(el("div", {}, el("dt", { text: k }), el("dd", { text: v })));
  fact("Main ranking", "Hard set");
  fact("Systems on the board", String(data.entries.length));
  fact("Corruption types × levels", `${data.benchmark.types} × ${data.benchmark.severities}`);
  fact("Pages", data.benchmark.pages.toLocaleString("en-US"));
  fact("ViDoRe V1 subsets", String(data.benchmark.subsets_vidore));
}

const SECTIONS = ["hard", "lookalike", "types"];  // on the first tab, one below the other

function tabs() {
  const list = [...document.querySelectorAll('[role="tab"]')];
  const show = (tab, focus, hash) => {
    for (const t of list) {
      const on = t === tab;
      t.setAttribute("aria-selected", on ? "true" : "false");
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    }
    if (focus) tab.focus();
    history.replaceState(null, "", "#" + (hash || tab.id.replace("tab-", "")));
  };
  list.forEach((t, i) => {
    t.addEventListener("click", () => show(t, false));
    t.addEventListener("keydown", ev => {
      const k = ev.key;
      let j = null;
      if (k === "ArrowRight") j = (i + 1) % list.length;
      else if (k === "ArrowLeft") j = (i - 1 + list.length) % list.length;
      else if (k === "Home") j = 0;
      else if (k === "End") j = list.length - 1;
      if (j !== null) { ev.preventDefault(); show(list[j], true); }
    });
  });
  const fromHash = () => {
    const name = location.hash.slice(1);
    const section = SECTIONS.includes(name);
    const wanted = document.getElementById("tab-" + (section || name === "financial" ? "results" : name));  // earlier names
    if (wanted && wanted.getAttribute("role") === "tab") show(wanted, false, name);
    if (section) document.getElementById(name).scrollIntoView();
  };
  window.addEventListener("hashchange", fromHash);
  fromHash();
  return fromHash;
}

function footer(data) {
  document.getElementById("bibtex").textContent = BIBTEX;
  const btn = document.getElementById("copy-bibtex");
  btn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(BIBTEX); btn.textContent = "Copied"; }
    catch { btn.textContent = "Select the text above to copy"; }
    setTimeout(() => (btn.textContent = "Copy BibTeX"), 2000);
  });
  const g = data.generated || {};
  document.getElementById("build").textContent =
    `Data built ${g.date || ""}${g.commit ? " from commit " + g.commit : ""}. ` +
    "Result data: CC BY 4.0. Site code: MIT.";
}

async function main() {
  const fromHash = tabs();
  let data;
  try {
    const res = await fetch("data/leaderboard.json", { cache: "no-cache" });
    if (!res.ok) throw new Error(res.status);
    data = await res.json();
  } catch (err) {
    document.getElementById("t-hard").replaceChildren(
      el("p", { class: "note", text: "The leaderboard data could not be loaded. Please reload the page." }));
    return;
  }
  masthead(data);
  hardView(data);
  vidoreView(data);
  lookalikeView(data);
  typesView(data, "hard", "t-types", "OCR pipelines: three types only");
  typesView(data, "vidore", "t-types-v1", "OCR pipelines (own subsets)");
  submitView(data);
  metricsView();
  footer(data);
  if (SECTIONS.includes(location.hash.slice(1))) fromHash();  // the tables above have moved the section
}
main();
