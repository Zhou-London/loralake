import {redo, setQuality, toggleExclude, undo} from "./act.js";
import "./action_bar.js";
import {openDrawerWithDraft, renderActionsHeader, toggleDrawer} from "./actions_drawer.js";
import {$, el} from "./dom.js";
import "./panel.js";
import {clearFocus, clickTile, move, moveTo, setFocus, stageVisible, syncVisible, toggleStage} from "./selector.js";
import {DATA, S, emit, on} from "./store.js";
import buckets from "./steps/buckets.js";
import dedup from "./steps/dedup.js";
import finalPreview from "./steps/final_preview.js";
import allImages from "./steps/images.js";
import tagger from "./steps/tagger.js";
import whiteBg from "./steps/white_bg.js";
import {attachSuggest} from "./suggest.js";
import {queryToActionDraft, rebuildTagIndex} from "./tags.js";
import {forgetTiles} from "./tiles.js";
import {closeViewer, openViewer, toggleViewer, viewerIsOpen} from "./viewer.js";

const STEPS_IN_PIPELINE_ORDER = [dedup, tagger, whiteBg, allImages, buckets, finalPreview];
const REMEMBERED_STEP = "llkStep:" + DATA.dataset;
const REMEMBERED_SIZE = "llkCell";
const SEARCH_DELAY_MILLISECONDS = 180;
const main = $("main");
const search = $("search");
const toRule = $("toRule");

function renderSteps() {
  const tabs = STEPS_IN_PIPELINE_ORDER.flatMap((step, index) => {
    const count = step.count();
    const tab = el("button", {
      class: (step === S.step ? "on" : "") + (step.isOff?.() ? " off" : ""),
      onclick: () => show(step),
    },
      el("span", {class: "number"}, index + 1),
      el("span", {class: "label"}, step.label),
      count ? el("span", {class: "count" + (count.needsAttention ? " alert" : "")},
                 count.images.toLocaleString()) : null);
    return index ? [el("span", {class: "arrow"}, "›"), tab] : [tab];
  });
  $("steps").replaceChildren(...tabs);
}

function renderToolbar() {
  const filterButton = ([key, label, count]) =>
    el("button", {
      class: key === S.step.filter ? "on" : "",
      "data-filter": key,
      onclick: () => { S.step.filter = key; refresh(); },
    }, label, el("b", {}, count.toLocaleString()));
  $("filters").replaceChildren(...S.step.filters().map(filterButton));
  $("filtersApart").replaceChildren(...(S.step.filtersApart?.() ?? []).map(filterButton));
  $("tools").replaceChildren(...(S.step.tools?.() ?? []));
  toRule.hidden = !search.value.trim();
}

function renderMain() {
  main.className = "";
  forgetTiles(image => S.step.decorate?.(image) ?? {});
  syncVisible(S.step.render(main));
}

function refresh() {
  renderSteps();
  renderMain();
  renderToolbar();
  renderActionsHeader();
}

function show(step, destination = {}) {
  S.step = step;
  localStorage.setItem(REMEMBERED_STEP, step.id);
  step.goTo?.(destination);
  if (destination.query !== undefined || destination.tag !== undefined) {
    search.value = S.query = destination.query ?? "";
    step.filter = destination.filter ?? "all";
  } else if (destination.filter !== undefined) {
    step.filter = destination.filter;
  }
  refresh();
  if (destination.focus) setFocus(destination.focus);
  else (main.querySelector(".content") ?? main).scrollTop = 0;
}

function columns() {
  const grid = main.querySelector(".grid");
  return grid ? getComputedStyle(grid).gridTemplateColumns.split(" ").length : 1;
}

function moveVertically(direction, extend) {
  const current = S.visible.indexOf(S.focus);
  moveTo(S.step.indexAfterMovingVertically?.(direction) ?? (current < 0 ? 0 : current + direction * columns()), extend);
}

const excludeReasonOfStep = () => S.step?.excludeReason ?? (S.step?.dropsAsDuplicates ? "duplicate" : "");

main.addEventListener("click", event => {
  const clicked = event.target.closest(".tile");
  if (!clicked) {
    if (event.target === main || event.target.matches(".grid, .content")) clearFocus();
    return;
  }
  const key = clicked.dataset.key;
  if (event.target.closest(".stage-btn")) {
    toggleStage(key, {shift: event.shiftKey});
    return;
  }
  if (event.target.closest(".x")) {
    const keys = [key];
    if (!S.step.onCornerButton?.(keys)) {
      toggleExclude(keys, false, excludeReasonOfStep());
    }
    return;
  }
  clickTile(key, event);
});

main.addEventListener("dblclick", event => {
  const clicked = event.target.closest(".tile");
  if (!clicked || event.target.closest(".x, .stage-btn")) return;
  setFocus(clicked.dataset.key);
  openViewer();
});

let searchTimer;
const applySearch = () => { S.query = search.value; refresh(); };
search.addEventListener("input", () => {
  toRule.hidden = !search.value.trim();
  clearTimeout(searchTimer);
  searchTimer = setTimeout(applySearch, SEARCH_DELAY_MILLISECONDS);
});
attachSuggest(search, {
  token: text => text.split(/\s+/).pop().replace(/^-/, ""),
  keepText: true,
  raw: applySearch,
  pick: ({tag}) => {
    const words = search.value.split(/\s+/);
    const last = words.pop() || "";
    search.value = [...words, (last.startsWith("-") ? "-" : "") + tag].join(" ") + " ";
    applySearch();
  },
});

toRule.addEventListener("click", () => {
  const draft = queryToActionDraft(search.value);
  if (draft) openDrawerWithDraft(draft);
});

$("undoBtn").addEventListener("click", () => undo());
$("redoBtn").addEventListener("click", () => redo());
$("drawerBtn").addEventListener("click", () => toggleDrawer());

const size = $("size");
size.value = localStorage.getItem(REMEMBERED_SIZE) || 180;
const applySize = () => {
  document.documentElement.style.setProperty("--cell", size.value + "px");
  localStorage.setItem(REMEMBERED_SIZE, size.value);
};
size.addEventListener("input", applySize);
size.addEventListener("change", () => size.blur());

document.addEventListener("keydown", event => {
  if (event.target.matches("input:not([type=range]), select, textarea")) return;
  const key = event.key;
  const mod = event.ctrlKey || event.metaKey;
  const horizontal = {ArrowRight: 1, ArrowLeft: -1}[key];
  const vertical = {ArrowDown: 1, ArrowUp: -1}[key];
  if (mod && key.toLowerCase() === "z" && !event.shiftKey) {
    event.preventDefault();
    if (DATA.actions?.canUndo) undo();
  } else if (mod && ((key.toLowerCase() === "z" && event.shiftKey) || key.toLowerCase() === "y")) {
    event.preventDefault();
    if (DATA.actions?.canRedo) redo();
  } else if (mod && key.toLowerCase() === "a") {
    event.preventDefault();
    stageVisible();
  } else if (key === "Escape") {
    if (viewerIsOpen()) closeViewer();
    else if (S.drawerOpen) toggleDrawer();
    else clearFocus();
  } else if (key === "/") {
    event.preventDefault();
    search.focus();
    search.select();
  } else if (mod || event.altKey) {
    return;
  } else if (key.toLowerCase() === "s" && S.focus) {
    event.preventDefault();
    toggleStage(S.focus);
  } else if (key.toLowerCase() === "o" && S.step === finalPreview) {
    event.preventDefault();
    S.compareOriginal = !S.compareOriginal;
    emit("compareToggled");
    renderToolbar();
  } else if (key.toLowerCase() === "m") {
    event.preventDefault();
    S.showMasks = !S.showMasks;
    emit("masksToggled");
    renderToolbar();
  } else if (horizontal) {
    event.preventDefault();
    move(horizontal, event.shiftKey);
  } else if (vertical) {
    if (viewerIsOpen()) return;
    event.preventDefault();
    moveVertically(vertical, event.shiftKey);
  } else if (S.step.onKey?.(event)) {
    event.preventDefault();
  } else if (DATA.qualityChoices?.length && S.focus && /^[1-9]$/.test(key)
             && Number(key) <= DATA.qualityChoices.length) {
    event.preventDefault();
    setQuality([S.focus], DATA.qualityChoices[Number(key) - 1].tier);
  } else if (DATA.qualityChoices?.length && S.focus && key === "0") {
    event.preventDefault();
    setQuality([S.focus], "auto");
  } else if (["d", "D", "Delete", "Backspace"].includes(key) && S.focus) {
    event.preventDefault();
    toggleExclude([S.focus], true, excludeReasonOfStep());
  } else if (key === " " || key === "Enter") {
    event.preventDefault();
    toggleViewer();
  }
});

on("viewChanged", refresh);
on("stagedChanged", renderToolbar);
on("masksToggled", renderToolbar);
on("compareToggled", renderToolbar);
on("imagesChanged", keys => {
  renderSteps();
  renderToolbar();
  S.step.imagesChanged?.(keys);
});
on("bucketsChanged", () => {
  if (S.step !== buckets) return renderSteps();
  const scrolledTo = main.scrollTop;
  refresh();
  main.scrollTop = scrolledTo;
});
on("finalPreviewChanged", () => {
  if (S.step !== finalPreview) return renderSteps();
  if (finalPreview.syncGrid(main)) {
    renderSteps();
    renderToolbar();
    return;
  }
  const scrolledTo = main.scrollTop;
  refresh();
  main.scrollTop = scrolledTo;
});
on("goTo", ({step: id, ...destination}) => show(STEPS_IN_PIPELINE_ORDER.find(step => step.id === id), destination));

$("dataset").textContent = DATA.dataset;
document.title = DATA.dataset + " · Review";
applySize();
rebuildTagIndex();
const remembered = STEPS_IN_PIPELINE_ORDER.find(step => step.id === localStorage.getItem(REMEMBERED_STEP));
show(remembered ?? STEPS_IN_PIPELINE_ORDER.find(step => step.count()?.needsAttention) ?? allImages);
