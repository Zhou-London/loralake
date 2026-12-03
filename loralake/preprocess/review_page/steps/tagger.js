import {setRejected} from "../actions.js";
import {el, emptyView} from "../dom.js";
import {move} from "../selection.js";
import {DATA, S, emit, images, selectedInOrder} from "../state.js";
import {addedTags, human, isRejected, matches, parseQuery, percent, rejectedTags, suggestedTags} from "../tags.js";
import {tile} from "../tiles.js";

let rows = null;

const keptImages = () => DATA.images.filter(image => !image.dropped);

function tagStats() {
  const stats = new Map();
  for (const image of keptImages())
    for (const tag of suggestedTags(image)) {
      const entry = stats.get(tag) ?? {suggested: 0, rejected: 0};
      entry.suggested++;
      if (isRejected(image, tag)) entry.rejected++;
      stats.set(tag, entry);
    }
  return [...stats.entries()].sort((a, b) => b[1].suggested - a[1].suggested || a[0].localeCompare(b[0]));
}

const notPredictedYet = () => keptImages().filter(image => image.suggested === null).length;

function candidates() {
  const tag = step.tag;
  if (!tag) return keptImages().filter(image => suggestedTags(image).length);
  return keptImages().filter(image => tag in (image.suggested ?? {}))
    .sort((a, b) => a.suggested[tag] - b.suggested[tag]);
}

const SHOWN_BY_FILTER = {
  all: () => true,
  added: image => step.tag ? !isRejected(image, step.tag) : addedTags(image).length > 0,
  rejected: image => step.tag ? isRejected(image, step.tag) : rejectedTags(image).length > 0,
};

function selectTag(tag) {
  step.tag = tag;
  emit("viewChanged");
}

function tagRow(tag, {suggested, rejected}) {
  return el("button", {class: tag === step.tag ? "on" : "", onclick: () => selectTag(tag)},
    el("span", {class: "name"}, human(tag)), rejected ? el("span", {class: "off"}, `−${rejected}`) : null,
    el("span", {class: "n"}, suggested));
}

function paintRows() {
  if (!rows) return;
  const wanted = step.listQuery.trim().toLowerCase().replace(/\s+/g, "_");
  const stats = tagStats();
  const everything = el("button", {class: "all" + (step.tag ? "" : " on"), onclick: () => selectTag(null)},
    el("span", {class: "name"}, "全部 tag"), el("span", {class: "n"}, `${stats.length} 种`));
  const listed = stats.filter(([tag]) => tag.includes(wanted));
  rows.replaceChildren(everything, ...listed.map(([tag, stat]) => tagRow(tag, stat)));
}

function tagList() {
  const input = el("input", {placeholder: "筛选补上的 tag", value: step.listQuery, autocomplete: "off", spellcheck: false,
                             oninput: () => { step.listQuery = input.value; paintRows(); }});
  rows = el("div", {class: "rows"});
  paintRows();
  const missing = notPredictedYet();
  return el("nav", {class: "taglist"}, input, rows,
    missing ? el("div", {class: "note"}, `${missing} 张还没预测，重新运行 llk --review 会补上`) : null);
}

function toggleRejected(keys) {
  const tag = step.tag;
  setRejected(keys, [tag], keys.some(key => !isRejected(images.get(key), tag)));
}

const step = {
  id: "tagger",
  label: "补标",
  filter: "all",
  tag: null,
  listQuery: "",

  get hints() {
    return this.tag ? [["X", "不要 / 还是补上"], ["D", "丢弃图片"], ["空格", "看大图"]]
                    : [["D", "丢弃 / 恢复"], ["空格", "看大图"]];
  },

  status() {
    const added = keptImages().reduce((total, image) => total + addedTags(image).length, 0);
    const rejected = keptImages().reduce((total, image) => total + rejectedTags(image).length, 0);
    if (!added && !rejected) return {text: notPredictedYet() ? "还没预测" : "没有要补的"};
    return {text: `补了 ${added.toLocaleString()} 个` + (rejected ? `，不要 ${rejected.toLocaleString()} 个` : "")};
  },

  filters() {
    const all = candidates();
    return [["all", "全部"], ["added", "补上的"], ["rejected", "不要的"]]
      .map(([key, label]) => [key, label, all.filter(SHOWN_BY_FILTER[key]).length]);
  },

  tools() {
    if (!this.tag) return [el("span", {class: "hint"}, "点左边的 tag，逐个检查模型补得对不对")];
    const shown = () => [...S.visible];
    return [
      el("div", {class: "reviewing"}, el("b", {}, human(this.tag)), el("span", {}, "把握最低的排在最前")),
      el("button", {class: "btn", onclick: () => setRejected(shown(), [this.tag], true)}, "这些都不要"),
      el("button", {class: "btn", onclick: () => setRejected(shown(), [this.tag], false)}, "这些都补上"),
    ];
  },

  decorate(image) {
    if (!step.tag) {
      const added = addedTags(image).length;
      return {badge: added ? `+${added}` : ""};
    }
    const rejected = isRejected(image, step.tag);
    return {badge: percent(image.suggested[step.tag]), off: rejected, corner: {on: rejected, title: "X"}};
  },

  render(main) {
    const terms = parseQuery(S.query);
    const keys = candidates().filter(image => SHOWN_BY_FILTER[this.filter](image) && matches(image, terms))
      .map(image => image.key);
    main.classList.add("split");
    main.replaceChildren(tagList(), el("div", {class: "content"},
      keys.length ? el("div", {class: "grid"}, keys.map(tile)) : emptyView("∅")));
    rows.querySelector(".on")?.scrollIntoView({block: "nearest"});
    return keys;
  },

  imagesChanged() {
    paintRows();
  },

  onCornerButton(keys) {
    if (!this.tag) return false;
    toggleRejected(keys);
    return true;
  },

  onKey(event) {
    const keys = selectedInOrder();
    if (event.key.toLowerCase() !== "x" || !this.tag || !keys.length) return false;
    toggleRejected(keys);
    if (keys.length === 1) move(1, false);
    return true;
  },

  noteInViewer(image) {
    if (!this.tag || !(this.tag in (image.suggested ?? {}))) return "";
    const verdict = isRejected(image, this.tag) ? "不要" : "补上";
    return `${human(this.tag)} · 把握 ${percent(image.suggested[this.tag])} · ${verdict}`;
  },

  goTo({tag}) {
    this.tag = tag ?? null;
    this.filter = "all";
  },
};

export default step;
