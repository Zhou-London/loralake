import {invert, restoreAll} from "../actions.js";
import {toggleCondition} from "../conditions.js";
import {el, emptyView} from "../dom.js";
import {DATA, S, emit, isEdited, isExcluded, isKept} from "../state.js";
import {makeTagList} from "../taglist.js";
import {QUALITY, formatScore, matches, parseQuery, tagIndex, tagSet} from "../tags.js";
import {tile, whyExcluded} from "../tiles.js";

const isCandidate = image => !isExcluded(image);
// 可选的图片和已排除的图片分开看，前四个筛选只在可选的图片里筛
const SHOWN_BY_FILTER = {
  all: isCandidate, kept: isKept, dropped: image => isCandidate(image) && image.dropped,
  edited: image => isCandidate(image) && isEdited(image), excluded: isExcluded,
};
const FILTERS_OF_CANDIDATES = ["all", "kept", "dropped"];
const count = filter => DATA.images.filter(SHOWN_BY_FILTER[filter]).length;
const CONDITIONS = [{kind: "include", option: "includeImages", sign: "+", title: "只包含"},
                    {kind: "exclude", option: "excludeImages", sign: "−", title: "排除"}];
const conditionWith = tag => CONDITIONS.find(({option}) => DATA.options[option].includes(tag));

function conditionButtons(tag) {
  return CONDITIONS.map(({kind, sign, title}) =>
    el("button", {class: `condition ${kind}` + (conditionWith(tag)?.kind === kind ? " on" : ""), title,
                  onclick: () => toggleCondition(kind, tag)}, sign));
}

const list = makeTagList({
  placeholder: "筛选 tag",
  entries: () => [...tagIndex.entries()].sort((a, b) => b[1].n - a[1].n || a[0].localeCompare(b[0])),
  selected: () => step.tag,
  select: tag => {
    step.tag = tag === step.tag ? null : tag;
    emit("viewChanged");
  },
  details: (tag, {n}) => [el("span", {class: "n"}, n), ...conditionButtons(tag)],
  mark: tag => [conditionWith(tag)?.kind, tagIndex.get(tag)?.category === QUALITY ? "quality" : ""]
    .filter(Boolean).join(" "),
});

const step = {
  id: "images",
  label: "图片",
  filter: "all",
  tag: null,
  showsConditions: true,

  count() {
    return {images: count("kept")};
  },

  decorate(image) {
    if (tagIndex.get(this.tag)?.category !== QUALITY) return {};
    const score = formatScore(image.qualityScore);
    const label = image.qualityEdited ? [score, "已改"].filter(Boolean).join(" · ") : score;
    return {badge: whyExcluded(image) || label};
  },

  filters() {
    return [["all", "可选"], ["kept", "保留"], ["dropped", "丢弃"], ["edited", "改过 tag"]]
      .map(([key, label]) => [key, label, count(key)]);
  },

  filtersApart() {
    return [["excluded", "已排除", count("excluded")]];
  },

  // 反选和重置的范围跟着列表里选的 tag 和搜索走，和上面看的是保留还是丢弃无关
  tools() {
    if (!FILTERS_OF_CANDIDATES.includes(this.filter)) return [];
    const candidates = this.matching().filter(isCandidate);
    const keys = candidates.map(image => image.key);
    const dropped = candidates.filter(image => image.dropped).length;
    return [el("button", {class: "btn", disabled: !keys.length, onclick: () => invert(keys)},
               "反选", el("b", {}, keys.length.toLocaleString())),
            el("button", {class: "btn", disabled: !dropped, onclick: () => restoreAll(keys)},
               "重置", el("b", {}, dropped.toLocaleString()))];
  },

  matching() {
    const terms = parseQuery(S.query);
    return DATA.images.filter(image => matches(image, terms) && (!this.tag || tagSet(image).has(this.tag)));
  },

  render(main) {
    if (!tagIndex.has(this.tag)) this.tag = null;
    const keys = this.matching().filter(SHOWN_BY_FILTER[this.filter]).map(image => image.key);
    main.classList.add("split");
    main.replaceChildren(list.render(), el("div", {class: "content"},
      keys.length ? el("div", {class: "grid"}, keys.map(tile)) : emptyView("∅")));
    return keys;
  },

  imagesChanged() {
    list.paint();
  },

  goTo({tag}) {
    if (tag !== undefined) this.tag = tag;
  },
};

export default step;
