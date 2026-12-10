import {el, emptyView} from "../dom.js";
import {clearSelection, invertSelection, selectAll, selectMatching} from "../selector.js";
import {DATA, S, emit, isEdited, isExcluded, isKept} from "../store.js";
import {makeTagList} from "../taglist.js";
import {QUALITY, formatScore, matches, parseQuery, tagIndex, tagSet} from "../tags.js";
import {tile, whyExcluded} from "../tiles.js";

const SHOWN_BY_FILTER = {
  all: () => true,
  kept: isKept,
  edited: image => isKept(image) && isEdited(image),
  excluded: isExcluded,
};

const count = filter => DATA.images.filter(SHOWN_BY_FILTER[filter]).length;

const list = makeTagList({
  placeholder: "筛选 tag",
  entries: () => [...tagIndex.entries()].sort((a, b) => b[1].n - a[1].n || a[0].localeCompare(b[0])),
  selected: () => step.tag,
  select: tag => {
    step.tag = tag === step.tag ? null : tag;
    emit("viewChanged");
  },
  details: (tag, {n}) => [
    el("span", {class: "n"}, n),
    el("button", {
      class: "condition pick",
      title: "选中当前视图里带此 tag 的图片",
      onclick: event => {
        event.stopPropagation();
        selectMatching(image => tagSet(image).has(tag));
      },
    }, "选"),
  ],
  mark: tag => tagIndex.get(tag)?.category === QUALITY ? "quality" : "",
});

const step = {
  id: "images",
  label: "图片",
  filter: "all",
  tag: null,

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
    return [
      ["all", "全部"],
      ["kept", "参与训练"],
      ["edited", "已修改"],
    ].map(([key, label]) => [key, label, count(key)]);
  },

  filtersApart() {
    return [["excluded", "已排除", count("excluded")]];
  },

  tools() {
    return [
      el("button", {class: "btn", onclick: selectAll, title: "全选当前视图 (Ctrl+A)"},
         "全选", el("b", {}, S.visible.length.toLocaleString())),
      el("button", {class: "btn", disabled: !S.visible.length, onclick: invertSelection, title: "反选当前选区"},
         "反选选区"),
      S.selected.size ? el("button", {class: "btn", onclick: clearSelection, title: "清空选区 (Esc)"}, "清空选区") : null,
    ];
  },

  matching() {
    const terms = parseQuery(S.query);
    return DATA.images.filter(image => matches(image, terms) && (!this.tag || tagSet(image).has(this.tag)));
  },

  render(main) {
    if (this.tag && !tagIndex.has(this.tag)) this.tag = null;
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
