import {toggleCondition} from "../conditions.js";
import {el, emptyView} from "../dom.js";
import {DATA, S, emit, isExcluded, isKept} from "../state.js";
import {makeTagList} from "../taglist.js";
import {matches, parseQuery, tagIndex, tagSet} from "../tags.js";
import {tile} from "../tiles.js";

const SHOWN_BY_FILTER = {
  all: () => true, kept: isKept, excluded: isExcluded, dropped: image => image.dropped, edited: image => image.edited,
};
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
  mark: tag => conditionWith(tag)?.kind ?? "",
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

  filters() {
    return [["all", "全部"], ["kept", "保留"], ["excluded", "条件外"], ["dropped", "丢弃"], ["edited", "改过 tag"]]
      .map(([key, label]) => [key, label, count(key)]);
  },

  render(main) {
    if (!tagIndex.has(this.tag)) this.tag = null;
    const terms = parseQuery(S.query);
    const keys = DATA.images.filter(image => SHOWN_BY_FILTER[this.filter](image) && matches(image, terms)
                                             && (!this.tag || tagSet(image).has(this.tag)))
      .map(image => image.key);
    main.classList.add("split");
    main.replaceChildren(list.render(), el("div", {class: "content"},
      keys.length ? el("div", {class: "grid"}, keys.map(tile)) : emptyView("∅")));
    return keys;
  },

  imagesChanged() {
    list.paint();
  },

  goTo({tag}) {
    if (tag === undefined) return;
    this.tag = tag;
    this.filter = "all";
  },
};

export default step;
