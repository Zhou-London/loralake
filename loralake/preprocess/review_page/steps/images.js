import {el, emptyView} from "../dom.js";
import {DATA, S} from "../state.js";
import {matches, parseQuery} from "../tags.js";
import {tile} from "../tiles.js";

const SHOWN_BY_FILTER = {
  all: () => true, kept: image => !image.dropped, dropped: image => image.dropped, edited: image => image.edited,
};
const count = filter => DATA.images.filter(SHOWN_BY_FILTER[filter]).length;

export default {
  id: "images",
  label: "图片",
  filter: "all",
  hints: [["D", "丢弃 / 恢复"], ["空格", "看大图"], ["/", "搜索"], ["Ctrl+A", "全选"]],

  status() {
    return {text: `保留 ${count("kept")} / ${DATA.images.length}`};
  },

  filters() {
    return [["all", "全部"], ["kept", "保留"], ["dropped", "丢弃"], ["edited", "改过 tag"]]
      .map(([key, label]) => [key, label, count(key)]);
  },

  render(main) {
    const terms = parseQuery(S.query);
    const keys = DATA.images.filter(image => SHOWN_BY_FILTER[this.filter](image) && matches(image, terms))
      .map(image => image.key);
    main.replaceChildren(keys.length ? el("div", {class: "grid"}, keys.map(tile)) : emptyView("∅"));
    return keys;
  },
};
