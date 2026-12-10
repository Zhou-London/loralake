import {setWhiteBg} from "../act.js";
import {el, emptyView} from "../dom.js";
import {clearSelection, invertSelection, selectAll} from "../selector.js";
import {DATA, S, emit, images, isKept} from "../store.js";
import {matches, parseQuery} from "../tags.js";
import {tile} from "../tiles.js";

const keptImages = () => DATA.images.filter(isKept);

const SHOWN_BY_FILTER = {
  all: image => image.whiteBg,
  detected: image => image.whiteBgDetected && !image.hasTransparentBg,
  transparent: image => image.hasTransparentBg,
  overridden: image => image.whiteBgOverride !== null,
  non: image => !image.whiteBg,
};

const count = filter => keptImages().filter(SHOWN_BY_FILTER[filter]).length;

function badgeFor(image) {
  if (image.whiteBgOverride === true) return "手动开";
  if (image.whiteBgOverride === false) return "手动关";
  if (image.hasTransparentBg) return "透明";
  if (image.whiteBgDetected) return "白底";
  return "";
}

const step = {
  id: "white_bg",
  label: "白底",
  filter: "all",

  count() {
    const total = count("all");
    return total ? {images: total} : null;
  },

  filters() {
    return [
      ["all", "启用白底"],
      ["detected", "模型检出"],
      ["transparent", "透明通道"],
      ["overridden", "已覆盖"],
    ].map(([key, label]) => [key, label, count(key)]);
  },

  filtersApart() {
    return [["non", "非白底", count("non")]];
  },

  tools() {
    return [
      el("button", {
        class: "btn" + (S.showMasks ? " active-toggle" : ""),
        title: "叠加显示白底软损失前景 Mask (M)",
        onclick: () => {
          S.showMasks = !S.showMasks;
          emit("masksToggled");
          emit("viewChanged");
        },
      }, S.showMasks ? "Mask 叠加：开" : "Mask 叠加：关", el("kbd", {}, "M")),
      el("button", {class: "btn", onclick: selectAll}, "全选"),
      el("button", {class: "btn", onclick: invertSelection}, "反选"),
      S.selected.size ? el("button", {class: "btn", onclick: clearSelection}, "清空") : null,
    ];
  },

  decorate(image) {
    const isOff = image.whiteBgOverride === false;
    return {
      badge: badgeFor(image),
      off: isOff,
      corner: {on: !image.whiteBg, title: image.whiteBg ? "关闭白底加权" : "开启白底加权"},
    };
  },

  onCornerButton(keys) {
    const shouldDisable = keys.some(key => images.get(key).whiteBg);
    setWhiteBg(keys, shouldDisable ? "off" : "on");
    return true;
  },

  render(main) {
    const terms = parseQuery(S.query);
    const keys = keptImages()
      .filter(image => SHOWN_BY_FILTER[this.filter](image) && matches(image, terms))
      .map(image => image.key);
    main.replaceChildren(keys.length ? el("div", {class: "grid"}, keys.map(tile)) : emptyView("∅"));
    return keys;
  },

  noteInViewer(image) {
    return badgeFor(image) || "非白底";
  },
};

export default step;
