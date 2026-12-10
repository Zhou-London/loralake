import {el, ICON} from "./dom.js";
import {S, images, isEdited, isExcluded, on} from "./store.js";
import {human} from "./tags.js";

export const thumb = key => "/thumb/" + encodeURIComponent(key);
export const full = key => "/img/" + encodeURIComponent(key);
export const maskUrl = key => "/mask/" + encodeURIComponent(key);

const tiles = new Map();
const plain = () => ({});
export const whyExcluded = image => (image.excludedReasons ?? []).map(human).join(" · ");
let decorationOf = plain;

export function forgetTiles(decoration = plain) {
  tiles.clear();
  decorationOf = decoration;
}

export const tileOf = key => tiles.get(key);

export function tile(key) {
  const node = el("div", {class: "tile", "data-key": key},
    el("img", {class: "photo", src: thumb(key), loading: "lazy", decoding: "async", alt: ""}),
    el("img", {class: "mask-overlay", loading: "lazy", decoding: "async", alt: "", hidden: true}),
    el("i", {class: "dot"}), el("span", {class: "badge"}), el("button", {class: "x"}));
  tiles.set(key, node);
  paintTile(key);
  return node;
}

export function paintTile(key) {
  const node = tiles.get(key);
  if (!node) return;
  const image = images.get(key);
  const {badge = whyExcluded(image), off = false, corner = null} = decorationOf(image);
  const excluded = isExcluded(image);
  node.classList.toggle("excluded", excluded);
  node.classList.toggle("edited", isEdited(image));
  node.classList.toggle("off", off);
  node.classList.toggle("sel", S.selected.has(key));
  node.classList.toggle("focus", S.focus === key);
  node.classList.toggle("white-bg", Boolean(image.whiteBg));
  node.querySelector(".badge").textContent = badge;

  const maskImg = node.querySelector(".mask-overlay");
  const showMask = S.showMasks && image.hasMask;
  maskImg.hidden = !showMask;
  if (showMask && maskImg.dataset.srcKey !== key) {
    maskImg.dataset.srcKey = key;
    maskImg.src = maskUrl(key);
  }

  const button = node.querySelector(".x");
  const undoes = corner ? corner.on : excluded;
  button.innerHTML = undoes ? ICON.restore : corner ? ICON.reject : ICON.trash;
  button.title = corner ? corner.title : (excluded ? "保留 (D)" : "排除 (D)");
  button.classList.toggle("on", undoes);
}

on("imagesChanged", keys => keys.forEach(paintTile));
on("masksToggled", () => {
  for (const key of tiles.keys()) paintTile(key);
});
