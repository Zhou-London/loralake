import {el, ICON} from "./dom.js";
import {S, images, isDuplicate, isEdited, isOutOfConditions, on} from "./state.js";
import {human} from "./tags.js";

export const thumb = key => "/thumb/" + encodeURIComponent(key);
export const full = key => "/img/" + encodeURIComponent(key);

const tiles = new Map();
const plain = () => ({});
export const whyOutOfConditions = image =>
  [...image.excluded.map(human), ...image.missing.map(tag => "缺 " + human(tag))].join(" · ");
export const whyExcluded = image =>
  [whyOutOfConditions(image), isDuplicate(image) ? "重复" : ""].filter(Boolean).join(" · ");
let decorationOf = plain;

export function forgetTiles(decoration = plain) {
  tiles.clear();
  decorationOf = decoration;
}

export const tileOf = key => tiles.get(key);

export function tile(key) {
  const node = el("div", {class: "tile", "data-key": key},
    el("img", {src: thumb(key), loading: "lazy", decoding: "async", alt: ""}),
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
  node.classList.toggle("dropped", image.dropped);
  node.classList.toggle("excluded", isOutOfConditions(image));
  node.classList.toggle("lacking", isOutOfConditions(image) && !image.excluded.length);
  node.classList.toggle("edited", isEdited(image));
  node.classList.toggle("off", off);
  node.classList.toggle("sel", S.selected.has(key));
  node.classList.toggle("focus", S.focus === key);
  node.querySelector(".badge").textContent = badge;
  const button = node.querySelector(".x");
  const undoes = corner ? corner.on : image.dropped;
  button.innerHTML = undoes ? ICON.restore : corner ? ICON.reject : ICON.trash;
  button.title = corner ? corner.title : "D";
  button.classList.toggle("on", undoes);
}

on("imagesChanged", keys => keys.forEach(paintTile));
