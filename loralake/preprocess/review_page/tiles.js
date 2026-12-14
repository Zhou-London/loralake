import {el, ICON} from "./dom.js";
import {S, finalSamples, images, isEdited, isExcluded, on} from "./store.js";
import {human} from "./tags.js";

export const thumb = key => "/thumb/" + encodeURIComponent(key);
export const full = key => "/img/" + encodeURIComponent(key);
export const maskUrl = key => "/mask/" + encodeURIComponent(key);
export const finalThumb = sample =>
  "/final-thumb/" + encodeURIComponent(sample.key) + "?v=" + encodeURIComponent(sample.imageVersion);
export const finalFull = sample =>
  "/final-img/" + encodeURIComponent(sample.key) + "?v=" + encodeURIComponent(sample.imageVersion);
export const finalMaskUrl = sample =>
  "/final-mask/" + encodeURIComponent(sample.key) + "?v=" + encodeURIComponent(sample.imageVersion);

const tiles = new Map();
const plain = () => ({});
export const whyExcluded = image => (image.excludedReasons ?? []).map(human).join(" · ");
let decorationOf = plain;

export function forgetTiles(decoration = plain) {
  tiles.clear();
  decorationOf = decoration;
}

export const tileOf = key => tiles.get(key);

export function removeTile(key) {
  const node = tiles.get(key);
  if (node) {
    node.remove();
    tiles.delete(key);
  }
}

function initialPhotoSrc(key) {
  if (S.step?.id === "final_preview") {
    const sample = finalSamples.get(key);
    if (sample) return S.compareOriginal ? thumb(sample.parentKey) : finalThumb(sample);
  }
  return thumb(key);
}

export function tile(key) {
  const photoSrc = initialPhotoSrc(key);
  const photo = el("img", {class: "photo", src: photoSrc, loading: "lazy", decoding: "async", alt: ""});
  photo.dataset.renderedSrc = photoSrc;
  const node = el("div", {class: "tile", "data-key": key},
    photo,
    el("img", {class: "mask-overlay", loading: "lazy", decoding: "async", alt: "", hidden: true}),
    el("button", {class: "stage-btn"}),
    el("i", {class: "dot"}), el("span", {class: "badge"}), el("button", {class: "x"}));
  tiles.set(key, node);
  paintTile(key);
  return node;
}

function paintFinalTile(node, sample) {
  const {badge = ""} = decorationOf(sample);
  const staged = S.staged.has(sample.key);
  const excluded = Boolean(sample.excluded);
  const photo = node.querySelector(".photo");
  const nextSrc = S.compareOriginal ? thumb(sample.parentKey) : finalThumb(sample);
  if (photo.dataset.renderedSrc !== nextSrc) {
    photo.dataset.renderedSrc = nextSrc;
    photo.src = nextSrc;
  }

  node.classList.toggle("excluded", excluded);
  node.classList.toggle("edited", false);
  node.classList.toggle("off", false);
  node.classList.toggle("staged", staged);
  node.classList.toggle("focus", S.focus === sample.key);
  node.classList.toggle("white-bg", Boolean(sample.whiteBg));
  node.querySelector(".badge").textContent = badge;

  const stageBtn = node.querySelector(".stage-btn");
  stageBtn.classList.toggle("on", staged);
  stageBtn.innerHTML = staged ? ICON.check : ICON.plus;
  stageBtn.title = staged ? "移出缓冲区 (S)" : "加入缓冲区 (S)";

  const maskImg = node.querySelector(".mask-overlay");
  const showMask = S.showMasks && !S.compareOriginal && sample.hasLossMask;
  maskImg.hidden = !showMask;
  if (showMask) {
    const nextMask = finalMaskUrl(sample);
    if (maskImg.dataset.renderedSrc !== nextMask) {
      maskImg.dataset.renderedSrc = nextMask;
      maskImg.src = nextMask;
    }
  }

  const button = node.querySelector(".x");
  button.innerHTML = excluded ? ICON.restore : ICON.trash;
  button.title = excluded
    ? (sample.isSubjectCrop ? "恢复此子图 (D)" : "恢复此原图 (D)")
    : (sample.isSubjectCrop ? "排除此裁切子图（保留原图） (D)" : "排除此图（保留其裁切子图） (D)");
  button.classList.toggle("on", excluded);
}

export function paintTile(key) {
  const node = tiles.get(key);
  if (!node) return;
  if (S.step?.id === "final_preview") {
    const sample = finalSamples.get(key);
    if (sample) return paintFinalTile(node, sample);
  }
  const image = images.get(key);
  if (!image) return;
  const {badge = whyExcluded(image), off = false, corner = null} = decorationOf(image);
  const excluded = isExcluded(image);
  const staged = S.staged.has(key);
  node.classList.toggle("excluded", excluded);
  node.classList.toggle("edited", isEdited(image));
  node.classList.toggle("off", off);
  node.classList.toggle("staged", staged);
  node.classList.toggle("focus", S.focus === key);
  node.classList.toggle("white-bg", Boolean(image.whiteBg));
  node.querySelector(".badge").textContent = badge;

  const stageBtn = node.querySelector(".stage-btn");
  stageBtn.classList.toggle("on", staged);
  stageBtn.innerHTML = staged ? ICON.check : ICON.plus;
  stageBtn.title = staged ? "移出缓冲区 (S)" : "加入缓冲区 (S)";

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
on("compareToggled", () => {
  for (const key of tiles.keys()) paintTile(key);
});
