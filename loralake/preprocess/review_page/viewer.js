import {$} from "./dom.js";
import {move} from "./selection.js";
import {S, images, isKept, on} from "./state.js";
import {full, thumb, whyExcluded} from "./tiles.js";

const viewer = $("viewer");
const picture = viewer.querySelector(".stage img");

export const viewerIsOpen = () => !viewer.hidden;
export const closeViewer = () => { viewer.hidden = true; };

function render() {
  if (viewer.hidden) return;
  const image = images.get(S.focus);
  if (!image) return closeViewer();
  viewer.classList.toggle("dropped", !isKept(image));
  viewer.querySelector(".pos").textContent = `${S.visible.indexOf(image.key) + 1} / ${S.visible.length}`;
  const post = viewer.querySelector(".bar a");
  post.textContent = "#" + image.id;
  post.href = image.url || full(image.key);
  viewer.querySelector(".dims").textContent = `${image.w}×${image.h} · ${image.kb} KB`;
  viewer.querySelector(".note").textContent = S.step.noteInViewer?.(image) ?? "";
  viewer.querySelector(".flag").textContent = whyExcluded(image) || (image.dropped ? "丢弃" : "");
  if (picture.dataset.key !== image.key) {
    picture.dataset.key = image.key;
    picture.src = thumb(image.key);
    const sharp = new Image();
    sharp.onload = () => { if (picture.dataset.key === image.key) picture.src = sharp.src; };
    sharp.src = full(image.key);
  }
}

export function openViewer() {
  if (!S.focus) return;
  viewer.hidden = false;
  render();
}

export const toggleViewer = () => viewer.hidden ? openViewer() : closeViewer();

viewer.querySelector(".close").onclick = closeViewer;
viewer.querySelector(".prev").onclick = () => move(-1, false);
viewer.querySelector(".next").onclick = () => move(1, false);
viewer.querySelector(".stage").onclick = event => { if (event.target !== picture) closeViewer(); };
on("selectionChanged", render);
on("imagesChanged", render);
on("openViewer", openViewer);
