import {setQuality} from "./act.js";
import {$, el} from "./dom.js";
import {move} from "./selector.js";
import {DATA, S, emit, images, isKept, on} from "./store.js";
import {formatScore, human, qualityNote} from "./tags.js";
import {full, maskUrl, thumb, whyExcluded} from "./tiles.js";

const viewer = $("viewer");
const picture = viewer.querySelector(".stage .photo");
const maskPicture = viewer.querySelector(".stage .mask-overlay");
const maskBtn = $("viewerMaskBtn");

export const viewerIsOpen = () => !viewer.hidden;
export const closeViewer = () => { viewer.hidden = true; };

function renderViewerQuality(image) {
  const choices = DATA.qualityChoices ?? [];
  if (!choices.length) return [];
  const score = formatScore(image.qualityScore);
  return [
    score ? el("span", {class: "vq-score", title: `美学评分 ${image.qualityScore.toFixed(3)}`}, score) : null,
    ...choices.map(choice => {
      const label = choice.tags.map(human).join(", ") || choice.raw || "不加词";
      const on = image.qualityTier === choice.tier;
      const was = image.qualityEdited && image.qualityDefaultTier === choice.tier;
      const shortcut = choice.tier <= 9 ? String(choice.tier) : "";
      return el("button", {
        class: "vq-btn" + (on ? " on" : "") + (was ? " was" : ""),
        title: [
          choice.range ? `分数 ${choice.range}` : "",
          was ? "模型原判" : "",
          shortcut ? `快捷键 ${shortcut}` : "",
        ].filter(Boolean).join(" · "),
        onclick: () => setQuality([image.key], choice.tier),
      }, shortcut ? el("kbd", {}, shortcut) : null, label);
    }),
    image.qualityEdited ? el("button", {
      class: "vq-act",
      title: `还原为模型打分（${image.qualityDefault || "不加"}） [0]`,
      onclick: () => setQuality([image.key], "auto"),
    }, "↩") : null,
    image.qualityRaw || image.qualityTier === 0 ? el("button", {
      class: "vq-act" + (image.qualityTier === 0 ? " on" : ""),
      title: "这张图不加质量词",
      onclick: () => setQuality([image.key], 0),
    }, "×") : null,
  ];
}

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
  viewer.querySelector(".v-quality").replaceChildren(...renderViewerQuality(image));
  const hasChoices = Boolean(DATA.qualityChoices?.length);
  viewer.querySelector(".note").textContent = S.step?.noteInViewer?.(image) || (hasChoices ? "" : qualityNote(image));
  viewer.querySelector(".flag").textContent = whyExcluded(image);

  maskBtn.hidden = !image.hasMask;
  maskBtn.classList.toggle("on", S.showMasks && image.hasMask);
  const showMask = S.showMasks && image.hasMask;
  maskPicture.hidden = !showMask;
  if (showMask) {
    maskPicture.src = maskUrl(image.key);
  }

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

maskBtn.onclick = () => { S.showMasks = !S.showMasks; emit("masksToggled"); };
viewer.querySelector(".close").onclick = closeViewer;
viewer.querySelector(".prev").onclick = () => move(-1, false);
viewer.querySelector(".next").onclick = () => move(1, false);
viewer.querySelector(".stage").onclick = event => { if (event.target !== picture && event.target !== maskPicture) closeViewer(); };
on("selectionChanged", render);
on("imagesChanged", render);
on("masksToggled", render);
on("openViewer", openViewer);
