import {setQuality} from "./act.js";
import {$, el} from "./dom.js";
import {move, toggleStage} from "./selector.js";
import {DATA, S, emit, finalSamples, images, isKept, on} from "./store.js";
import {formatScore, human, qualityNote} from "./tags.js";
import {finalFull, finalMaskUrl, finalThumb, full, maskUrl, thumb, whyExcluded} from "./tiles.js";

const viewer = $("viewer");
const picture = viewer.querySelector(".stage .photo");
const maskPicture = viewer.querySelector(".stage .mask-overlay");
const maskBtn = $("viewerMaskBtn");
const stageBtn = $("viewerStageBtn");
const origBtn = $("viewerOrigBtn");
const captionBar = $("viewerCaption");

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

function loadViewerPhoto(cacheKey, lowSrc, highSrc) {
  if (picture.dataset.key === cacheKey) return;
  picture.dataset.key = cacheKey;
  picture.src = lowSrc;
  const sharp = new Image();
  sharp.onload = () => { if (picture.dataset.key === cacheKey) picture.src = sharp.src; };
  sharp.src = highSrc;
}

function renderFinalViewer(sample) {
  const sourceImage = images.get(sample.key);
  const transformed = sample.logoCropped || sample.logoInpainted || sample.isSubjectCrop;
  const comparing = S.compareOriginal && transformed;
  viewer.classList.toggle("dropped", Boolean(sample.excluded));
  viewer.querySelector(".pos").textContent = `${S.visible.indexOf(sample.key) + 1} / ${S.visible.length}`;
  const post = viewer.querySelector(".bar a");
  post.textContent = "#" + sample.id + (sample.isSubjectCrop ? ` (${sample.key.slice(sample.key.lastIndexOf("_c"))})` : "");
  post.href = sample.url || finalFull(sample);
  const dimsChanged = sample.w !== sample.origW || sample.h !== sample.origH;
  const dimsParts = [
    `${sample.w}×${sample.h}` + (dimsChanged ? ` ← ${sample.origW}×${sample.origH}` : ""),
    sample.bucketSize ? `分桶 ${sample.bucketSize}` : "",
  ].filter(Boolean);
  viewer.querySelector(".dims").textContent = dimsParts.join(" · ");
  viewer.querySelector(".v-quality").replaceChildren(...(sourceImage ? renderViewerQuality(sourceImage) : []));
  viewer.querySelector(".note").textContent = S.step?.noteInViewer?.(sample) || "";
  viewer.querySelector(".flag").textContent = sample.excluded ? "已排除" : (comparing ? "原图对比中" : "");

  const staged = S.staged.has(sample.key);
  stageBtn.classList.toggle("on", staged);
  stageBtn.textContent = staged ? "✓ 已暂存 (S)" : "+ 缓冲区 (S)";

  origBtn.hidden = !transformed;
  origBtn.classList.toggle("on", comparing);
  origBtn.textContent = comparing ? "看最终图 (O)" : "对比原图 (O)";

  const canMask = !comparing && sample.hasLossMask;
  maskBtn.hidden = !canMask;
  maskBtn.classList.toggle("on", S.showMasks && canMask);
  const showMask = S.showMasks && canMask;
  maskPicture.hidden = !showMask;
  if (showMask) maskPicture.src = finalMaskUrl(sample);

  captionBar.hidden = !sample.caption;
  captionBar.textContent = sample.caption;

  const lowSrc = comparing ? thumb(sample.parentKey) : finalThumb(sample);
  const highSrc = comparing ? full(sample.parentKey) : finalFull(sample);
  loadViewerPhoto(`final:${sample.key}:${sample.imageVersion}:${comparing ? "orig" : "final"}`, lowSrc, highSrc);
}

function render() {
  if (viewer.hidden) return;
  if (S.step?.id === "final_preview") {
    const sample = finalSamples.get(S.focus);
    if (!sample) return closeViewer();
    return renderFinalViewer(sample);
  }
  const image = images.get(S.focus);
  if (!image) return closeViewer();
  origBtn.hidden = true;
  captionBar.hidden = true;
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

  const staged = S.staged.has(image.key);
  stageBtn.classList.toggle("on", staged);
  stageBtn.textContent = staged ? "✓ 已暂存 (S)" : "+ 缓冲区 (S)";

  maskBtn.hidden = !image.hasMask;
  maskBtn.classList.toggle("on", S.showMasks && image.hasMask);
  const showMask = S.showMasks && image.hasMask;
  maskPicture.hidden = !showMask;
  if (showMask) {
    maskPicture.src = maskUrl(image.key);
  }

  loadViewerPhoto(`src:${image.key}`, thumb(image.key), full(image.key));
}

export function openViewer() {
  if (!S.focus) return;
  viewer.hidden = false;
  render();
}

export const toggleViewer = () => viewer.hidden ? openViewer() : closeViewer();

stageBtn.onclick = () => { if (S.focus) toggleStage(S.focus); };
origBtn.onclick = () => { S.compareOriginal = !S.compareOriginal; emit("compareToggled"); };
maskBtn.onclick = () => { S.showMasks = !S.showMasks; emit("masksToggled"); };
viewer.querySelector(".close").onclick = closeViewer;
viewer.querySelector(".prev").onclick = () => move(-1, false);
viewer.querySelector(".next").onclick = () => move(1, false);
viewer.querySelector(".stage").onclick = event => { if (event.target !== picture && event.target !== maskPicture) closeViewer(); };
on("focusChanged", render);
on("stagedChanged", render);
on("imagesChanged", render);
on("finalPreviewChanged", render);
on("masksToggled", render);
on("compareToggled", render);
on("openViewer", openViewer);
