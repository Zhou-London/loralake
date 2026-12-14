import {computePreview} from "../act.js";
import {stageVisibleTools} from "../action_bar.js";
import {el, emptyView} from "../dom.js";
import {syncVisible} from "../selector.js";
import {DATA, S, emit} from "../store.js";
import {parseQuery} from "../tags.js";
import {paintTile, removeTile, tile} from "../tiles.js";

const isTransformed = sample => sample.logoCropped || sample.logoInpainted || sample.isSubjectCrop;
const isLogoHandled = sample => sample.logoCropped || sample.logoInpainted || sample.hasLogoMask;
const isProcessed = sample => isTransformed(sample) || sample.hasLossMask;

const SHOWN_BY_FILTER = {
  all: () => true,
  processed: isProcessed,
  logo: isLogoHandled,
  crop: sample => sample.isSubjectCrop,
  mask: sample => sample.hasLossMask,
};

const list = () => DATA.finalPreview ?? [];
const activeList = () => list().filter(sample => !sample.excluded);
const excludedList = () => list().filter(sample => sample.excluded);
const countActive = filter => activeList().filter(SHOWN_BY_FILTER[filter]).length;

function matchesSample(sample, terms) {
  if (!terms.length) return true;
  const captionLower = sample.caption.toLowerCase();
  const tokens = new Set(
    [...sample.fixed, ...sample.shufflable].map(tag => tag.toLowerCase().replaceAll(" ", "_")),
  );
  return terms.every(({negated, pattern, tag}) => {
    const hit = pattern
      ? [...tokens].some(candidate => pattern.test(candidate))
      : tokens.has(tag) || captionLower.includes(tag.replaceAll("_", " ")) || String(sample.id) === tag || sample.key === tag;
    return negated ? !hit : hit;
  });
}

function sampleBadge(sample) {
  if (sample.excluded) return sample.isSubjectCrop ? "已排除子图" : "已排除原图";
  if (S.compareOriginal && isTransformed(sample)) return "原图对比";
  const parts = [];
  if (sample.isSubjectCrop) parts.push("主体裁切");
  if (sample.logoCropped && sample.logoInpainted) parts.push("裁切+修补");
  else if (sample.logoCropped) parts.push("Logo裁切");
  else if (sample.logoInpainted) parts.push("LaMa修补");
  else if (sample.hasLogoMask) parts.push("LogoMask");
  if (!parts.length && sample.whiteBg) parts.push("白底");
  return parts.join(" · ");
}

function summaryBar(samples) {
  const logoCropped = samples.filter(sample => sample.logoCropped).length;
  const logoInpainted = samples.filter(sample => sample.logoInpainted).length;
  const logoMasked = samples.filter(sample => sample.hasLogoMask).length;
  const subjectCrops = samples.filter(sample => sample.isSubjectCrop).length;
  const lossMasks = samples.filter(sample => sample.hasLossMask).length;
  const stat = (label, value) => el("span", {}, label, el("b", {}, value.toLocaleString()));
  return el("div", {class: "bucket-summary final-summary"},
    stat("最终参与训练", samples.length),
    logoCropped ? stat("Logo 裁切", logoCropped) : null,
    logoInpainted ? stat("LaMa 修补", logoInpainted) : null,
    logoMasked ? stat("Logo Mask", logoMasked) : null,
    subjectCrops ? stat("主体裁切", subjectCrops) : null,
    lossMasks ? stat("含损失 Mask", lossMasks) : null);
}

let computing = false;

const step = {
  id: "final_preview",
  label: "最终预览",
  filter: "all",
  excludeReason: "final",

  count() {
    return {images: activeList().length};
  },

  decorate(sample) {
    return {badge: sampleBadge(sample)};
  },

  filters() {
    const items = [["all", "全部", countActive("all")]];
    const processed = countActive("processed");
    if (processed > 0 || DATA.options.logoClean !== "off" || DATA.options.subjectCrop) {
      items.push(["processed", "已处理", processed]);
    }
    const logo = countActive("logo");
    if (logo > 0 || DATA.options.logoClean !== "off") items.push(["logo", "Logo 清理", logo]);
    const crop = countActive("crop");
    if (crop > 0 || DATA.options.subjectCrop) items.push(["crop", "主体裁切", crop]);
    const mask = countActive("mask");
    if (mask > 0) items.push(["mask", "含 Mask", mask]);
    return items;
  },

  filtersApart() {
    const apart = [];
    const stagedCount = list().filter(sample => S.staged.has(sample.key)).length;
    if (stagedCount > 0 || this.filter === "staged") {
      apart.push(["staged", "缓冲区", stagedCount]);
    }
    const excludedCount = excludedList().length;
    if (excludedCount > 0 || this.filter === "excluded") {
      apart.push(["excluded", "已排除", excludedCount]);
    }
    return apart;
  },

  tools() {
    const hasTransformed = activeList().some(isTransformed);
    const hasPostPasses = DATA.options.logoClean !== "off" || DATA.options.subjectCrop;
    return [
      el("button", {
        class: "btn" + (S.showMasks ? " active-toggle" : ""),
        title: "叠加显示最终损失 Mask（白底 + Logo 遮罩） (M)",
        onclick: () => {
          S.showMasks = !S.showMasks;
          emit("masksToggled");
        },
      }, S.showMasks ? "Mask 叠加：开" : "Mask 叠加：关", el("kbd", {}, "M")),
      hasTransformed ? el("button", {
        class: "btn" + (S.compareOriginal ? " active-toggle" : ""),
        title: "在最终训练图与原图之间切换对比 (O)",
        onclick: () => {
          S.compareOriginal = !S.compareOriginal;
          emit("compareToggled");
        },
      }, S.compareOriginal ? "对比原图：开" : "对比原图：关", el("kbd", {}, "O")) : null,
      hasPostPasses ? el("button", {
        class: "btn",
        disabled: computing,
        title: "补算新恢复图片的 Logo 清理与主体裁切预览",
        onclick: async () => {
          computing = true;
          emit("viewChanged");
          try {
            await computePreview();
          } finally {
            computing = false;
            emit("viewChanged");
          }
        },
      }, computing ? "计算中…" : "补算缺失预览") : null,
      ...stageVisibleTools(),
    ];
  },

  visibleKeys() {
    const active = activeList();
    const terms = parseQuery(S.query);
    let source;
    if (this.filter === "excluded") {
      source = excludedList();
    } else if (this.filter === "staged") {
      source = list().filter(sample => S.staged.has(sample.key));
    } else {
      if (!SHOWN_BY_FILTER[this.filter]) this.filter = "all";
      source = active.filter(SHOWN_BY_FILTER[this.filter]);
    }
    return source.filter(sample => matchesSample(sample, terms)).map(sample => sample.key);
  },

  render(main) {
    const active = activeList();
    const keys = this.visibleKeys();
    main.replaceChildren(
      summaryBar(active),
      keys.length ? el("div", {class: "grid"}, keys.map(tile)) : emptyView("∅"),
    );
    return keys;
  },

  syncGrid(main) {
    const grid = main.querySelector(".grid");
    const nextKeys = this.visibleKeys();
    const currentSet = new Set(S.visible);
    if (!grid || nextKeys.some(key => !currentSet.has(key))) return false;
    const summary = main.querySelector(".final-summary");
    if (summary) summary.replaceWith(summaryBar(activeList()));
    const nextSet = new Set(nextKeys);
    for (const key of S.visible) {
      if (!nextSet.has(key)) removeTile(key);
    }
    for (const key of nextKeys) paintTile(key);
    if (!nextKeys.length) grid.replaceWith(emptyView("∅"));
    syncVisible(nextKeys);
    return true;
  },

  noteInViewer(sample) {
    return sampleBadge(sample);
  },
};

export default step;
