import {configureBuckets} from "../actions.js";
import {el, emptyView} from "../dom.js";
import {DATA, S, isExcluded, isKept} from "../state.js";
import {matches, parseQuery} from "../tags.js";
import {tile} from "../tiles.js";

const LARGEST_DENOMINATOR = 16;
const FRACTION_TOLERANCE = 0.01;
const SHAPE_SIZE = 16;
const MAX_BUCKETS_LIMIT = 16;

const keptCount = () => DATA.images.filter(isKept).length;
const candidates = () => DATA.images.filter(image => !isExcluded(image));

function asFraction(ratio) {
  for (let height = 1; height <= LARGEST_DENOMINATOR; height++) {
    const width = Math.round(ratio * height);
    if (width && Math.abs(width / height - ratio) / ratio <= FRACTION_TOLERANCE) return `${width}:${height}`;
  }
  return ratio.toFixed(2);
}

function shape(ratio) {
  const width = Math.round(SHAPE_SIZE * Math.min(1, ratio));
  const height = Math.round(SHAPE_SIZE / Math.max(1, ratio));
  return el("i", {class: "shape", style: `width: ${width}px; height: ${height}px`});
}

// 每个分辨率下的同一个桶各自截到 batch 的整数倍，零头都是这么多
const cutOffIn = images => images * DATA.buckets.uses % DATA.buckets.batch;
const usesInAnEpoch = () => DATA.buckets.uses * DATA.buckets.resolutions;

function fewestToChange(kept, direction) {
  for (let images = 1; images <= DATA.buckets.batch; images++)
    if (kept + direction * images >= 0 && !cutOffIn(kept + direction * images)) return images;
  return null;
}

// 画出凑不满的那个 batch：实心格是被截掉的，空心格是还差的
function lastBatch(kept) {
  const cutOff = cutOffIn(kept);
  if (!cutOff) return null;
  return el("span", {class: "last-batch", title: `−${fewestToChange(kept, -1)} / +${fewestToChange(kept, 1)}`},
    Array.from({length: DATA.buckets.batch}, (_, index) => el("i", {class: index < cutOff ? "cut" : ""})));
}

function currentStateSnapshot() {
  const {ratios, maxBuckets, minBucketSize, customized} = DATA.buckets;
  if (!customized) return {reset: true};
  return ratios.length ? {ratios: [...ratios]} : {maxBuckets, minBucketSize};
}

function stepper(label, valueText, canDec, onDec, canInc, onInc, title = "") {
  return el("span", {class: "bucket-ctl", title},
    el("span", {class: "ctl-label"}, label),
    el("button", {class: "step-btn", disabled: !canDec, onclick: onDec}, "−"),
    el("b", {class: "ctl-val"}, valueText),
    el("button", {class: "step-btn", disabled: !canInc, onclick: onInc}, "+"));
}

function summary() {
  const {batch, ratios, dropped, stepsPerEpoch, meanCrop} = DATA.buckets;
  const stat = (label, value, alert) => el("span", {class: alert ? "alert" : ""}, label, el("b", {}, value));
  return el("div", {class: "bucket-summary"},
    dropped ? stat(usesInAnEpoch() > 1 ? "截掉" : "用不上", dropped, true) : null,
    stat("桶数", ratios.length),
    stat("batch", batch), stat("每张", `×${usesInAnEpoch()}`), stat("步 / epoch", stepsPerEpoch),
    stat("裁切", `${(meanCrop * 100).toFixed(1)}%`));
}

function mergeButton(index, kept) {
  if (DATA.buckets.ratios.length <= 1) return null;
  const isTiny = kept <= DATA.buckets.batch;
  return el("button", {
    class: "merge-btn" + (isTiny ? " suggest" : ""),
    title: "移除这个桶，把其中的图片自动并入宽高比最接近的相邻桶",
    onclick: () => {
      const before = currentStateSnapshot();
      const remaining = DATA.buckets.ratios.filter((_, i) => i !== index);
      configureBuckets({ratios: remaining}, `已将 ${kept} 张图片并入相邻桶`, before);
    },
  }, "并入邻桶");
}

function bucketSection(ratio, index, sizes, members, shown) {
  const kept = members.filter(isKept).length;
  return el("section", {class: "bucket"},
    el("h2", {}, shape(ratio), asFraction(ratio), el("span", {}, kept), lastBatch(kept), mergeButton(index, kept),
      el("span", {class: "sizes"}, sizes.map(([width, height]) => `${width}×${height}`).join(" · "))),
    el("div", {class: "grid"}, shown.map(image => tile(image.key))));
}

export default {
  id: "buckets",
  label: "分桶",
  filter: "kept",

  count() {
    return DATA.buckets.dropped ? {images: DATA.buckets.dropped, needsAttention: true} : null;
  },

  filters() {
    return [["kept", "参与训练", keptCount()], ["all", "连同丢弃的", candidates().length]];
  },

  tools() {
    const {batch, maxBuckets, minBucketSize, customized} = DATA.buckets;
    const stepSize = Math.max(1, batch);
    const setAuto = (nextMax, nextMin) =>
      configureBuckets({maxBuckets: nextMax, minBucketSize: nextMin});
    return [
      stepper(
        "最多桶数",
        String(maxBuckets),
        maxBuckets > 1,
        () => setAuto(maxBuckets - 1, minBucketSize),
        maxBuckets < MAX_BUCKETS_LIMIT,
        () => setAuto(maxBuckets + 1, minBucketSize),
        "自动规划分桶时允许拆出的最大桶数",
      ),
      stepper(
        "每桶最少",
        minBucketSize > 0 ? `${minBucketSize} 张` : "自动",
        minBucketSize > 0,
        () => setAuto(maxBuckets, Math.max(0, minBucketSize - stepSize)),
        keptCount() > minBucketSize + stepSize,
        () => setAuto(maxBuckets, minBucketSize + stepSize),
        "少于该张数的桶会自动并入相邻桶（按 batch 步进）",
      ),
      customized ? el("button", {
        class: "btn reset-buckets",
        onclick: () => configureBuckets({reset: true}, "已恢复默认自动分桶", currentStateSnapshot()),
      }, "恢复默认") : null,
    ];
  },

  render(main) {
    const terms = parseQuery(S.query);
    const showsDropped = this.filter === "all";
    const sections = DATA.buckets.ratios.map((ratio, index) => {
      const members = candidates().filter(image => DATA.buckets.of[image.key] === index);
      const shown = members.filter(image => (showsDropped || isKept(image)) && matches(image, terms));
      return {section: bucketSection(ratio, index, DATA.buckets.sizes[index], members, shown), shown};
    });
    main.replaceChildren(...(sections.length ? [summary(), ...sections.map(({section}) => section)]
                                              : [emptyView("∅")]));
    return sections.flatMap(({shown}) => shown.map(image => image.key));
  },
};
