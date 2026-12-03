import {el, emptyView} from "../dom.js";
import {api} from "../server.js";
import {setSelection} from "../selection.js";
import {DATA, S, emit, images} from "../state.js";
import {human, matches, parseQuery, tagSet} from "../tags.js";
import {full, thumb, tile} from "../tiles.js";

const LEAVING_MILLISECONDS = 300;
const groupOf = new Map();
DATA.groups.forEach((group, index) => group.keys.forEach(key => groupOf.set(key, index)));

const settled = group => group.confirmed || group.keys.filter(key => !images.get(key).dropped).length <= 1;
const pendingCount = () => DATA.groups.filter(group => !settled(group)).length;
const autoDroppedCount = () => DATA.autoDropped.reduce((total, {copies}) => total + copies.length, 0);
const postLink = image => image.url ? el("a", {href: image.url, target: "_blank", rel: "noreferrer"}, "#" + image.id)
                                    : "#" + image.id;
const cardOf = index => document.querySelector(`.group[data-group="${index}"]`);

function paintGroup(card, group) {
  const done = settled(group);
  card.classList.toggle("done", done);
  card.querySelector(".confirm").replaceChildren(...(done ? ["✓"] : ["确认", el("kbd", {}, "↵")]));
}

function groupCard(group, index) {
  const mostPixels = Math.max(...group.keys.map(key => images.get(key).w * images.get(key).h));
  const members = group.keys.map(key => {
    const image = images.get(key);
    const helpful = DATA.infoTags.filter(tag => tagSet(image).has(tag));
    return el("figure", {}, tile(key), el("figcaption", {},
      el("div", {}, postLink(image), " · ",
         el("span", {class: image.w * image.h === mostPixels ? "best" : ""}, `${image.w}×${image.h}`),
         ` · ${image.kb} KB`),
      helpful.length ? el("div", {class: "info"}, helpful.map(tag => el("span", {}, human(tag)))) : null));
  });
  const card = el("section", {class: "group", "data-group": index},
    el("div", {class: "members"}, el("div", {class: "why"}, group.why.map(reason => el("span", {}, reason))), members),
    el("button", {class: "confirm", onclick: () => confirm(index)}));
  paintGroup(card, group);
  return card;
}

function autoDroppedCard({kept, copies}) {
  const image = images.get(kept);
  return el("section", {class: "group"},
    el("div", {class: "members"}, el("div", {class: "why"}, el("span", {}, "像素相同，只留最大的一张")),
      el("figure", {}, tile(kept), el("figcaption", {},
        el("div", {}, postLink(image), ` · ${image.w}×${image.h} · ${image.kb} KB`),
        el("div", {class: "kept-note"}, "保留"))),
      copies.map(copy => el("figure", {class: "copy"},
        el("a", {href: full(copy.key), target: "_blank"}, el("img", {src: thumb(copy.key), loading: "lazy", alt: ""})),
        el("figcaption", {}, el("div", {}, postLink(copy), ` · ${copy.w}×${copy.h} · ${copy.kb} KB`),
           el("div", {class: "copy-note"}, "已自动去除"))))));
}

async function confirm(index) {
  const group = DATA.groups[index];
  if (settled(group)) return;
  await api("/api/confirm", {group: index});
  group.confirmed = true;
  emit("imagesChanged", []);
  const card = cardOf(index);
  if (!card) return;
  paintGroup(card, group);
  if (step.filter !== "pending") return;
  const next = card.nextElementSibling;
  const nextKey = next?.querySelector(".tile")?.dataset.key;
  if (nextKey) {
    setSelection([nextKey], nextKey);
    next.scrollIntoView({behavior: "smooth", block: "start"});
  }
  card.classList.add("leaving");
  setTimeout(() => {
    const main = card.parentElement;
    card.remove();
    S.visible = S.visible.filter(key => groupOf.get(key) !== index);
    if (main && !main.querySelector(".group")) main.replaceChildren(emptyView("✓"));
  }, LEAVING_MILLISECONDS);
}

const step = {
  id: "dedup",
  label: "去重",
  filter: "pending",
  hints: [["D", "丢弃 / 恢复"], ["↵", "这一组看完了"], ["空格", "看大图"]],

  status() {
    const pending = pendingCount();
    if (pending) return {text: `${pending} 组待确认`, pending: true};
    return {text: DATA.groups.length ? "都确认了" : "没有疑似重复"};
  },

  filters() {
    return [["pending", "待确认", pendingCount()], ["all", "全部", DATA.groups.length],
            ["auto", "自动去除", autoDroppedCount()]];
  },

  render(main) {
    const terms = parseQuery(S.query);
    if (this.filter === "auto") {
      const shown = DATA.autoDropped.filter(({kept}) => matches(images.get(kept), terms));
      main.replaceChildren(...(shown.length ? shown.map(autoDroppedCard) : [emptyView("∅")]));
      return shown.map(({kept}) => kept);
    }
    const shown = DATA.groups.map((group, index) => [group, index]).filter(([group]) =>
      (this.filter === "all" || !settled(group)) && group.keys.some(key => matches(images.get(key), terms)));
    main.replaceChildren(...(shown.length ? shown.map(([group, index]) => groupCard(group, index)) : [emptyView("✓")]));
    return shown.flatMap(([group]) => group.keys);
  },

  imagesChanged(keys) {
    for (const index of new Set(keys.filter(key => groupOf.has(key)).map(key => groupOf.get(key)))) {
      const card = cardOf(index);
      if (card?.querySelector(".confirm")) paintGroup(card, DATA.groups[index]);
    }
  },

  onKey(event) {
    if (event.key !== "Enter" || this.filter === "auto" || !groupOf.has(S.focus)) return false;
    confirm(groupOf.get(S.focus));
    return true;
  },

  indexAfterMovingVertically(direction) {
    if (this.filter === "auto") return S.visible.indexOf(S.focus) + direction;
    const shownGroups = [...new Set(S.visible.map(key => groupOf.get(key)))];
    const target = Math.max(0, Math.min(shownGroups.length - 1, shownGroups.indexOf(groupOf.get(S.focus)) + direction));
    return S.visible.findIndex(key => groupOf.get(key) === shownGroups[target]);
  },
};

export default step;
