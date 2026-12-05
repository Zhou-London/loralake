import {setConditions} from "./actions.js";
import {el} from "./dom.js";
import {DATA, emit} from "./state.js";
import {countImagesWith, human, isPattern, parseQuery} from "./tags.js";

const GROUPS = [{kind: "include", label: "只包含", option: "includeImages"},
                {kind: "exclude", label: "排除", option: "excludeImages"}];

const withTag = (tags, tag) => tag && !tags.includes(tag) ? [...tags, tag] : tags;
const withoutTag = (tags, tag) => tags.filter(existing => existing !== tag);

function chip(group, tag) {
  const images = countImagesWith(tag);
  // 列表里只有图片上出现过的 tag，通配符和没有图片带的 tag 用搜索来看
  const what = isPattern(tag) || !images ? {query: tag} : {tag};
  // 带着被排除的 tag 的图片都在「已排除」里
  const whereToLook = {...what, filter: group.kind === "exclude" ? "excluded" : "all"};
  return el("span", {class: "chip"},
    el("button", {class: "t", onclick: () => emit("goTo", {step: "images", ...whereToLook})}, human(tag)),
    el("span", {class: "n"}, images),
    el("button", {class: "x", onclick: () => setConditions({[group.kind]: withoutTag(DATA.options[group.option], tag)})},
       "×"));
}

export function renderConditions(bar) {
  bar.replaceChildren(...GROUPS.map(group => el("div", {class: "rule " + group.kind},
    el("span", {class: "label"}, group.label), DATA.options[group.option].map(tag => chip(group, tag)))));
}

export function toggleCondition(kind, tag) {
  const {includeImages, excludeImages} = DATA.options;
  const adding = !(kind === "include" ? includeImages : excludeImages).includes(tag);
  return setConditions({
    include: kind === "include" && adding ? [...includeImages, tag] : withoutTag(includeImages, tag),
    exclude: kind === "exclude" && adding ? [...excludeImages, tag] : withoutTag(excludeImages, tag)});
}

export function pinQuery(query) {
  const terms = parseQuery(query);
  const tagsOf = negated => terms.filter(term => term.negated === negated).map(term => term.tag);
  return setConditions({include: tagsOf(false).reduce(withTag, DATA.options.includeImages),
                        exclude: tagsOf(true).reduce(withTag, DATA.options.excludeImages)});
}
