import {el} from "./dom.js";
import {canonical, human} from "./tags.js";

// 左侧的 tag 列表：entries() 给出 [tag, 数据]，details(tag, 数据) 给出名字后面的内容
export function makeTagList({placeholder, entries, selected, select, details, mark = () => ""}) {
  let query = "";
  let rows = null;

  function row(tag, data) {
    return el("div", {class: `row ${mark(tag)}` + (tag === selected() ? " on" : "")},
      el("button", {class: "name", onclick: () => select(tag)}, human(tag)), details(tag, data));
  }

  function paint() {
    if (!rows) return;
    const all = entries();
    const listed = all.filter(([tag]) => tag.includes(canonical(query)));
    rows.replaceChildren(
      el("div", {class: "row all" + (selected() ? "" : " on")},
         el("button", {class: "name", onclick: () => select(null)}, "全部 tag"),
         el("span", {class: "n"}, `${all.length} 种`)),
      ...listed.map(([tag, data]) => row(tag, data)));
  }

  function render(note = null) {
    const scrolledTo = rows?.scrollTop ?? 0;
    const input = el("input", {placeholder, value: query, autocomplete: "off", spellcheck: false,
                               oninput: () => { query = input.value; paint(); }});
    rows = el("div", {class: "rows"});
    paint();
    const list = el("nav", {class: "taglist"}, input, rows, note);
    // 列表接到页面上之后才能滚动
    queueMicrotask(() => {
      rows.scrollTop = scrolledTo;
      rows.querySelector(".on")?.scrollIntoView({block: "nearest"});
    });
    return list;
  }

  return {render, paint};
}
