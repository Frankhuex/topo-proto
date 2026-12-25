"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("canvas"),
  view = $("viewport");
let state,
  page,
  selected,
  draft,
  zoom = 1,
  dirty = false,
  busy = false,
  timer;
let workspace = "",
  projectId = null,
  revision = 0,
  projects = [];
const editorURL = (path) => path + (path.includes("?") ? "&" : "?") + "workspace=" + workspace;
const pageURL = (id) => "api/pages/" + encodeURIComponent(id);
const nameOf = (id) =>
  state.authors.find((a) => a.author_id === id)?.name || (id < 0 ? "待确认" : "已合并作者");
function node(tag, text, parent, cls) {
  const n = document.createElement(tag);
  n.textContent = text;
  if (cls) n.className = cls;
  parent.append(n);
  return n;
}
function button(parent, text, fn, title = text) {
  const b = node("button", text, parent);
  b.title = title;
  b.onclick = fn;
  return b;
}
function toast(text) {
  clearTimeout(timer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  timer = setTimeout(() => ($("toast").hidden = true), 3600);
}
async function request(path, body) {
  const opts =
    body === undefined
      ? {}
      : {
          method: "POST",
          ...(body instanceof FormData
            ? { body }
            : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
        };
  const r = await fetch(workspace ? editorURL(path) : path, opts);
  if (!r.ok) {
    const data = await r.json().catch(() => ({}));
    throw Error(typeof data.detail === "string" ? data.detail : "请求失败，请检查文件和服务状态");
  }
  return r.json();
}
async function run(fn) {
  if (busy) return;
  busy = true;
  $("proofPanel").inert = true;
  document.body.style.cursor = "progress";
  try {
    await fn();
  } catch (e) {
    toast(e.message);
  } finally {
    busy = false;
    $("proofPanel").inert = false;
    document.body.style.cursor = "";
  }
}
function mark(value) {
  dirty = value;
  $("status").textContent = dirty ? "未保存" : projectId ? "已保存 v" + revision : "本地导入";
  if (projectId) heartbeat();
}
function imageURL(p) {
  return editorURL(pageURL(p.page_id) + "/image?v=" + encodeURIComponent(p.image_version || ""));
}

// Keep at most one neighboring scan decoded. Other scans use the browser cache.
let neighbor;
function showScan() {
  const scan = $("scan");
  if (!page) {
    scan.removeAttribute("src");
    neighbor = null;
    return;
  }
  const url = imageURL(page);
  if (scan.getAttribute("src") !== url) scan.src = url;
  const index = state.pages.findIndex((p) => p.page_id === page.page_id);
  const next = state.pages[index + 1];
  neighbor = null;
  if (!next || navigator.connection?.saveData) return;
  neighbor = new Image();
  neighbor.fetchPriority = "low";
  neighbor.src = imageURL(next);
  neighbor.decode().catch(() => {});
}
function refresh(data, changed = true) {
  const reset = page?.page_id !== data.page?.page_id || data.reset;
  state = data.state;
  page = data.page;
  selected = draft = null;
  if (reset) {
    zoom = 1;
    view.scrollTo(0, 0);
  }
  if (changed) {
    annotationVersion++;
    mark(true);
  }
  $("project").textContent = state.project_name;
  $("model").textContent = state.encoder;
  $("undo").disabled = !state.can_undo;
  $("count").textContent = state.pages.length;
  $("total").textContent = state.num_authors + " 位";
  $("current").textContent = page?.display_name || "";
  $("paper").hidden = !page;
  $("empty").hidden = !!page;
  $("empty").textContent = "导入第一张扫描图片，开始标注";
  if (reset || !$("scan").getAttribute("src")) showScan();
  renderPages();
  renderAuthors();
  renderSelection();
  sizePaper();
  renderLogs();
  settings();
}
function mutate(path, body, message) {
  return run(async () => {
    await flushEdits();
    const data = await request(path, body);
    const updated = data.page || (page ? await request(pageURL(page.page_id)) : null);
    refresh({ state: data.state || data, page: updated });
    if (mode !== "annotation") await setMode(mode);
    toast(message);
  });
}
function selectPage(p, focusId = null) {
  if (page?.page_id === p.page_id) return;
  run(async () => {
    // Fetch the latest annotations in parallel with image loading and decoding.
    const img = neighbor?.getAttribute("src") === imageURL(p) ? neighbor : new Image();
    img.src = imageURL(p);
    img.decode().catch(() => {});
    page = await request(pageURL(p.page_id));
    zoom = 1;
    selected = draft = null;
    focusKey = null;
    $("current").textContent = page.display_name;
    renderAuthors();
    showScan();
    settings();
    view.scrollTo(0, 0);
    sizePaper();
    renderSelection();
    for (const [i, row] of [...$("pages").children].entries())
      row.classList.toggle("active", state.pages[i] === p);
    $("left").classList.remove("open");
    if (mode === "proof") {
      renderProof();
      if (focusId) focusSource(focusId, true);
    }
  });
}
function rename(row, old, save) {
  if (row.querySelector("input")) return;
  const prev = [...row.childNodes],
    field = document.createElement("input");
  field.maxLength = 120;
  field.value = old;
  field.setAttribute("aria-label", "新名称");
  row.replaceChildren(field);
  field.select();
  field.onblur = () => row.replaceChildren(...prev);
  field.onkeydown = (e) => {
    if (e.key === "Escape") field.blur();
    if (e.key === "Enter" && !e.isComposing) {
      const name = field.value.trim();
      field.blur();
      if (name !== old) save(name);
    }
  };
}
function renamePage(p, row) {
  rename(row, p.display_name, (name) => mutate(pageURL(p.page_id) + "/rename", { name }, "图片已重命名"));
}
function renderPages() {
  $("pages").replaceChildren();
  state.pages.forEach((p, i) => {
    const row = node("div", "", $("pages"), "page" + (page?.page_id === p.page_id ? " active" : ""));
    const b = button(row, "", () => selectPage(p), p.display_name);
    node("small", String(i + 1).padStart(2, "0"), b);
    node("b", p.display_name, b);
    node("small", p.num_lines + " 行，" + p.authors.length + " 位作者", b);
    b.ondblclick = () => renamePage(p, row);
    button(row, "✎", () => renamePage(p, row), "重命名图片").className = "pencil";
    const remove = button(row, "×", () => openDeletion(p), "删除图片");
    remove.className = "removePage";
    remove.setAttribute("aria-label", "删除图片 " + p.display_name);
    row.oncontextmenu = (e) => {
      if (mode !== "annotation" || e.target.matches("input")) return;
      e.preventDefault();
      openDeletion(p);
    };
  });
}
function openDeletion(p) {
  if (busy || mode !== "annotation") return;
  if (draft) return toast("请先确认或取消分界线调整");
  const dialog = $("deleteDialog"),
    choice = $("deleteMode"),
    apply = $("deleteApply");
  const path = pageURL(p.page_id) + "/delete";
  $("deleteTitle").textContent = "删除图片「" + p.display_name + "」？";
  choice.value = "keep";
  choice.disabled = state.pages.length === 1;
  const preview = () =>
    run(async () => {
      choice.disabled = apply.disabled = true;
      $("deleteDetails").textContent = "";
      $("deleteReport").textContent = "正在计算影响…";
      try {
        const { report: r } = await request(path, { preview: true, reroute: choice.value === "reroute" });
        $("deleteDetails").textContent =
          "本页 " +
          r.regions +
          " 段，其中已确认 " +
          r.confirmed_removed +
          " 段。将移除本页原图、笔迹样本和 " +
          r.records +
          " 条文字记录。" +
          (r.authors.length ? "涉及 " + r.authors.join("、") + "。" : "");
        $("deleteReport").textContent =
          "作者库 " +
          r.before +
          " → " +
          r.after +
          " 位，清理 " +
          r.removed +
          " 个身份。" +
          (state.pages.length === 1
            ? "删除后工程将为空。"
            : choice.value === "keep"
              ? "其他页的标注保持不变。"
              : (r.cold_start ? "没有可用的确认样本或参考，自动作者会重新编号。" : "") +
                "其他页新增或改标 " +
                r.changed +
                " 段，失效 " +
                r.retired_regions +
                " 个旧区域。分界变化可能影响正文关联。");
        apply.disabled = false;
      } catch (e) {
        $("deleteReport").textContent = e.message;
      } finally {
        choice.disabled = state.pages.length === 1;
      }
    });
  choice.onchange = preview;
  apply.onclick = () =>
    run(async () => {
      const index = state.pages.findIndex((x) => x.page_id === p.page_id);
      const { state: next } = await request(path, { preview: false, reroute: choice.value === "reroute" });
      dialog.close();
      const current = page?.page_id === p.page_id ? next.pages[index] || next.pages.at(-1) : page;
      mark(true);
      refresh({ state: next, page: current ? await request(pageURL(current.page_id)) : null, reset: true });
      toast("图片已删除，作者库已重建。Ctrl+Z 可撤销");
    });
  dialog.showModal();
  preview();
}
function options(select, authors) {
  select.replaceChildren(...authors.map((a) => new Option(a.name, a.author_id)));
}
function chooseColor(a) {
  if (busy || draft) return toast("请先完成当前操作");
  const dialog = $("colorDialog"),
    picker = $("colorPicker"),
    code = $("colorCode");
  const presets = $("colorPresets"),
    sample = $("colorSample");
  $("colorTitle").textContent = a.name + " 的标注颜色";
  presets.replaceChildren();
  function preview(value, typing = false) {
    const color = value.toLowerCase();
    const valid = /^#[0-9a-f]{6}$/.test(color);
    $("saveColor").disabled = !valid;
    if (!valid) {
      $("colorHint").textContent = "请输入 # 加六位十六进制颜色值";
      return;
    }
    if (!typing) code.value = color.toUpperCase();
    picker.value = color;
    sample.style.borderColor = color;
    sample.style.backgroundColor = color + "30";
    for (const item of presets.children) item.setAttribute("aria-pressed", item.dataset.color === color);
    const other = state.authors.find((b) => b.author_id !== a.author_id && b.color === color);
    const [r, g, b] = color
      .slice(1)
      .match(/../g)
      .map((x) => parseInt(x, 16));
    $("colorHint").textContent = other
      ? "与「" + other.name + "」同色，建议换一种"
      : 0.213 * r + 0.715 * g + 0.072 * b > 170
        ? "在白纸上可能偏浅，建议选择深一些的颜色"
        : "修改会应用到本工程所有页面";
  }
  for (const color of state.color_presets) {
    const swatch = button(presets, "", () => preview(color), color);
    swatch.dataset.color = color;
    swatch.setAttribute("aria-label", color);
    swatch.style.backgroundColor = color;
  }
  picker.oninput = () => preview(picker.value);
  code.oninput = () => preview(code.value, true);
  const apply = (color) => {
    dialog.close();
    mutate(
      "api/authors/color",
      { author_id: a.author_id, color },
      color ? "作者颜色已更新" : "已恢复自动配色",
    );
  };
  $("saveColor").onclick = () => apply(picker.value);
  $("autoColor").onclick = () => apply(null);
  preview(a.color);
  dialog.showModal();
}
function renderAuthors() {
  const done = page?.spans.filter((s) => s.confirmed).length || 0;
  $("confirmPage").disabled = !page?.spans.length;
  $("confirmPage").textContent = page && done === page.spans.length ? "取消整页确认" : "确认整页作者";
  $("openMemory").disabled = !page;
  $("memorySummary").textContent =
    "本页已确认 " +
    done +
    " / " +
    (page?.spans.length || 0) +
    "，全书 " +
    state.confirmed +
    " 段" +
    (state.short_samples ? "，过短未学习 " + state.short_samples + " 段" : "");
  $("authors").replaceChildren();
  for (const a of state.authors) {
    const row = node("div", "", $("authors"), "row");
    const color = button(row, "", () => chooseColor(a), "更改" + a.name + "的颜色");
    color.className = "authorSwatch";
    color.setAttribute("aria-label", color.title);
    color.style.backgroundColor = a.color;
    const edit = () =>
      rename(row, a.name, (name) =>
        mutate("api/authors/rename", { name, author_id: a.author_id }, "作者名称已更新"),
      );
    button(row, a.name, edit, a.name + "，点击重命名").className = "authorLabel";
    node("small", a.num_spans + " 段" + (a.confirmed ? " / 已核 " + a.confirmed : ""), row).title =
      a.num_prototypes + " 个原型，累计 " + a.proto_samples + " 个样本";
    button(row, "✎", edit, "重命名作者");
  }
  options($("source"), state.authors);
  options($("dest"), state.authors);
  $("dest").selectedIndex = 1;
  $("merge").disabled = state.authors.length < 2;
}
function renderLogs() {
  $("logs").replaceChildren();
  for (const e of [...state.feedback_log].reverse()) {
    const p = state.pages.find((p) => p.page_id === e.page_id);
    if (e.action === "delete_page") {
      node("p", "删除图片并重建作者库", $("logs"));
      continue;
    }
    if (e.action === "rebuild" || e.action === "confirm" || e.action === "unconfirm") {
      node(
        "p",
        e.action === "rebuild"
          ? "重建作者库"
          : p.display_name + "，" + (e.action === "confirm" ? "确认" : "取消确认") + e.count + " 段作者",
        $("logs"),
      );
      continue;
    }
    const what =
      { move: "移动分界线", split: "切分文字", merge: "合并相邻段" }[e.action] ||
      nameOf(e.old_author) + " → " + nameOf(e.new_author);
    node(
      "p",
      p ? p.display_name + " 第 " + (e.line_idx + 1) + " 行，" + what : "合并到 " + nameOf(e.target_id),
      $("logs"),
    );
  }
  if (!state.feedback_log.length) $("logs").textContent = "还没有标注操作";
}
function sizePaper() {
  if (!page) return;
  const w = Math.max(100, view.clientWidth - 2 * parseFloat(getComputedStyle(view).paddingLeft)) * zoom;
  $("paper").style.width = w + "px";
  $("paper").style.height = (w * page.image_height) / page.image_width + "px";
  $("zoom").textContent = Math.round(zoom * 100) + "%";
  draw();
}
new ResizeObserver(sizePaper).observe(view);
function scale(z) {
  const x = (view.scrollLeft + view.clientWidth / 2) / zoom,
    y = (view.scrollTop + view.clientHeight / 2) / zoom;
  zoom = Math.max(0.5, Math.min(5, z));
  sizePaper();
  view.scrollTo(x * zoom - view.clientWidth / 2, y * zoom - view.clientHeight / 2);
}
$("plus").onclick = () => scale(zoom * 1.25);
$("minus").onclick = () => scale(zoom / 1.25);
$("zoom").onclick = () => scale(1);
view.onwheel = (e) => {
  if (e.ctrlKey || e.metaKey) {
    e.preventDefault();
    scale(zoom * (e.deltaY > 0 ? 0.9 : 1.1));
  }
};
$("overlay").onclick = () => {
  canvas.hidden = !canvas.hidden;
  canvas.style.visibility = canvas.hidden ? "hidden" : "visible";
  $("overlay").textContent = canvas.hidden ? "显示标注" : "隐藏标注";
};
function shape(tag, attrs, parent = canvas) {
  const n = document.createElementNS(canvas.namespaceURI, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  parent.append(n);
  return n;
}
function pair(left) {
  return page.spans.find((s) => s.line_idx === left.line_idx && s.x_start === left.x_end);
}
function begin(left, right) {
  if (!right && left.x_end - left.x_start < 2) return toast("选区太短，无法继续切分");
  canvas.hidden = false;
  canvas.style.visibility = "visible";
  $("overlay").textContent = "隐藏标注";
  draft = { left, right, x: right ? left.x_end : Math.round((left.x_start + left.x_end) / 2) };
  selected = left;
  renderSelection();
  draw();
}
function renderSelection() {
  const box = $("selection");
  box.replaceChildren();
  $("hint").textContent = !page
    ? "请选择图片"
    : draft
      ? "拖动分界线或按左右键微调，Enter 确认，Esc 取消"
      : "点击文字框修改作者或切分，按住空格拖动画布，Ctrl + 滚轮缩放";
  if (!selected) return;
  const s = selected;
  node("h2", "第 " + (s.line_idx + 1) + " 行，" + s.author_name, box);
  if (!draft) {
    const label = node("label", "整行类型", box);
    const kind = node("select", "", label);
    kind.id = "regionKind";
    for (const [key, text] of Object.entries({
      body: "正文",
      signature: "署名",
      title: "标题",
      note: "批注",
      print: "背景印刷（排除）",
      bleed: "透墨（排除）",
      other: "其他噪声（排除）",
    }))
      kind.add(new Option(text, key));
    kind.value = s.region_type;
    kind.onchange = () =>
      mutate(pageURL(page.page_id) + "/region", { line: s.line_idx, kind: kind.value }, "已更新整行分类");
    if (s.excluded) {
      node("small", "该行不参与学习、识别和排版。恢复正文可重新使用。", box);
      return;
    }
  }
  const sampleInfo = {
    human: "已确认，使用 " + s.sample_windows + " 个窗口学习",
    automatic: "自动样本，使用 " + s.sample_windows + " 个窗口学习",
    held_out: "已优先采用确认或参考笔迹，此段不参与学习",
    short: "区域太短，没有完整窗口，仅保留标注",
  };
  node(
    "small",
    sampleInfo[s.sample_status] || (s.confirmed ? "已确认" : "未确认") + "，重建后可查看样本来源",
    box,
  );
  if (draft) {
    const { left, right } = draft;
    node("p", right ? "拖动分界线，调整两侧作者范围" : "拖动分界线，选择右段作者", box);
    if (!right) {
      const select = node("select", "", box);
      select.id = "target";
      options(
        select,
        state.authors.filter((a) => a.author_id !== s.author_id),
      );
      select.add(new Option("创建新作者", "new"));
    }
    button(box, "确认" + (right ? "调整" : "切分"), () => commit(right ? "move" : "split")).className =
      "primary";
    button(box, "取消", cancel);
    if (right) {
      node("p", "也可以仅合并这两段", box);
      const keep = node("select", "", box);
      keep.id = "keep";
      keep.add(new Option("保留左段 " + left.author_name, "left"));
      keep.add(new Option("保留右段 " + right.author_name, "right"));
      button(box, "合并这两段", () => commit("merge"));
    }
    return;
  }
  const select = node("select", "", box);
  options(select, state.authors);
  select.add(new Option("创建新作者", "new"));
  select.value = String(s.author_id);
  const label = node("label", "", box);
  const prop = node("input", "", label);
  prop.type = "checkbox";
  label.append("同步重算后续页");
  button(box, "更改作者", () => {
    if (!select.value || select.value === String(s.author_id)) return toast("请选择另一位作者");
    const create = select.value === "new";
    mutate(
      "api/feedback/reassign",
      {
        page_id: page.page_id,
        span_idx: s.span_idx,
        create_new: create,
        target_author_id: create ? null : Number(select.value),
        propagate_downstream: prop.checked,
      },
      "作者已更新",
    );
  }).className = "primary";
  button(box, s.confirmed ? "取消作者确认" : "确认作者", () =>
    mutate(
      pageURL(page.page_id) + "/confirm",
      { span_idx: s.span_idx, value: !s.confirmed },
      s.confirmed ? "已取消确认" : "作者已确认，记忆已更新",
    ),
  );
  button(box, "切分", () => begin(s, null));
  const prev = page.spans.find((p) => pair(p) === s),
    next = pair(s);
  if (prev) button(box, "调整左边界", () => begin(prev, s));
  if (next) button(box, "调整右边界", () => begin(s, next));
  button(box, "取消", cancel);
}
function cancel() {
  draft = selected = null;
  renderSelection();
  draw();
}
function commit(action) {
  const body = {
    span_idx: draft.left.span_idx,
    action,
    x: draft.x,
    keep: $("keep")?.value || "left",
    create_new: $("target")?.value === "new",
    target_author_id: $("target") && $("target").value !== "new" ? Number($("target").value) : null,
  };
  mutate(pageURL(page.page_id) + "/boundary", body, "已更新当前行，可按 Ctrl+Z 撤销");
}
let chosenLines = [],
  boxing = false;
function clearBox() {
  boxing = false;
  chosenLines = [];
  $("boxTool").textContent = "框选";
  canvas.style.cursor = "";
  $("localOption").disabled = true;
  $("localOption").textContent = "请先框选";
  if ($("scope").value === "selection") $("scope").value = "page";
}
$("boxTool").onclick = () => {
  if (!page || busy || draft || mode !== "annotation") return;
  if (boxing || chosenLines.length) {
    clearBox();
    draw();
    renderSelection();
    return;
  }
  if (canvas.hidden) $("overlay").click();
  boxing = true;
  $("boxTool").textContent = "取消框选";
  canvas.style.cursor = "crosshair";
  $("hint").textContent = "拖框覆盖文字段中心，重跑会处理整行";
};
canvas.addEventListener(
  "pointerdown",
  (e) => {
    if (!boxing || space || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    canvas.setPointerCapture(e.pointerId);
    const inverse = canvas.getScreenCTM().inverse(),
      point = (e) => new DOMPoint(e.clientX, e.clientY).matrixTransform(inverse);
    const start = point(e),
      rect = shape("rect", { fill: "#0284c733", stroke: "#0284c7", "stroke-width": 4 });
    canvas.onpointermove = (e) => {
      const end = point(e);
      for (const [k, v] of Object.entries({
        x: Math.min(start.x, end.x),
        y: Math.min(start.y, end.y),
        width: Math.abs(start.x - end.x),
        height: Math.abs(start.y - end.y),
      }))
        rect.setAttribute(k, v);
    };
    canvas.onpointerup = canvas.onpointercancel = (e) => {
      canvas.onpointermove(e);
      const b = rect.getBBox();
      rect.remove();
      canvas.onpointermove = canvas.onpointerup = canvas.onpointercancel = null;
      clearBox();
      renderSelection();
      if (e.type === "pointercancel") return;
      chosenLines = [
        ...new Set(
          page.spans
            .filter((s) => {
              const [x, y, r, t] = s.bbox;
              return (
                !s.excluded &&
                (x + r) / 2 >= b.x &&
                (x + r) / 2 <= b.x + b.width &&
                (y + t) / 2 >= b.y &&
                (y + t) / 2 <= b.y + b.height
              );
            })
            .map((s) => s.line_idx),
        ),
      ];
      if (!chosenLines.length) return toast("未选中文字，请覆盖文字段中心");
      $("localOption").disabled = false;
      $("localOption").textContent = "框选的 " + chosenLines.length + " 行";
      $("scope").value = "selection";
      $("settings").open = true;
      $("boxTool").textContent = "清除框选";
      $("right").classList.add("open");
      $("right").classList.remove("closed");
      $("scope").scrollIntoView({ block: "nearest" });
      draw();
    };
  },
  true,
);
function draw() {
  canvas.replaceChildren();
  if (!page) return;
  canvas.setAttribute("viewBox", [0, 0, page.image_width, page.image_height].join(" "));
  const polygons = new Map();
  for (const s of page.spans) {
    const poly = shape("polygon", {
      points: s.polygon.join(" "),
      fill: s.excluded ? "#64748b" : s.color,
      stroke: s.excluded ? "#64748b" : s.color,
      "stroke-dasharray": s.excluded ? "6 4" : "none",
      class: s === selected ? "selected" : s.confirmed ? "verified" : "",
    });
    if (chosenLines.includes(s.line_idx)) poly.style.strokeWidth = "5px";
    polygons.set(s, poly);
    shape("title", {}, poly).textContent = s.author_name + "，第 " + (s.line_idx + 1) + " 行";
    poly.onclick = () => {
      if (mode === "proof") {
        const row = proof.rows.find((r) => r.page_id === page.page_id && r.span_idx === s.span_idx);
        if (row) focusSource(row.id, true);
        return;
      }
      if (!draft) {
        selected = s;
        renderSelection();
        draw();
        $("right").classList.add("open");
        $("right").classList.remove("closed");
        $("right").scrollTop = 0;
      }
    };
  }
  if (!draft) return;
  const { left, right } = draft,
    end = right || left;
  const [a, , , d] = left.polygon,
    [, b, c] = end.polygon;
  const min = left.x_start,
    max = end.x_end;
  const mix = (u, v, t) => u.map((n, i) => n + t * (v[i] - n));
  const unit = page.image_width / Math.max(1, $("paper").clientWidth);
  const handle = shape("g", { class: "handle" });
  const bar = shape("line", { stroke: "#07372f", "stroke-width": 3 * unit }, handle);
  const hit = shape("line", { stroke: "transparent", "stroke-width": 24 * unit }, handle);
  const dot = shape(
    "circle",
    { r: 8 * unit, fill: "#126759", stroke: "white", "stroke-width": 2 * unit },
    handle,
  );
  function preview() {
    const t = (draft.x - min) / (max - min),
      u = mix(a, b, t),
      v = mix(d, c, t);
    for (const line of [bar, hit])
      for (const [k, val] of Object.entries({ x1: u[0], y1: u[1], x2: v[0], y2: v[1] }))
        line.setAttribute(k, val);
    const mid = mix(u, v, 0.5);
    dot.setAttribute("cx", mid[0]);
    dot.setAttribute("cy", mid[1]);
    if (right) {
      polygons.get(left).setAttribute("points", [a, u, v, d].join(" "));
      polygons.get(right).setAttribute("points", [u, b, c, v].join(" "));
    }
  }
  preview();
  handle.onpointerdown = (e) => {
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
  };
  handle.onpointermove = (e) => {
    if (!handle.hasPointerCapture(e.pointerId)) return;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(canvas.getScreenCTM().inverse());
    const [x, y] = mix(a, d, 0.5),
      [bx, by] = mix(b, c, 0.5),
      dx = bx - x,
      dy = by - y;
    const t = ((p.x - x) * dx + (p.y - y) * dy) / (dx * dx + dy * dy);
    draft.x = Math.max(min + 1, Math.min(max - 1, Math.round(min + t * (max - min))));
    preview();
  };
}
function readStrategy($ = document.getElementById.bind(document)) {
  return {
    routing_mode: $("mode").value,
    cross_penalty: Number($("cross").value),
    novelty_threshold: Number($("threshold").value),
    switch_penalty: Number($("penalty").value),
    min_segment_len: Number($("minimum").value),
    matcher: $("matcher").value,
    policy: $("policy").value,
    neighbors: Number($("neighbors").value),
    trim_keep_ratio: Number($("trim").value),
  };
}
const labControl = (id) => $("experiment-" + id);
const fields = $("strategyFields");
for (const child of fields.children) $("labStrategy").append(child.cloneNode(true));
for (const el of $("labStrategy").querySelectorAll("[id]")) el.id = "experiment-" + el.id;

function bindStrategy(root, $) {
  $("preset").onchange = () => {
    const values = {
      book: ["segment", 2.2, 0.52, 4],
      mixed: ["line", 0.5, 0.55, 2],
      sign: ["whole", 2.2, 0.6, 1],
      similar: ["topo", 1, 0.65, 3],
    }[$("preset").value];
    if (!values) return;
    ["mode", "penalty", "threshold", "minimum", "trim", "cross"].forEach((id, i) => {
      const el = $(id);
      el.value = [...values, 0.7, 1.1][i];
      el.oninput?.();
    });
    $("mode").onchange();
  };
  root.addEventListener("input", (e) => {
    if (e.target === $("mode") || e.target.matches("input[type=range]")) $("preset").value = "";
  });
  $("matcher").onchange = () => {
    $("kRow").hidden = !["knn", "weighted"].includes($("matcher").value);
  };
  for (const el of root.querySelectorAll("input[type=range]")) {
    el.oninput = () => (el.previousElementSibling.value = el.value);
  }
  const compareAll = () => root.id === "labStrategy" && document.getElementById("compare").checked;
  $("mode").onchange = () => {
    $("mode").closest("label").hidden = compareAll();
    root
      .querySelectorAll(".segment")
      .forEach((el) => (el.hidden = !compareAll() && ["token", "whole"].includes($("mode").value)));
    $("trimRow").hidden = !compareAll() && $("mode").value === "token";
    $("crossRow").hidden = !compareAll() && $("mode").value !== "topo";
  };
  $("mode").onchange();
}

bindStrategy(fields, $);
bindStrategy($("labStrategy"), labControl);
$("compare").onchange = () => {
  labControl("mode").onchange();
  $("compareHint").textContent = $("compare").checked
    ? "将依次运行全局、行级、整行、拓扑和逐窗识别。下方显示所有参数，各方式只使用适用的参数。"
    : "默认只跑下方选中的识别方式。勾选后依次运行五种方式。";
};
function writeStrategy(root, $, params) {
  $("preset").value = "";
  $("trim").value = params.trim_keep_ratio ?? 0.7;
  $("matcher").value = params.matcher ?? "multi";
  $("policy").value = params.policy ?? "open";
  $("neighbors").value = params.neighbors ?? 3;
  $("matcher").onchange();
  $("mode").value = params.routing_mode;
  $("cross").value = params.cross_penalty ?? 1.1;
  $("penalty").value = params.switch_penalty;
  $("minimum").value = params.min_segment_len;
  $("threshold").value = params.novelty_threshold;

  for (const el of root.querySelectorAll("input[type=range]")) el.oninput();
  $("mode").onchange();
}
function settings(defaults = false) {
  clearBox();
  const params = {
    routing_mode: state.routing_mode,
    ...state.params,
    ...(defaults ? {} : page?.routing_params),
  };
  writeStrategy(fields, $, params);
  $("reroute").disabled = !page;
  if (!defaults) {
    $("scope").value = "page";
    $("preserve").checked = true;
  }
}
const help = $("help");
for (const el of document.querySelectorAll(".info")) {
  el.setAttribute("aria-label", "查看" + el.parentElement.firstChild.textContent + "说明");
  el.setAttribute("aria-describedby", "help");
  el.onmouseenter =
    el.onfocus =
    el.onclick =
      () => {
        const dialog = el.closest("dialog");
        (dialog || document.body).append(help);
        help.textContent = el.dataset.help;
        help.hidden = false;
        const r = el.getBoundingClientRect();
        const rail = dialog || el.closest("#lab") ? 0 : $("right").getBoundingClientRect().left;
        help.style.left =
          (rail > help.offsetWidth + 16
            ? rail - help.offsetWidth - 8
            : Math.max(8, Math.min(innerWidth - help.offsetWidth - 8, r.left - 100))) + "px";
        help.style.top =
          (r.bottom + help.offsetHeight + 12 > innerHeight ? r.top - help.offsetHeight - 8 : r.bottom + 8) +
          "px";
      };
  el.onmouseleave = el.onblur = () => (help.hidden = true);
}
document.addEventListener("scroll", () => (help.hidden = true), true);
$("merge").onclick = () => {
  const source_id = Number($("source").value),
    target_id = Number($("dest").value);
  if (source_id === target_id) return toast("请选择两位不同作者");
  if (confirm("将所有图片中的「" + nameOf(source_id) + "」合并到「" + nameOf(target_id) + "」？"))
    mutate("api/feedback/merge", { source_id, target_id }, "已合并作者");
};
$("confirmPage").onclick = () => {
  if (!page || draft) return;
  const value = !page.spans.every((s) => s.confirmed);
  if (
    !confirm(
      value
        ? "确认本页所有作者归属正确？重跑时将锁定这些行，可撤销。"
        : "取消本页所有作者确认？已编辑的分界线仍保留。",
    )
  )
    return;
  mutate(pageURL(page.page_id) + "/confirm", { value }, value ? "整页作者已确认" : "已取消整页确认");
};
function previewMemory() {
  return run(async () => {
    $("applyMemory").disabled = true;
    $("predictAgain").disabled = true;
    $("memoryReport").textContent = "正在计算…";
    try {
      const { report: r } = await request("api/memory/rebuild", {
        preview: true,
        reroute: $("predictAgain").checked,
      });
      $("memoryReport").textContent =
        "作者 " +
        r.before +
        " → " +
        r.after +
        " 位，移除 " +
        r.removed +
        " 位。已确认 " +
        r.confirmed +
        " 段，过短未学习 " +
        r.short +
        " 段。新增或改标 " +
        r.changed +
        " 段，失效旧区域 " +
        r.retired_regions +
        " 个。";
      $("applyMemory").disabled = false;
    } catch (e) {
      $("memoryReport").textContent = e.message;
    } finally {
      $("predictAgain").disabled = false;
    }
  });
}
$("openMemory").onclick = () => {
  if (busy || draft) return;
  $("predictAgain").checked = false;
  $("memoryDialog").showModal();
  previewMemory();
};
$("predictAgain").onchange = previewMemory;
$("applyMemory").onclick = () => {
  $("memoryDialog").close();
  mutate(
    "api/memory/rebuild",
    { preview: false, reroute: $("predictAgain").checked },
    "作者库已重建，可撤销",
  );
};
$("defaults").onclick = () => settings(true);
$("reroute").onclick = () => {
  if (!page || busy) return;
  if (draft) return toast("请先确认或取消正在调整的分界线");
  const scope = $("scope").value;
  const preserve = $("preserve").checked;
  if (
    scope === "selection" &&
    preserve &&
    chosenLines.every((line) => page.spans.some((s) => s.line_idx === line && s.confirmed))
  )
    return toast("框选行都已确认。如需覆盖，请取消保留人工标注");
  const index = state.pages.findIndex((p) => p.page_id === page.page_id);
  const count = { selection: 1, page: 1, following: state.pages.length - index, all: state.pages.length }[
    scope
  ];
  if (
    (!preserve || count > 1) &&
    !confirm(
      scope === "selection"
        ? "将清除框选的 " + chosenLines.length + " 行的人工改标和分界，可撤销。继续吗？"
        : "将重新识别 " +
            count +
            " 张图片。" +
            (preserve ? "已人工编辑的行保持不变。" : "这些图片的人工改标和分界将被清除。") +
            "可按 Ctrl+Z 撤销，继续吗？",
    )
  )
    return;
  mutate(
    pageURL(page.page_id) + "/reroute",
    {
      scope,
      lines: scope === "selection" ? chosenLines : undefined,
      preserve,
      ...readStrategy(),
    },
    scope === "selection" ? "已重跑框选行，可撤销" : "已重新识别 " + count + " 张图片，可按 Ctrl+Z 撤销",
  );
};
$("undo").onclick = () =>
  run(async () => {
    await flushEdits();
    const data = await request("api/feedback/undo", {});
    const pid =
      data.state.pages.find((p) => p.page_id === page?.page_id)?.page_id ?? data.state.pages.at(-1)?.page_id;
    refresh({ state: data.state, page: pid ? await request(pageURL(pid)) : null });
    if (mode !== "annotation") await setMode(mode);
    toast("已撤销");
  });
const add = $("add");
add.onclick = () => $("upload").click();
function importImages(files) {
  if (mode !== "annotation") return toast("请在作者标注模式下导入图片");
  if (!files.length) return;
  if (busy) return toast("正在处理其他操作，请稍后再导入");
  const images = Array.from(files).filter(
    (file) =>
      file.type.startsWith("image/") || (!file.type && /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name)),
  );
  if (!images.length) return toast("请选择图片文件");
  run(async () => {
    let imported = 0;
    const failed = [];
    for (const [index, file] of images.entries()) {
      toast("正在导入 " + (index + 1) + "/" + images.length + " " + file.name);
      const form = new FormData();
      form.append("file", file);
      try {
        const data = await request("api/upload", form);
        refresh({ ...data, reset: true });
        imported++;
      } catch (error) {
        failed.push(file.name + "：" + error.message);
      }
    }
    const skipped = files.length - images.length;
    toast(
      [
        "已导入 " + imported + " 张图片",
        skipped && "跳过 " + skipped + " 个非图片文件",
        failed.length && failed.length + " 张失败（" + failed[0] + "）",
      ]
        .filter(Boolean)
        .join("，"),
    );
  });
}
$("upload").onchange = (e) => {
  const files = Array.from(e.target.files);
  e.target.value = "";
  importImages(files);
};
// Keep a missed drop from navigating away from the current annotation session.
for (const type of ["dragover", "drop"]) {
  document.addEventListener(type, (e) => {
    if (!e.dataTransfer.types.includes("Files") || e.target.matches('input[type="file"]')) return;
    e.preventDefault();
    const inside = add.contains(e.target);
    add.classList.toggle("dragging", inside && type === "dragover" && !busy);
    if (type === "dragover") e.dataTransfer.dropEffect = inside && !busy ? "copy" : "none";
    else if (inside) importImages(Array.from(e.dataTransfer.files));
  });
}
add.ondragleave = () => add.classList.remove("dragging");
$("open").onclick = () => $("zip").click();
$("zip").onchange = (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  run(async () => {
    toast("正在导入工程…");
    await beginEditor(null, "api/project/load", body);
    toast("已导入。点击保存到云端后才会公开。");
  });
};
$("new").onclick = () => $("create").showModal();
$("form").onsubmit = (e) => {
  e.preventDefault();
  const data = new FormData(e.target);
  for (const key of ["files", "reference_zip"]) if (!data.get(key).name) data.delete(key);
  if (!data.get("project_name").trim()) return;
  $("create").close();
  run(async () => {
    toast("正在创建工程…");
    await beginEditor(null, "api/project/new", data);
    mark(true);
    await publish(state.project_name);
    $("form").reset();
  });
};
$("local").onclick = () =>
  run(async () => {
    $("downloads").close();
    await flushEdits();
    const a = document.createElement("a");
    a.href = editorURL("api/project/export");
    a.download = state.project_name + ".topo.zip";
    a.click();
  });
$("export").onclick = () => $("downloads").showModal();
$("json").onclick = () => {
  $("downloads").close();
  location.href = editorURL("api/export/mllm?ocr=" + Number($("ocr").checked));
};
$("gt").onclick = () => {
  $("downloads").close();
  run(async () => {
    const result = await request("api/export/ground_truth", {});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
    a.download = state.project_name + "-ground_truth.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  });
};
document.querySelectorAll("[data-close]").forEach((el) => (el.onclick = () => el.closest("dialog").close()));
for (const id of ["Left", "Right"]) {
  $("toggle" + id).onclick = () => {
    const el = $(id.toLowerCase());
    if (matchMedia("(max-width:950px)").matches) {
      $(id === "Left" ? "right" : "left").classList.remove("open");
      el.classList.toggle("open");
    } else el.classList.toggle("closed");
  };
}
document.addEventListener("pointerdown", (e) => {
  if (!e.target.closest("aside,#toggleLeft,#toggleRight"))
    document.querySelectorAll("aside.open").forEach((el) => el.classList.remove("open"));
});
let space = false,
  pan;
view.addEventListener(
  "pointerdown",
  (e) => {
    if (!space) return;
    e.preventDefault();
    e.stopPropagation();
    view.setPointerCapture(e.pointerId);
    pan = { x: e.clientX + view.scrollLeft, y: e.clientY + view.scrollTop };
  },
  true,
);
view.onpointermove = (e) => {
  if (pan) view.scrollTo(pan.x - e.clientX, pan.y - e.clientY);
};
view.onlostpointercapture = () => (pan = null);
window.onblur = () => {
  pan = null;
  space = false;
};
document.onkeyup = (e) => {
  if (e.code === "Space") space = false;
};
document.onkeydown = (e) => {
  if (e.key === "Escape") {
    help.hidden = true;
    if (draft && e.target.matches("select")) cancel();
  }
  if (
    mode === "proof" &&
    (e.ctrlKey || e.metaKey) &&
    e.key.toLowerCase() === "s" &&
    !document.querySelector("dialog[open]")
  ) {
    e.preventDefault();
    $("save").click();
    return;
  }
  if (e.target.matches("input,select,textarea") || document.querySelector("dialog[open]")) return;
  if (!workspace || !state) return;
  if (mode === "lab") {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      $("save").click();
    }
    return;
  }
  const key = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && ["z", "s"].includes(key)) {
    e.preventDefault();
    $(key === "z" ? "undo" : "save").click();
    return;
  }
  if (!page || mode === "preview") return;
  if (e.code === "Space" && !e.target.matches("button,summary")) {
    space = true;
    e.preventDefault();
  }
  if (key === "escape") cancel();
  const i = state.pages.findIndex((p) => p.page_id === page.page_id);
  if (key === "f2") {
    e.preventDefault();
    $("left").classList.remove("closed");
    $("left").classList.add("open");
    renamePage(state.pages[i], $("pages").children[i]);
  }
  if (key === "enter" && draft) {
    e.preventDefault();
    commit(draft.right ? "move" : "split");
  }
  if (["arrowleft", "arrowright"].includes(key)) {
    e.preventDefault();
    const step = key === "arrowleft" ? -1 : 1;
    if (draft) {
      draft.x = Math.max(
        draft.left.x_start + 1,
        Math.min((draft.right || draft.left).x_end - 1, draft.x + step),
      );
      draw();
    } else if (state.pages[i + step]) selectPage(state.pages[i + step]);
  }
};
window.onbeforeunload = (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = true;
  }
};

// A nickname is a label for other visitors, never a credential.
let nickname = localStorage.getItem("topo-name") || "访客 " + Math.floor(1000 + Math.random() * 9000);
function setNickname(name) {
  nickname = name;
  localStorage.setItem("topo-name", name);
  $("nickname").textContent = name + "  ✎";
}
setNickname(nickname);
$("nickname").onclick = () => {
  $("visitorName").value = nickname;
  $("identity").showModal();
  $("visitorName").select();
};
$("identityForm").onsubmit = (e) => {
  e.preventDefault();
  const value = $("visitorName").value.trim();
  if (!value) return;
  setNickname(value);
  $("identity").close();
  heartbeat();
};
function visitorsText(list, self) {
  const names = list.map((v) => {
    const duplicate = list.some((o) => o.id !== v.id && o.name === v.name);
    return (
      v.name +
      (duplicate ? " #" + v.id.slice(0, 4) : "") +
      (v.id === self ? "（我）" : "") +
      (v.editing ? " 正在修改" : "")
    );
  });
  return names.join("、");
}
let pulse = 0;
async function heartbeat() {
  if (!projectId || !workspace) return;
  const ticket = ++pulse;
  try {
    const data = await request("api/presence", { nickname, editing: dirty });
    if (ticket !== pulse || !projectId) return;
    const bar = $("presence");
    bar.hidden = false;
    bar.classList.toggle("shared", data.visitors.length > 1);
    bar.textContent =
      data.visitors.length +
      " 人在线　" +
      visitorsText(data.visitors, data.self) +
      (data.visitors.length > 1 ? "　多人正在访问，请协调修改范围。" : "");
  } catch (err) {
    if (ticket === pulse && projectId) {
      $("presence").hidden = false;
      $("presence").textContent = "在线状态不可用，" + err.message;
    }
  }
}
function showEditor(on) {
  $("library").hidden = on;
  $("modes").hidden = !on;
  resetManuscript();
  document.querySelector("main").hidden = !on;
  for (const id of ["editorTools", "homeLink", "project"]) $(id).hidden = !on;
  $("presence").hidden = true;
  $("status").textContent = "";
}
async function release() {
  const key = workspace;
  workspace = "";
  projectId = null;
  revision = 0;
  dirty = false;
  pulse++;
  if (key) await fetch("api/workspaces/close?workspace=" + key, { method: "POST" }).catch(() => {});
}
async function beginEditor(id, path, body) {
  const data = await request("api/workspaces", { project_id: id });
  runs = [];
  currentRun = null;
  labPage = null;
  runNumber = 0;
  labInitialized = false;
  workspace = data.workspace;
  projectId = data.id;
  revision = data.revision;
  try {
    const initial = path ? await request(path, body) : data;
    showEditor(true);
    refresh({ ...initial, reset: true }, false);
    mark(false);
  } catch (err) {
    await release();
    showEditor(false);
    throw err;
  }
}
$("homeLink").onclick = () => {
  if (dirty && !confirm("还有未保存的修改，返回列表会丢失这些修改。确定返回吗？")) return;
  run(async () => {
    await release();
    showEditor(false);
    page = state = selected = draft = neighbor = null;
    $("scan").removeAttribute("src");
    canvas.replaceChildren();
    await loadProjects();
  });
};
async function publish(name, copy = false) {
  await flushEdits();
  const saved = await request("api/projects/save", { name, as_copy: copy });
  projectId = saved.id;
  revision = saved.revision;
  state.project_name = saved.name;
  $("project").textContent = saved.name;
  mark(false);
  toast("已保存到公开工程库，版本 " + revision);
}
function askPublish(copy) {
  $("cloudName").value = state.project_name + (copy ? " 副本" : "");
  $("publish").showModal();
}
$("publishForm").onsubmit = (e) => {
  e.preventDefault();
  const name = $("cloudName").value.trim();
  if (!name) return;
  $("publish").close();
  run(() => publish(name, !!projectId));
};
$("save").onclick = () => {
  if (!workspace || busy) return;
  if (draft) return toast("请先确认或取消分界线调整");
  if (!projectId) return askPublish(false);
  run(() => publish(state.project_name));
};
$("copy").onclick = () => {
  $("downloads").close();
  askPublish(true);
};
function renderProjects() {
  const key = $("search").value.trim().toLocaleLowerCase();
  const matches = projects.filter((item) => item.name.toLocaleLowerCase().includes(key));
  if ($("sort").value === "name") matches.sort((a, b) => a.name.localeCompare(b.name, "zh-CN"));
  $("projectCount").textContent = (key ? "搜索结果 " : "全部工程 ") + matches.length;
  const list = $("projects");
  list.replaceChildren();
  if (!matches.length) {
    const empty = node("div", "", list, "noProjects");
    node("h2", key ? "没有匹配的工程" : "从第一份手稿开始", empty);
    node("p", key ? "换个名称试试。" : "新建工程并添加扫描图片，或导入已有的 .topo.zip 文件。", empty);
    return;
  }
  const titles = node("div", "", list, "projectRow headings");
  for (const text of ["工程名称", "标注概况", "正在访问", "更新时间", "操作"]) node("span", text, titles);
  for (const item of matches) {
    const row = node("div", "", list, "projectRow");
    const open = () =>
      run(async () => {
        toast("正在打开工程…");
        await beginEditor(item.id);
        $("toast").hidden = true;
      });
    const heading = button(row, "", open, "打开 " + item.name);
    heading.className = "projectTitle";
    const book = node("span", item.name.slice(0, 1), heading, "book");
    book.setAttribute("aria-hidden", "true");
    const title = node("span", "", heading);
    node("b", item.name, title);
    node("small", "版本 " + item.revision + "　" + (item.size / 1048576).toFixed(1) + " MB", title);
    const summary = node("div", item.pages + " 张图片", row);
    node("small", item.authors + " 位作者，" + item.spans + " 段标注", summary);
    const visitors = node("div", "", row, "visitors");
    visitors.dataset.pid = item.id;
    node(
      "time",
      new Date(item.updated * 1000).toLocaleString("zh-CN", {
        month: "2-digit",
        day: "2-digit",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      }),
      row,
    );
    const actions = node("div", "", row, "actions");
    button(actions, "打开", open);
    button(actions, "校对", () =>
      run(async () => {
        await beginEditor(item.id);
        await setMode("proof");
      }),
    );
    button(actions, "预览", () =>
      run(async () => {
        await beginEditor(item.id);
        await setMode("preview");
      }),
    );
    button(actions, "下载", () => {
      const versions = $("versions");
      versions.replaceChildren();
      $("versionName").textContent = item.name;
      for (let i = item.revision; i > Math.max(0, item.revision - 5); i--) {
        const link = node(
          "a",
          "版本 " + i + (i === item.revision ? "（最新）" : "") + "　下载工程",
          versions,
        );
        link.href = "api/projects/" + item.id + "/download?revision=" + i;
        link.download = item.name + "-v" + i + ".topo.zip";
      }
      $("history").showModal();
    });
  }
  renderVisitors();
}
function renderVisitors() {
  const visitors = new Map(projects.map((p) => [p.id, p.visitors]));
  for (const cell of document.querySelectorAll(".visitors")) {
    const list = visitors.get(cell.dataset.pid) || [];
    cell.classList.toggle("online", list.length > 0);
    cell.textContent = list.length ? visitorsText(list) : "暂无访客";
  }
}
$("search").oninput = $("sort").onchange = renderProjects;
async function loadProjects() {
  try {
    const result = await request("api/projects");
    if (workspace) return;
    const changed =
      result.length !== projects.length ||
      result.some((item, i) => item.id !== projects[i]?.id || item.revision !== projects[i]?.revision);
    projects = result;
    if (changed || !projects.length || !$("projects").childNodes.length) renderProjects();
    else renderVisitors();
  } catch (err) {
    toast("工程列表加载失败，" + err.message);
  }
}
window.addEventListener("pagehide", (e) => {
  if (!workspace) return;
  navigator.sendBeacon(editorURL(e.persisted ? "api/leave" : "api/workspaces/close"));
});
window.addEventListener("pageshow", (e) => {
  if (e.persisted) heartbeat();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) workspace ? heartbeat() : loadProjects();
});
setInterval(() => (workspace ? heartbeat() : loadProjects()), 10000);
loadProjects();

// OCR records belong to the original author spans. Publishing flattens them into paragraphs.
let mode = "annotation",
  proof = null,
  edits = {},
  metaDirty = false,
  focusKey = null;
const main = document.querySelector("main");
const breaks = {
  join: "接上文",
  paragraph: "新段落",
  scene: "场景分隔",
  chapter: "新章节",
  skip: "忽略此框",
};
function displayMode(next) {
  clearBox();
  $("boxTool").hidden = next !== "annotation";
  mode = next;
  main.hidden = mode === "lab";
  $("lab").hidden = mode !== "lab";
  $("bamboo").hidden = mode === "lab";
  $("labOpen").classList.toggle("active", mode === "lab");
  $("undo").hidden = mode === "lab";
  if (mode !== "lab") ++countVersion;
  main.classList.toggle("proof", mode === "proof");
  main.classList.toggle("preview", mode === "preview");
  $("proofPanel").hidden = mode !== "proof";
  $("reading").hidden = mode !== "preview";
  for (const tab of ["proof", "annotation", "preview"])
    $(tab + "Tab").classList.toggle("active", tab === mode);
}
function resetManuscript() {
  proof = null;
  edits = {};
  metaDirty = false;
  focusKey = null;
  displayMode("annotation");
  $("novel").replaceChildren();
  $("proofRows").replaceChildren();
  canvas.hidden = false;
  canvas.style.visibility = "visible";
  $("overlay").textContent = "隐藏标注";
}
function receiveProof(result) {
  proof = result;
  edits = {};
  metaDirty = false;
  $("bookTitle").value = proof.book.title;
  $("bookSlug").value = proof.book.id;
  $("undo").disabled = !proof.can_undo;
}
async function flushEdits() {
  if (!proof || (!Object.keys(edits).length && !metaDirty)) return;
  const book_id = $("bookSlug").value.trim(),
    title = $("bookTitle").value.trim();
  if (!/^[a-z0-9_-]{1,80}$/.test(book_id) || !title) throw Error("请检查书名和书库 ID");
  const result = await request("api/manuscript", { book_id, title, edits });
  receiveProof(result);
  if (mode === "proof") renderProof();
}
async function setMode(next) {
  if (draft) throw Error("请先完成分界线调整");
  await flushEdits();
  if (next === "proof" || next === "preview") receiveProof(await request("api/manuscript"));
  selected = null;
  focusKey = null;
  displayMode(next);
  renderSelection();
  sizePaper();
  if (next === "proof") renderProof();
  if (next === "preview") renderNovel();
}
for (const tab of ["proof", "annotation", "preview"]) $(tab + "Tab").onclick = () => run(() => setMode(tab));
for (const id of ["bookTitle", "bookSlug"])
  $(id).oninput = () => {
    metaDirty = true;
    mark(true);
  };
function proofStatus() {
  const done = proof.rows.filter((r) => r.edit.reviewed).length;
  const missing = proof.rows.filter((r) => !r.engine).length;
  const pending = proof.rows.filter((r) => r.edit.note && !r.edit.reviewed).length;
  $("proofCount").textContent =
    "已核 " + done + " / " + proof.rows.length + (missing ? "，待识别 " + missing : "");
  $("findNote").textContent = pending ? "待核备注 " + pending + " ›" : "下一条未核 ›";
  $("findNote").disabled = done === proof.rows.length;
}
function focusSource(id, scroll) {
  const row = proof.rows.find((r) => r.id === id);
  if (!row) return;
  if (page.page_id !== row.page_id) {
    selectPage(
      state.pages.find((p) => p.page_id === row.page_id),
      id,
    );
    return;
  }
  focusKey = id;
  const target = $("source-" + id);
  $("proofRows").querySelector(".highlight")?.classList.remove("highlight");
  target.classList.add("highlight");
  if (scroll) target.scrollIntoView({ block: "center" });
  selected = page.spans.find((s) => s.span_idx === row.span_idx);
  draw();
  const poly = canvas.querySelector(".selected");
  if (poly) {
    const r = poly.getBoundingClientRect(),
      v = view.getBoundingClientRect();
    view.scrollBy({
      top: r.top + r.height / 2 - v.top - v.height / 2,
      left: r.left + r.width / 2 - v.left - v.width / 2,
      behavior: "instant",
    });
  }
}
$("findNote").onclick = () => {
  const index = proof.rows.findIndex((r) => r.id === focusKey);
  const after = proof.rows.slice(index + 1).concat(proof.rows.slice(0, index + 1));
  const next = after.find((r) => r.edit.note && !r.edit.reviewed) || after.find((r) => !r.edit.reviewed);
  if (next) focusSource(next.id, true);
};
function renderProof() {
  const list = $("proofRows"),
    scroll = list.scrollTop;
  list.replaceChildren();
  proofStatus();
  $("hint").textContent = "点击原稿中的文字框定位校对内容。左右键切页，Ctrl+S 保存工程。";
  const rows = proof.rows.filter((r) => r.page_id === page?.page_id);
  if (!rows.length) node("p", "当前页没有可校对的文字区域。", list);
  for (const row of rows) {
    const box = node("div", "", list, "proofRow");
    box.id = "source-" + row.id;
    box.onfocusin = () => {
      if (focusKey !== row.id) focusSource(row.id, false);
    };
    box.onclick = () => {
      if (focusKey !== row.id) focusSource(row.id, false);
    };
    const head = node("div", "", box, "row");
    node("span", "", head, "dot").style.background = row.color;
    node("b", "第 " + (row.line_idx + 1) + " 行　" + row.author_name, head);
    node("i", "", head);
    const how = node("select", "", head);
    how.setAttribute("aria-label", "段落连接方式");
    how.add(new Option("自动（" + breaks[row.automatic] + "）", ""));
    for (const [value, text] of Object.entries(breaks)) how.add(new Option(text, value));
    how.value = row.edit.before || "";
    const chapter = node("input", "", box);
    chapter.placeholder = "章节名";
    chapter.maxLength = 200;
    chapter.value = row.edit.chapter || "";
    const text = node("textarea", "", box);
    text.rows = 2;
    text.value = row.text;
    text.placeholder = "可直接录入或运行 OCR";
    text.maxLength = 20000;
    text.setAttribute("aria-label", "第 " + (row.line_idx + 1) + " 行正文");
    const raw = node("details", "", box);
    node(
      "summary",
      row.engine
        ? "OCR 原文　" + Math.round(row.ocr_confidence * 100) + "%　" + (row.raw || "未识别出文字")
        : "尚未识别",
      raw,
    );
    node("p", row.raw || "空", raw);
    const reset = button(raw, "恢复机器原文", () => {
      text.value = row.raw;
      saveEdit(false);
    });
    reset.disabled = !row.engine;
    const controls = node("div", "", box, "row");
    const label = node("label", "", controls);
    const review = node("input", "", label);
    review.type = "checkbox";
    review.checked = !!row.edit.reviewed;
    label.append("已核对");
    const note = node("input", "", controls);
    note.placeholder = "待核备注";
    note.value = row.edit.note || "";
    note.maxLength = 500;
    note.title = note.value;
    const message = node("small", "", box, "note");
    function update() {
      chapter.hidden = how.value !== "chapter";
      box.classList.toggle("ignored", how.value === "skip");
      message.textContent = note.value;
      message.hidden = !note.value || review.checked;
      box.classList.toggle("flagged", !message.hidden);
    }
    function saveEdit(includeText = true) {
      const edit = {
        before: how.value || null,
        reviewed: review.checked,
        note: note.value,
        chapter: chapter.value,
      };
      if (includeText && (text.value !== row.raw || Object.hasOwn(row.edit, "text"))) edit.text = text.value;
      row.edit = edits[row.id] = edit;
      row.text = text.value;
      update();
      proofStatus();
      $("undo").disabled = false;
      if (!dirty) mark(true);
    }
    text.oninput =
      chapter.oninput =
      note.oninput =
      how.onchange =
        () => {
          review.checked = false;
          saveEdit();
        };
    review.onchange = () => saveEdit();
    text.onkeydown = (e) => {
      if (
        e.key === "Backspace" &&
        text.selectionStart === 0 &&
        text.selectionEnd === 0 &&
        how.value !== "join"
      ) {
        e.preventDefault();
        how.value = "join";
        how.onchange();
      }
    };
    update();
  }
  list.scrollTop = focusKey ? scroll : 0;
  if (focusKey) $("source-" + focusKey)?.classList.add("highlight");
}
$("recognize").onclick = () =>
  run(async () => {
    if (!page) throw Error("请先导入图片");
    const scope = $("ocrScope").value;
    if (scope === "again" && !confirm("重新识别本页将更新机器原文，已手动修改的文字会保留。继续吗？")) return;
    await flushEdits();
    $("recognize").textContent = "正在识别…";
    $("recognize").disabled = true;
    try {
      const data = await request("api/manuscript/ocr", {
        page_id: scope === "all" ? null : page.page_id,
        force: scope === "again",
      });
      receiveProof(data);
      renderProof();
      if (data.processed) mark(true);
      toast(
        data.processed
          ? "已识别 " + data.processed + " 个区域并自动分段，请保存到云端"
          : "选定区域已有 OCR 结果",
      );
    } finally {
      $("recognize").textContent = "OCR 与自动排版";
      $("recognize").disabled = false;
    }
  });
function renderNovel() {
  const article = $("novel"),
    book = proof.book;
  article.replaceChildren();
  $("reading").scrollTop = 0;
  node("h1", book.title, article);
  node("p", book.authors.join(" / "), article, "credits");
  if (!book.chapters.length) {
    node("p", "暂无正文。请前往正文校对，运行 OCR 或录入文字。", article);
    return;
  }
  const refs = new Map();
  for (const ref of proof.links) {
    const key = [ref.chapter, ref.paragraph, ref.segment].join("/");
    if (!refs.has(key)) refs.set(key, []);
    refs.get(key).push(ref);
  }
  for (const chapter of book.chapters) {
    node("h2", chapter.title, article);
    const seen = new Set();
    chapter.paragraphs.forEach((para, i) => {
      const line = node("p", "", article);
      para.forEach((seg, j) => {
        if (!seen.has(seg.part)) {
          const author = chapter.parts.find((p) => p.id === seg.part).author;
          node("small", author, line, "signature");
          seen.add(seg.part);
        }
        const chars = Array.from(seg.text);
        for (const ref of refs.get([chapter.id, i, j].join("/")) || []) {
          const span = node("span", chars.slice(ref.start, ref.end).join(""), line);
          span.title = "点击回到原稿校对";
          span.onclick = () => {
            displayMode("proof");
            renderProof();
            sizePaper();
            focusSource(ref.source_id, true);
          };
        }
      });
      if (chapter.sceneBreaks?.includes(i)) node("hr", "", article);
    });
  }
}
$("bamboo").onclick = () =>
  run(async () => {
    await flushEdits();
    const { book, rows } = await request("api/manuscript");
    if (!book.chapters.length) throw Error("请先在正文校对中运行 OCR 或填写正文");
    const missing = rows.filter((r) => !r.text && r.before !== "skip").length;
    if (missing && !confirm("有 " + missing + " 个空白区域不会写入正文，仍要下载吗？")) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(book, null, 2)], { type: "application/json" }));
    a.download = book.id + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  });

function strategyLabel(p) {
  const title = (id, v) => Array.from($(id).options).find((o) => o.value === v)?.text;
  return [
    title("mode", p.routing_mode),
    title("matcher", p.matcher),
    title("policy", p.policy),
    "新作者 " + p.novelty_threshold,
    "行内 " + p.switch_penalty,
    "跨行 " + p.cross_penalty,
    "最短 " + p.min_segment_len,
    "保留 " + p.trim_keep_ratio,
    "近邻 " + p.neighbors,
  ].join(" / ");
}
function explainExperiment() {
  const all = $("labScope").value === "all";
  $("scopeHint").textContent = all
    ? "按页序识别全书，前页的预测可影响后页。"
    : "只重新识别正在查看的这张图片。";
  $("labSeed").options[1].text = all ? "仅使用导入的参考库" : "参考库和其他页已确认的笔迹";
  $("seedHint").textContent =
    $("labSeed").value === "cold"
      ? "从零区分作者，不读取现有作者笔迹。"
      : all
        ? "全书都参与测试，没有其他页可供参考。未导入参考库时请选择空库。"
        : "可参考本书其他页已确认的笔迹和导入的参考库，当前页标注只用于评分。";
  showScoring();
}

let scoreCounts,
  countVersion = 0;
function showScoring() {
  const all = $("reviewed").checked;
  const hint = $("reviewHint");
  $("confirmedCount").textContent = scoreCounts ? scoreCounts.confirmed + " 段" : "";
  $("allCount").textContent = scoreCounts ? scoreCounts.total + " 段" : "";
  if (!scoreCounts) {
    hint.textContent = all
      ? "请先核对所有标注，否则旧的识别错误也会被当成正确答案。"
      : "未确认的段落仍会识别，但不计分。";
    return;
  }
  const { confirmed, total } = scoreCounts;
  if (!total) hint.textContent = "没有可评分的文字段，已排除的行不参与。";
  else if (confirmed === total) hint.textContent = "所有段落均已确认，两种选项的评分相同。";
  else if (all)
    hint.textContent =
      "其中 " + (total - confirmed) + " 段未确认。只有你已逐段核对过，才适合把它们当成正确答案。";
  else if (!confirmed)
    hint.textContent = "还没有已确认的标注，本次只展示预测，不计算准确率。可先在作者标注页确认已核对的段落。";
  else
    hint.textContent =
      "共识别 " +
      total +
      " 段对应的区域，只对照已确认的 " +
      confirmed +
      " 段。其余 " +
      (total - confirmed) +
      " 段不计分。";
}
async function countScoring() {
  const version = ++countVersion;
  const counts = { total: 0, confirmed: 0 };
  scoreCounts = null;
  showScoring();
  const pages = $("labScope").value === "all" ? state.pages : [labPage];
  try {
    for (const item of pages) {
      const data = item.page_id === labPage.page_id ? labPage : await request(pageURL(item.page_id));
      if (version !== countVersion) return;
      for (const span of data.spans) {
        if (span.excluded) continue;
        counts.total++;
        if (span.confirmed) counts.confirmed++;
      }
    }
    scoreCounts = counts;
    showScoring();
  } catch {
    if (version === countVersion) $("reviewHint").textContent += " 暂时无法统计段数。";
  }
}

$("labScope").onchange = () => {
  $("confirmedOnly").checked = true;
  explainExperiment();
  countScoring();
};
$("labSeed").onchange = explainExperiment;
$("confirmedOnly").onchange = $("reviewed").onchange = showScoring;
let labInitialized = false,
  annotationVersion = 0;
$("labReset").onclick = () => {
  writeStrategy($("labStrategy"), labControl, {
    routing_mode: "segment",
    switch_penalty: 2.2,
    novelty_threshold: 0.52,
    min_segment_len: 4,
  });
};
let runs = [],
  currentRun = null,
  labPage,
  runNumber = 0,
  errorIndex = -1;
const labPane = (id) => {
  $("lab").dataset.pane = id;
  for (const btn of $("labNav").children) btn.classList.toggle("active", btn.dataset.pane === id);
};
for (const btn of $("labNav").children) btn.onclick = () => labPane(btn.dataset.pane);
function runTitle(r) {
  return (
    "#" + r.number + " " + Array.from($("mode").options).find((o) => o.value === r.params.routing_mode).text
  );
}
function samePage(r, p) {
  return r?.pages.find((q) => q.page_id === p.page_id && q.image_version === p.image_version);
}
function labConfig() {
  return {
    page_id: $("labScope").value === "all" ? null : labPage.page_id,
    reference: $("labSeed").value === "reference",
    reviewed: $("reviewed").checked,
    multiscale: $("multiscale").checked,
    params: readStrategy(labControl),
  };
}
function labNotice() {
  const n = $("labNotice");
  n.hidden = true;
  if (!currentRun) return;
  const config = labConfig();
  const changed =
    ["page_id", "reference", "reviewed", "multiscale"].some((k) => config[k] !== currentRun[k]) ||
    Object.entries(config.params).some(
      ([k, v]) => !(k === "routing_mode" && $("compare").checked) && v !== currentRun.params[k],
    );
  const p = samePage(currentRun, labPage);
  if (!p) n.textContent = "所选实验没有这张图片的预测。可运行新实验或切换历史记录。";
  else if (currentRun.annotationVersion !== annotationVersion)
    n.textContent = "工程已更新，当前对照和评分保留实验当时的标注。请重新运行以使用最新标注。";
  else if (changed) n.textContent = "当前设置与 " + runTitle(currentRun) + " 不同，画面仍显示该次结果。";
  else return;
  n.hidden = false;
}
$("labOptions").addEventListener("input", () => queueMicrotask(labNotice));
$("labOptions").addEventListener("change", labNotice);
$("labReset").addEventListener("click", labNotice);

$("labOpen").onclick = () =>
  run(async () => {
    if (!page || draft) throw Error("请先选择图片并完成当前操作");
    if (mode === "lab") return;
    await setMode("lab");
    if (!labInitialized) {
      writeStrategy($("labStrategy"), labControl, readStrategy());
      labInitialized = true;
      $("compare").checked = $("multiscale").checked = $("labErrors").checked = false;
      $("labSeed").value = "cold";
      $("labScope").value = "page";
      $("labStatus").textContent = "";
      $("labBase").replaceChildren(new Option("评分答案", ""));
    }
    $("labReport").scrollTop = 0;
    $("labImage").replaceChildren(...state.pages.map((p) => new Option(p.display_name, p.page_id)));
    $("compare").onchange();
    labPane(currentRun ? "labView" : "labOptions");
    setLabPage(page, true);
    historyRows();
  });
function setLabPage(p, entering = false) {
  const previous = labPage;
  labPage = p;
  $("labImage").value = p.page_id;
  $("labImage").title = p.display_name;
  $("labPrev").disabled = $("labImage").selectedIndex <= 0;
  $("labNext").disabled = $("labImage").selectedIndex >= state.pages.length - 1;
  errorIndex = -1;
  if ((entering && previous !== p) || ($("labScope").value === "page" && previous?.page_id !== p.page_id))
    $("confirmedOnly").checked = true;
  explainExperiment();
  if (entering || $("labScope").value === "page") countScoring();
  resetCamera();
  renderLab();
}
async function goLabPage(pid) {
  if (pid === labPage.page_id) return;
  try {
    setLabPage(pid === page.page_id ? page : await request(pageURL(pid)));
  } finally {
    $("labImage").value = labPage.page_id;
  }
}
$("labImage").onchange = () => run(() => goLabPage($("labImage").value));
for (const [key, offset] of [
  ["labPrev", -1],
  ["labNext", 1],
])
  $(key).onclick = () => run(() => goLabPage(state.pages[$("labImage").selectedIndex + offset].page_id));

$("labRun").onclick = () =>
  run(async () => {
    const config = labConfig();
    const modes = $("compare").checked
      ? ["segment", "line", "whole", "topo", "token"]
      : [config.params.routing_mode];
    $("lab").inert = true;
    try {
      for (const routing_mode of modes) {
        $("labStatus").textContent = "正在识别 " + (modes.indexOf(routing_mode) + 1) + " / " + modes.length;
        const result = await request("api/experiment", {
          ...config,
          params: { ...config.params, routing_mode },
        });
        Object.assign(result, {
          page_id: config.page_id,
          number: ++runNumber,
          annotationVersion,
          time: new Date().toISOString(),
          project: state.project_name,
          revision,
        });
        runs = [result, ...runs].slice(0, 12);
        currentRun = result;
        errorIndex = -1;
        historyRows();
        renderLab();
      }
      $("labReport").scrollTop = 0;
      $("labStatus").textContent = "完成 " + modes.length + " 次实验，未改动标注";
      labPane("labView");
    } catch (e) {
      $("labStatus").textContent = e.message;
      toast(e.message);
    } finally {
      $("lab").inert = false;
    }
  });

function errors() {
  return currentRun?.pages.flatMap((p) => p.predictions.filter((s) => s.error).map((s) => ({ p, s }))) ?? [];
}
function locateError(delta) {
  return run(async () => {
    const list = errors();
    if (!list.length) return;
    const i =
      errorIndex < 0 ? (delta < 0 ? list.length - 1 : 0) : (errorIndex + delta + list.length) % list.length;
    const { p, s } = list[i];
    if (!state.pages.some((q) => q.page_id === p.page_id && q.image_version === p.image_version))
      throw Error("该图片已移除，请重新运行实验");
    await goLabPage(p.page_id);
    errorIndex = i;
    const [x, y, r, b] = s.bbox;
    camera = {
      x: (x + r) / 2,
      y: (y + b) / 2,
      zoom: Math.min(10, Math.max(2, (p.width / Math.max(1, r - x)) * 0.85)),
    };
    labPane("labView");
    renderLab();
  });
}
$("prevError").onclick = () => locateError(-1);
$("nextError").onclick = () => locateError(1);
let camera;
function resetCamera() {
  camera = { zoom: 1, x: labPage.image_width / 2, y: labPage.image_height / 2 };
}
function syncCamera() {
  const w = labPage.image_width / camera.zoom,
    h = labPage.image_height / camera.zoom;
  camera.x = Math.max(w / 2, Math.min(labPage.image_width - w / 2, camera.x));
  camera.y = Math.max(h / 2, Math.min(labPage.image_height - h / 2, camera.y));
  for (const svg of $("labPanes").querySelectorAll("svg"))
    svg.setAttribute("viewBox", [camera.x - w / 2, camera.y - h / 2, w, h].join(" "));
  $("labFit").textContent = Math.round(camera.zoom * 100) + "%";
}
function zoomLab(factor, point = camera) {
  const old = camera.zoom;
  camera.zoom = Math.min(16, Math.max(1, old * factor));
  camera.x += (point.x - camera.x) * (1 - old / camera.zoom);
  camera.y += (point.y - camera.y) * (1 - old / camera.zoom);
  syncCamera();
}
$("labPlus").onclick = () => zoomLab(1.35);
$("labMinus").onclick = () => zoomLab(1 / 1.35);
$("labFit").onclick = () => {
  resetCamera();
  syncCamera();
};
function bindCamera(svg) {
  let drag;
  svg.onwheel = (e) => {
    e.preventDefault();
    zoomLab(
      e.deltaY < 0 ? 1.18 : 1 / 1.18,
      new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()),
    );
  };
  svg.onpointerdown = (e) => {
    svg.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, cx: camera.x, cy: camera.y, scale: svg.getScreenCTM().a };
  };
  svg.onpointermove = (e) => {
    if (!drag) return;
    camera.x = drag.cx - (e.clientX - drag.x) / drag.scale;
    camera.y = drag.cy - (e.clientY - drag.y) / drag.scale;
    syncCamera();
  };
  svg.onlostpointercapture = () => (drag = null);
}
function labScan(id, spans, truth = false) {
  const root = $(id);
  root.replaceChildren();
  const svg = shape("svg", {}, root);
  shape("image", { href: imageURL(labPage), width: labPage.image_width, height: labPage.image_height }, svg);
  const focus = errors()[errorIndex]?.s;
  for (const s of spans) {
    if (!truth && $("labErrors").checked && !s.error) continue;
    const color = s.error
      ? "#dc2626"
      : truth
        ? s.color
        : (s.matched_color ?? "hsl(" + ((s.author_id * 137.51) % 360) + " 76% 40%)");
    const poly = shape("polygon", { points: s.polygon.join(" "), fill: color, stroke: color }, svg);
    if (s.error) {
      poly.style.strokeWidth = s === focus ? "5px" : "3px";
      poly.style.fillOpacity = ".32";
    }
    shape("title", {}, poly).textContent = truth ? s.author_name : "预测组 " + s.author_id;
  }
  bindCamera(svg);
}
function renderLab() {
  const p = samePage(currentRun, labPage);
  const picker = $("labBase"),
    last = picker.value;
  picker.replaceChildren(new Option(p ? "评分答案" : "现有标注", ""));
  for (const r of runs)
    if (r !== currentRun && samePage(r, labPage)) picker.add(new Option(runTitle(r), r.number));
  if (Array.from(picker.options).some((o) => o.value === last)) picker.value = last;
  const base = samePage(
    runs.find((r) => r.number === Number(picker.value)),
    labPage,
  );
  labScan("labLeft", base?.predictions ?? p?.truth ?? labPage.spans.filter((s) => !s.excluded), !base);
  $("labTitle").textContent = p ? runTitle(currentRun) + " 预测" : "原图，待预测";
  labScan("labRight", p?.predictions ?? []);
  syncCamera();
  const count = errors().length;
  $("nextError").disabled = $("prevError").disabled = !count;
  $("nextError").textContent = count
    ? "下一处错误 " + (errorIndex < 0 ? "共 " + count : errorIndex + 1 + " / " + count)
    : "无错误定位";
  labNotice();
}
$("labBase").onchange = $("labErrors").onchange = renderLab;

async function inspectRun(r, restore) {
  const target = r.pages.find((p) =>
    state.pages.some((q) => q.page_id === p.page_id && q.image_version === p.image_version),
  );
  if (!target) throw Error("实验图片已移除");
  if (!samePage(r, labPage)) await goLabPage(target.page_id);
  currentRun = r;
  errorIndex = -1;
  if (restore) {
    $("compare").checked = false;
    $("labScope").value = r.page_id ? "page" : "all";
    $("labSeed").value = r.reference ? "reference" : "cold";
    $("multiscale").checked = r.multiscale;
    $(r.reviewed && r.annotationVersion === annotationVersion ? "reviewed" : "confirmedOnly").checked = true;
    writeStrategy($("labStrategy"), labControl, r.params);
    $("compare").onchange();
    explainExperiment();
    countScoring();
    labPane("labOptions");
    $("labStatus").textContent = "已回填 " + runTitle(r) + " 的参数";
    document.querySelector(".labScroll").scrollTop = 0;
  } else labPane("labView");
  historyRows();
  renderLab();
}
function accuracy(m) {
  return m.num_samples ? (100 * m.hungarian_acc).toFixed(1) + "%" : "未评分";
}
function historyRows() {
  const metrics = $("labMetrics"),
    root = $("labHistory");
  metrics.replaceChildren();
  root.replaceChildren();
  $("saveMetrics").disabled = $("saveRuns").disabled = !runs.length;
  if (!currentRun) {
    node("p", "运行实验后，在这里查看准确率和错误区域。", metrics);
    return;
  }
  const r = currentRun,
    m = r.metrics;
  node("b", runTitle(r), metrics);
  node(
    "small",
    (r.page_id ? r.pages[0].name : "全书 " + r.pages.length + " 页") +
      " / " +
      (r.reviewed ? "全部标注" : "已确认标注"),
    metrics,
  );
  if (m.num_samples) {
    const grid = node("div", "", metrics, "metricsGrid");
    for (const [label, value] of [
      ["准确率", accuracy(m)],
      ["分界 F1", m.boundary_f1 ?? "—"],
      ["ARI", m.ari],
      ["NMI", m.nmi],
      ["预测 / 实际人数", m.k_pred + " / " + m.k_true],
      ["采样点", m.num_samples],
    ]) {
      const cell = node("div", "", grid);
      node("small", label, cell);
      node("b", value, cell);
    }
    const n = errors().length;
    if (n) button(metrics, "定位错误段（" + n + "）", () => locateError(1)).className = "errorLink";
    else node("small", "评分区域内未发现归属错误", metrics);
  } else node("p", "没有可评分的标注，仅显示预测。", metrics);
  for (const item of runs) {
    const row = node("div", "", root, "runRow" + (item === r ? " current" : ""));
    node("b", runTitle(item) + "   " + accuracy(item.metrics), row);
    node(
      "small",
      (item.page_id ? item.pages[0].name : "整本书") +
        " / " +
        (item.multiscale ? "双尺度" : "单尺度") +
        " / " +
        (item.reference ? "参考库" : "空库"),
      row,
    );
    const detail = node("details", "", row);
    node("summary", "参数详情", detail);
    node("small", strategyLabel(item.params), detail);
    button(row, "查看", () => run(() => inspectRun(item, false)));
    button(row, "回填参数", () => run(() => inspectRun(item, true)));
  }
}
function exportRuns(csv) {
  const rows = runs.map((r) => ({
    number: r.number,
    time: r.time,
    multiscale: r.multiscale,
    revision: r.revision,
    pages: r.pages.length,
    reference: r.reference,
    reviewed: r.reviewed,
    ...r.params,
    ...r.metrics,
  }));
  const keys = [...new Set(rows.flatMap(Object.keys))];
  const text = csv
    ? [keys.join(","), ...rows.map((r) => keys.map((k) => r[k] ?? "").join(","))].join("\r\n")
    : JSON.stringify(runs, null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: csv ? "text/csv" : "application/json" }));
  link.download = "topoproto." + (csv ? "csv" : "json");
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
$("saveRuns").onclick = () => exportRuns(false);
$("saveMetrics").onclick = () => exportRuns(true);
