// 浏览器只负责选择和显示。打分、重排和历史权重都来自同一次推理。
const byId = id => document.getElementById(id)
const percent = value => (100 * value).toFixed(1) + "%"
const defaultIds = [1, 260, 318]
let catalog = []
let favorites = []
let replay = false
let result
let view = "after"
let selected
let requestNumber = 0

function element(tag, text = "", className = "") {
  const node = document.createElement(tag)
  node.textContent = text
  node.className = className
  return node
}

function showError(message) {
  byId("error").textContent = message
  byId("error").hidden = false
  byId("status").textContent = "未更新"
}

function changeHistory(movies) {
  replay = false
  favorites = movies.slice(-20)
  byId("search").value = ""
  byId("matches").replaceChildren()
  update()
}

function showFavorites() {
  const container = byId("favorites")
  container.replaceChildren()
  for (const movie of favorites) {
    const remove = element("button", "", "choice")
    remove.title = "移除 " + movie.title
    remove.append(element("span", movie.title), element("b", "×"))
    remove.onclick = () => changeHistory(favorites.filter(m => m.id !== movie.id))
    container.append(remove)
  }
  byId("historyCount").textContent = favorites.length + " / 20 部 · 越靠下越新"
}

function search() {
  const query = byId("search").value.trim().toLowerCase()
  const matches = byId("matches")
  matches.replaceChildren()
  if (!query) return
  const found = catalog.filter(movie =>
    (String(movie.id) === query || movie.title.toLowerCase().includes(query)) &&
    !favorites.some(m => m.id === movie.id))
  found.sort((a, b) => Number(String(b.id) === query) - Number(String(a.id) === query))
  if (!found.length) matches.append(element("p", "没有匹配的未选电影"))
  for (const movie of found.slice(0, 8)) {
    const button = element("button", "＋ " + movie.title)
    button.onclick = () => changeHistory([...favorites, movie])
    matches.append(button)
  }
}

function showDetails(movie) {
  selected = movie
  byId("movieName").textContent = movie.title
  byId("genres").textContent = movie.genres.split("|").join(" · ")
  byId("rank").textContent = "#" + movie.rank + " → " + (movie.final_rank ? "#" + movie.final_rank : "未入选")
  byId("prob").replaceChildren()
  for (const [label, p] of [["喜欢", movie.like], ["非常喜欢", movie.love]]) {
    const block = element("div")
    block.append(element("small", label), element("b", percent(p)))
    byId("prob").append(block)
  }
  byId("sources").replaceChildren()
  for (const [name, rank] of Object.entries(movie.sources)) {
    const row = element("div", "", "source")
    row.append(element("span", name), element("b", "第 " + rank + " 名"))
    byId("sources").append(row)
  }
  const attention = byId("attention")
  attention.replaceChildren()
  if (!movie.attention.length) attention.append(element("small", "没有近期历史"))
  movie.attention.forEach((weight, i) => {
    const row = element("div", "", "source")
    row.append(element("span", result.history[i].title), element("b", percent(weight)))
    const track = element("div", "", "track")
    const bar = element("span")
    bar.style.width = percent(weight)
    track.append(bar)
    attention.append(row, track)
  })
}

function showList(nextView) {
  view = nextView
  for (const id of ["before", "after"]) byId(id).setAttribute("aria-pressed", id === view)
  if (!result) return
  const movies = view === "after"
    ? result.movies.filter(m => m.final_rank).sort((a, b) => a.final_rank - b.final_rank)
    : result.movies
  const list = byId("movies")
  list.replaceChildren()
  list.scrollTop = 0
  for (const movie of movies) {
    const row = element("button", "", "row")
    const label = element("span")
    label.append(element("strong", movie.title), element("small", movie.genres.split("|").join(" · ")))
    const delta = movie.rank - movie.final_rank
    let change = "—"
    if (!movie.final_rank) change = "出列"
    else if (delta) change = (delta > 0 ? "↑" : "↓") + Math.abs(delta)
    const direction = !movie.final_rank || delta < 0 ? "down" : delta > 0 ? "up" : ""
    const rank = view === "after" ? movie.final_rank : movie.rank
    row.append(element("span", rank), label, element("span", percent(movie.like)), element("span", change, direction))
    row.title = movie.title
    row.onclick = () => {
      list.querySelector(".selected")?.classList.remove("selected")
      row.classList.add("selected")
      showDetails(movie)
      if (window.innerWidth <= 720) byId("detail").scrollIntoView({block: "start"})
    }
    list.append(row)
  }
  const index = Math.max(0, movies.findIndex(m => m.id === selected?.id))
  list.children[index].classList.add("selected")
  list.scrollTop = Math.max(0, list.children[index].offsetTop - list.children[0].offsetTop - 100)
  showDetails(movies[index])
}

async function update() {
  // 用户快速拖动设置时，只接受最后一次请求。
  const number = ++requestNumber
  const user = byId("user")
  if (!user.value || !user.validity.valid) return showError("用户 ID 需要是 1 至 6040 的整数。")
  byId("error").hidden = true
  byId("status").textContent = "正在计算…"
  const settings = {
    user_id: Number(user.value), favorites: replay ? null : favorites.map(m => m.id),
    mode: byId("mode").value, relevance: Number(byId("lambda").value)
  }
  try {
    const response = await fetch("/recommend", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(settings)
    })
    if (!response.ok) throw new Error("推荐失败，请检查设置和本地服务。")
    const data = await response.json()
    if (number !== requestNumber) return
    result = data
    favorites = result.history
    showFavorites()
    document.querySelectorAll(".flow div:not(:first-child)").forEach((stage, i) => {
      stage.querySelector("b").textContent = data.counts[i]
      stage.querySelector("span").textContent = data.milliseconds[i].toFixed(1) + " ms"
    })
    byId("diversity").textContent = data.before.toFixed(3) + " → " + data.after.toFixed(3)
    byId("status").textContent = "本地推理 · " + data.milliseconds.reduce((a,b) => a+b, 0).toFixed(1) + " ms"
    showList(view)
  } catch (error) {
    if (number === requestNumber) showError(error.message)
  }
}

function reset() {
  selected = null
  view = "after"
  byId("user").value = 1
  byId("mode").value = "fusion"
  byId("lambda").value = byId("value").textContent = "0.92"
  changeHistory(defaultIds.map(id => catalog.find(m => m.id === id)))
}

async function start() {
  const response = await fetch("/catalog")
  if (!response.ok) throw new Error("无法读取电影目录")
  catalog = await response.json()
  byId("total").textContent = catalog.length.toLocaleString()
  byId("search").oninput = search
  byId("reset").onclick = reset
  byId("clear").onclick = () => changeHistory([])
  byId("replay").onclick = () => {
    replay = true
    byId("search").value = ""
    byId("matches").replaceChildren()
    update()
  }
  byId("add").onclick = () => {
    if (selected) changeHistory([...favorites, selected])
  }
  byId("before").onclick = () => showList("before")
  byId("after").onclick = () => showList("after")
  byId("user").onchange = byId("mode").onchange = update
  byId("lambda").oninput = e => { byId("value").textContent = Number(e.target.value).toFixed(2) }
  byId("lambda").onchange = update
  reset()
}

start().catch(error => showError(error.message))
