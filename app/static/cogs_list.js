(async () => {
  let list;
  try {
    list = await (await fetch('cogs')).json();
  } catch (e) {
    return;
  }
  if (!list.length) return;

  const input = document.getElementById('url');
  const form = document.getElementById('loadform');
  const root = document.getElementById('local-list');
  const names = document.getElementById('cog-names');
  const filter = document.getElementById('local-filter');
  const buttons = [], dirs = [];

  // fichiers locaux -> arbre ; URLs distantes -> groupe « Source distante » (en bas)
  const tree = {dirs: new Map(), files: []};
  const remote = [];
  for (const c of list) {
    const opt = document.createElement('option');
    opt.value = c.u;
    names.append(opt);
    if (c.source) { remote.push(c); continue; }
    const parts = c.u.split('/');
    let node = tree;
    for (const d of parts.slice(0, -1)) {
      if (!node.dirs.has(d)) node.dirs.set(d, {dirs: new Map(), files: []});
      node = node.dirs.get(d);
    }
    node.files.push({u: c.u, base: parts[parts.length - 1]});
  }

  const count = (n) => n.files.length + [...n.dirs.values()].reduce((s, d) => s + count(d), 0);

  function makeItem(u, label, source) {
    const li = document.createElement('li');
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.dataset.name = u;                                  // valeur envoyée à ?u=
    btn.dataset.search = (label + ' ' + u).toLowerCase();  // le filtre cherche aussi dans l'URL
    btn.title = source || u;                               // URL complète au survol seulement
    btn.textContent = label;
    btn.onclick = () => {
      input.value = u;
      mark();
      form.requestSubmit();
    };
    li.append(btn);
    buttons.push(btn);
    return li;
  }

  function group(title, n, fill, open = false) {
    const li = document.createElement('li');
    const det = document.createElement('details');
    const sum = document.createElement('summary');
    const label = document.createElement('span');
    label.textContent = title;
    const cnt = document.createElement('span');
    cnt.className = 'n';
    cnt.textContent = `(${n})`;
    sum.append(label, cnt);
    const sub = document.createElement('ul');
    fill(sub);
    det.append(sum, sub);
    det.open = open;
    det.dataset.keep = open ? '1' : '0';
    li.append(det);
    dirs.push(det);
    return li;
  }

  function render(node, ul) {
    for (const [dir, child] of [...node.dirs].sort((a, b) => a[0].localeCompare(b[0]))) {
      ul.append(group(dir, count(child), (sub) => render(child, sub)));
    }
    for (const f of node.files.sort((a, b) => a.base.localeCompare(b.base))) {
      ul.append(makeItem(f.u, f.base, null));
    }
  }

  render(tree, root);                       // COG locaux d'abord…
  if (remote.length) {                      // …« Source distante » tout en bas
    root.append(group('Source distante', remote.length, (sub) => {
      for (const c of remote) sub.append(makeItem(c.u, c.name, c.source));
    }, count(tree) === 0));                 // ouvert seulement s'il n'y a rien d'autre
  }

  // met en évidence le COG courant et déplie son chemin
  function mark() {
    const cur = input.value.trim();
    for (const b of buttons) {
      const on = b.dataset.name === cur;
      b.classList.toggle('active', on);
      if (on) {
        for (let p = b.parentElement; p && p !== root; p = p.parentElement) {
          if (p.tagName === 'DETAILS') p.open = true;
        }
      }
    }
  }

  filter.addEventListener('input', () => {
    const q = filter.value.trim().toLowerCase();
    for (const b of buttons) b.parentElement.hidden = !!q && !b.dataset.search.includes(q);
    for (const d of dirs) {
      const any = [...d.querySelectorAll('button')].some((b) => !b.parentElement.hidden);
      d.parentElement.hidden = !any;
      d.open = q ? any : d.dataset.keep === '1';
    }
    if (!q) mark();
  });
  input.addEventListener('input', mark);
  mark();

  document.getElementById('local').hidden = false;
  window.dispatchEvent(new Event('resize'));
})();