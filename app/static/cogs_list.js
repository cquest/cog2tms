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

  // chemins -> arbre {dirs: Map, files: [{name, base}]}
  const tree = {dirs: new Map(), files: []};
  for (const c of list) {
    const opt = document.createElement('option');
    opt.value = c.name;
    names.append(opt);
    const parts = c.name.split('/');
    let node = tree;
    for (const d of parts.slice(0, -1)) {
      if (!node.dirs.has(d)) node.dirs.set(d, {dirs: new Map(), files: []});
      node = node.dirs.get(d);
    }
    node.files.push({name: c.name, base: parts[parts.length - 1]});
  }

  const count = (n) => n.files.length + [...n.dirs.values()].reduce((s, d) => s + count(d), 0);

  function render(node, ul) {
    for (const [dir, child] of [...node.dirs].sort((a, b) => a[0].localeCompare(b[0]))) {
      const li = document.createElement('li');
      const det = document.createElement('details');
      const sum = document.createElement('summary');
      const label = document.createElement('span');
      label.textContent = dir;
      const n = document.createElement('span');
      n.className = 'n';
      n.textContent = `(${count(child)})`;
      sum.append(label, n);
      const sub = document.createElement('ul');
      render(child, sub);
      det.append(sum, sub);
      li.append(det);
      ul.append(li);
      dirs.push(det);
    }
    for (const f of node.files.sort((a, b) => a.base.localeCompare(b.base))) {
      const li = document.createElement('li');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = f.base;
      btn.title = f.name;
      btn.dataset.name = f.name;
      btn.onclick = () => {
        input.value = f.name;
        mark();
        form.requestSubmit();
      };
      li.append(btn);
      ul.append(li);
      buttons.push(btn);
    }
  }
  render(tree, root);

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
    for (const b of buttons) {
      b.parentElement.hidden = !!q && !b.dataset.name.toLowerCase().includes(q);
    }
    for (const d of dirs) {
      const any = [...d.querySelectorAll('button')].some((b) => !b.parentElement.hidden);
      d.parentElement.hidden = !any;   // le <li> du dossier
      d.open = !!q && any;
    }
    if (!q) mark();
  });
  input.addEventListener('input', mark);
  mark();

  document.getElementById('local').hidden = false;
  window.dispatchEvent(new Event('resize'));
})();