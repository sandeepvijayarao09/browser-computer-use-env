"""The seven local web tasks. Each page posts exactly one submission; the episode ends on it.

Rewards come from the submitted payload checked against seeded ground truth in Python, never from page
text, so an agent cannot earn reward by making the page *look* finished.
"""
from __future__ import annotations

import random

from .base import Step, Task, page

FIRST = ["Ana", "Ben", "Chen", "Dana", "Eli", "Fatima", "Gus", "Hana", "Ivan", "Jia", "Kofi", "Lena", "Mira", "Noah"]
LAST = ["Ruiz", "Okafor", "Lindqvist", "Patel", "Moreau", "Tanaka", "Kowalski", "Haddad", "Silva", "Nguyen"]
STREETS = ["Oak St", "Maple Ave", "Pine Rd", "Cedar Ln", "Elm Ct", "Birch Way", "Harbor Blvd"]


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


# --------------------------------------------------------------------------- login
class Login(Task):
    def __init__(self):
        super().__init__("login", 12, "Read a password from a credentials table, then sign in.")

    def sample_params(self, rng):
        users = rng.sample(["alice", "bob", "carol", "dmitri", "erin", "farouk", "grace", "hiro"], 5)
        creds = {u: "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8)) for u in users}
        return {"creds": creds, "target": rng.choice(users)}

    def goal(self, p):
        return f"Sign in as '{p['target']}' using that user's password from the credentials table."

    def html(self, p):
        rows = "".join(f"<tr><td>{u}</td><td>{pw}</td></tr>" for u, pw in p["creds"].items())
        body = f"""<h2>Team credentials (test accounts)</h2>
<table><tr><th>User</th><th>Password</th></tr>{rows}</table>
<h2>Sign in</h2>
<label>Username <input id=u></label><label>Password <input id=p type=password></label>
<button id=go>Sign in</button>"""
        js = "document.getElementById('go').onclick=()=>submitTask({username:u.value,password:p.value});"
        return page("Sign in", body, {}, js)

    def check(self, p, payload):
        return payload.get("username", "").strip() == p["target"] and payload.get("password") == p["creds"][p["target"]]

    def reference(self, p):
        return [Step("type", "textbox", "Username", p["target"]),
                Step("type", "textbox", "Password", p["creds"][p["target"]]),
                Step("click", "button", "Sign in")]


# --------------------------------------------------------------------------- checkout
PRODUCTS = ["Blue Mug", "Notebook", "Desk Lamp", "USB Cable", "Water Bottle", "Sticky Notes", "Headphones", "Backpack"]


class Checkout(Task):
    def __init__(self):
        super().__init__("checkout", 40, "Add the right items and quantities to a cart, then fill shipping and order.")

    def sample_params(self, rng):
        items = rng.sample(PRODUCTS, 2)
        cart = {items[0]: rng.randint(1, 3), items[1]: rng.randint(1, 2)}
        prices = {n: round(rng.uniform(3, 60), 2) for n in PRODUCTS}
        return {"cart": cart, "prices": prices, "name": _person(rng),
                "address": f"{rng.randint(1, 999)} {rng.choice(STREETS)}", "zip": f"{rng.randint(1000, 99999):05d}",
                "shipping": rng.choice(["Standard", "Express", "Overnight"])}

    def goal(self, p):
        items = " and ".join(f"{q} x {n}" for n, q in p["cart"].items())
        return (f"Buy exactly {items}. Ship {p['shipping']} to {p['name']}, {p['address']}, ZIP {p['zip']}, "
                "then place the order.")

    def html(self, p):
        body = """<h2>Shop</h2><div id=catalog></div><h3>Cart</h3><div id=cart class=card></div>
<button id=co>Checkout</button>
<div id=ship style="display:none"><h2>Shipping</h2>
<label>Full name <input id=nm></label><label>Street address <input id=ad></label><label>ZIP code <input id=zp></label>
<label>Shipping method <select id=sm><option>Choose...</option><option>Standard</option><option>Express</option>
<option>Overnight</option></select></label><button id=po>Place order</button></div>"""
        js = """
const cart = {};
const cat = document.getElementById('catalog');
Object.entries(DATA.prices).forEach(([n, pr]) => {
  const d = document.createElement('div'); d.className = 'card';
  d.innerHTML = `<b>${n}</b> <span class=muted>$${pr.toFixed(2)}</span> `;
  const b = document.createElement('button'); b.textContent = 'Add to cart'; b.setAttribute('aria-label', 'Add ' + n + ' to cart');
  b.onclick = () => { cart[n] = (cart[n] || 0) + 1; render(); }; d.appendChild(b); cat.appendChild(d);
});
function render() {
  const c = document.getElementById('cart'); c.innerHTML = '';
  const names = Object.keys(cart).filter(n => cart[n] > 0);
  if (!names.length) { c.textContent = 'Cart is empty'; return; }
  names.forEach(n => {
    const r = document.createElement('div'); r.textContent = `${n}: quantity ${cart[n]} `;
    const m = document.createElement('button'); m.textContent = '-'; m.setAttribute('aria-label', 'Remove one ' + n);
    m.onclick = () => { cart[n]--; render(); }; r.appendChild(m); c.appendChild(r);
  });
}
render();
document.getElementById('co').onclick = () => { document.getElementById('ship').style.display = 'block'; };
document.getElementById('po').onclick = () => submitTask({cart: Object.fromEntries(Object.entries(cart).filter(([k,v]) => v > 0)),
  name: nm.value, address: ad.value, zip: zp.value, shipping: sm.value});
"""
        return page("Shop", body, {"prices": p["prices"]}, js)

    def check(self, p, pl):
        return (pl.get("cart") == p["cart"] and pl.get("name", "").strip() == p["name"]
                and pl.get("address", "").strip() == p["address"] and pl.get("zip", "").strip() == p["zip"]
                and pl.get("shipping") == p["shipping"])

    def reference(self, p):
        steps = [Step("click", "button", f"Add {n} to cart") for n, q in p["cart"].items() for _ in range(q)]
        return steps + [Step("click", "button", "Checkout"),
                        Step("type", "textbox", "Full name", p["name"]),
                        Step("type", "textbox", "Street address", p["address"]),
                        Step("type", "textbox", "ZIP code", p["zip"]),
                        Step("select", "combobox", "Shipping method", p["shipping"]),
                        Step("click", "button", "Place order")]


# --------------------------------------------------------------------------- wizard
class Wizard(Task):
    def __init__(self):
        super().__init__("wizard", 30, "Complete a three-page signup wizard with text, radio, number and checkbox fields.")

    def sample_params(self, rng):
        name = _person(rng)
        return {"name": name, "email": name.lower().replace(" ", ".") + "@example.com",
                "plan": rng.choice(["Basic", "Pro", "Team"]), "seats": rng.randint(2, 40),
                "annual": rng.random() < 0.5}

    def goal(self, p):
        bill = "annual billing" if p["annual"] else "monthly billing (leave annual billing unchecked)"
        return (f"Sign up {p['name']} ({p['email']}) for the {p['plan']} plan with {p['seats']} seats and {bill}, "
                "accept the terms and confirm.")

    def html(self, p):
        body = """<h2>Create workspace</h2><p class=muted id=stepinfo>Step 1 of 3</p>
<div id=s1><label>Full name <input id=nm></label><label>Work email <input id=em></label><button id=n1>Next</button></div>
<div id=s2 style="display:none"><p>Plan</p>
<label><input type=radio name=plan value=Basic> Basic</label><label><input type=radio name=plan value=Pro> Pro</label>
<label><input type=radio name=plan value=Team> Team</label>
<label>Number of seats <input id=st type=number></label><label><input id=an type=checkbox> Annual billing</label>
<button id=b2>Back</button><button id=n2>Next</button></div>
<div id=s3 style="display:none"><p id=summary></p><label><input id=tm type=checkbox> I accept the terms</label>
<button id=b3>Back</button><button id=cf>Confirm</button></div>"""
        js = """
const show = k => { ['s1','s2','s3'].forEach(s => document.getElementById(s).style.display = s === k ? 'block' : 'none');
  stepinfo.textContent = 'Step ' + k[1] + ' of 3'; };
const plan = () => { const r = document.querySelector('input[name=plan]:checked'); return r ? r.value : ''; };
n1.onclick = () => show('s2'); b2.onclick = () => show('s1'); b3.onclick = () => show('s2');
n2.onclick = () => { summary.textContent = `${nm.value} <${em.value}>: ${plan()} plan, ${st.value} seats, ${an.checked ? 'annual' : 'monthly'}`; show('s3'); };
cf.onclick = () => submitTask({name: nm.value, email: em.value, plan: plan(), seats: st.value, annual: an.checked, terms: tm.checked});
"""
        return page("Signup", body, {}, js)

    def check(self, p, pl):
        return (pl.get("name", "").strip() == p["name"] and pl.get("email", "").strip() == p["email"]
                and pl.get("plan") == p["plan"] and str(pl.get("seats", "")).strip() == str(p["seats"])
                and pl.get("annual") is p["annual"] and pl.get("terms") is True)

    def reference(self, p):
        s = [Step("type", "textbox", "Full name", p["name"]), Step("type", "textbox", "Work email", p["email"]),
             Step("click", "button", "Next"), Step("click", "radio", p["plan"]),
             Step("type", "textbox", "Number of seats", str(p["seats"]))]
        if p["annual"]:
            s.append(Step("click", "checkbox", "Annual billing"))
        return s + [Step("click", "button", "Next"), Step("click", "checkbox", "I accept the terms"),
                    Step("click", "button", "Confirm")]


# --------------------------------------------------------------------------- inbox
class Inbox(Task):
    def __init__(self):
        super().__init__("inbox", 30, "Find a code in one email and reply to a different email with it.")

    def sample_params(self, rng):
        senders = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], 6)
        boss = senders[0]
        subjects = ["Lunch on Friday?", "Quarterly numbers", "Design review notes", "Offsite planning",
                    "Re: build is red", "Your expense report", "Welcome aboard", "Parking update"]
        rng.shuffle(subjects)
        code = f"{rng.randint(0, 999999):06d}"
        decoy = f"{rng.randint(0, 999999):06d}"
        mails: list[dict] = [{"from": s, "subject": subjects[i], "body": f"Hi, quick note about {subjects[i].lower()}. "
                  f"Reference number {rng.randint(100000, 999999)}. Thanks, {s.split()[0]}"} for i, s in enumerate(senders)]
        mails[0]["body"] = "Hi, can you reply to this email with the verification code IT Security sent you? Thanks."
        mails[0]["subject"] = "Need the verification code"
        mails.append({"from": "IT Security", "subject": "Your verification code",
                      "body": f"Your verification code is {code}. It expires in 10 minutes."})
        mails.append({"from": "IT Security", "subject": "Expired code (ignore)",
                      "body": f"This old code {decoy} has expired. Do not use it."})
        rng.shuffle(mails)
        for i, m in enumerate(mails):
            m["id"] = i
        return {"mails": mails, "boss": boss, "code": code,
                "boss_id": next(m["id"] for m in mails if m["from"] == boss)}

    def goal(self, p):
        return (f"Reply to {p['boss']}'s email. The reply body must be only the current verification code "
                "that IT Security emailed you.")

    def html(self, p):
        body = "<h2>Inbox</h2><div id=list></div><div id=view style='display:none' class=card></div>"
        js = """
let cur = null;
function showList() { view.style.display = 'none'; list.style.display = 'block'; list.innerHTML = '';
  DATA.mails.forEach(m => { const b = document.createElement('button'); b.textContent = `${m.from}: ${m.subject}`;
    b.setAttribute('aria-label', `Open email from ${m.from}: ${m.subject}`); b.onclick = () => open_(m);
    const d = document.createElement('div'); d.appendChild(b); list.appendChild(d); }); }
function open_(m) { cur = m; list.style.display = 'none'; view.style.display = 'block';
  view.innerHTML = `<h3>${m.subject}</h3><p class=muted>From: ${m.from}</p><p>${m.body}</p>
  <button id=back>Back to inbox</button><button id=rp>Reply</button>
  <div id=rbox style="display:none"><label>Reply body <textarea id=rb></textarea></label><button id=snd>Send</button></div>`;
  back.onclick = showList; rp.onclick = () => { rbox.style.display = 'block'; };
  snd.onclick = () => submitTask({reply_to: cur.id, body: rb.value}); }
showList();
"""
        return page("Mail", body, {"mails": p["mails"]}, js)

    def check(self, p, pl):
        return pl.get("reply_to") == p["boss_id"] and pl.get("body", "").strip() == p["code"]

    def reference(self, p):
        it = next(m for m in p["mails"] if m["subject"] == "Your verification code")
        boss = next(m for m in p["mails"] if m["id"] == p["boss_id"])
        return [Step("click", "button", f"Open email from IT Security: {it['subject']}"),
                Step("click", "button", "Back to inbox"),
                Step("click", "button", f"Open email from {boss['from']}: {boss['subject']}"),
                Step("click", "button", "Reply"), Step("type", "textbox", "Reply body", p["code"]),
                Step("click", "button", "Send")]


# --------------------------------------------------------------------------- table
class OrdersTable(Task):
    def __init__(self):
        super().__init__("orders_table", 40, "Search a 5-page table for the largest pending order and flag only it.")

    def sample_params(self, rng):
        ids = rng.sample(range(1000, 9999), 30)
        orders = [{"id": i, "customer": _person(rng), "amount": rng.randint(20, 5000),
                   "status": rng.choice(["Pending", "Shipped", "Cancelled"])} for i in ids]
        pend = [o for o in orders if o["status"] == "Pending"]
        if not pend:
            orders[0]["status"] = "Pending"
            pend = [orders[0]]
        amounts = [o["amount"] for o in pend]
        top = max(pend, key=lambda o: o["amount"])
        if amounts.count(top["amount"]) > 1:  # make the answer unique
            top["amount"] += 1
        # a decoy: a non-pending order larger than the target
        decoy = next((o for o in orders if o["status"] != "Pending"), None)
        if decoy is not None:
            decoy["amount"] = top["amount"] + rng.randint(1, 500)
        return {"orders": orders, "target": top["id"]}

    def goal(self, p):
        return ("Across all pages of the orders table, flag the single Pending order with the highest amount "
                "(flag nothing else), then click 'Submit flags'.")

    def html(self, p):
        body = """<h2>Orders</h2><table id=t></table><p id=pg class=muted></p>
<button id=prev>Previous page</button><button id=next>Next page</button><br><button id=sub>Submit flags</button>"""
        js = """
const flagged = new Set(); let pageNo = 0; const per = 6, pages = Math.ceil(DATA.orders.length / per);
function render() { t.innerHTML = '<tr><th>Order</th><th>Customer</th><th>Amount</th><th>Status</th><th></th></tr>';
  DATA.orders.slice(pageNo * per, pageNo * per + per).forEach(o => { const tr = document.createElement('tr');
    tr.innerHTML = `<td>${o.id}</td><td>${o.customer}</td><td>$${o.amount}</td><td>${o.status}</td>`;
    const td = document.createElement('td'); const b = document.createElement('button');
    b.textContent = flagged.has(o.id) ? 'Unflag' : 'Flag';
    b.setAttribute('aria-label', (flagged.has(o.id) ? 'Unflag order ' : 'Flag order ') + o.id);
    b.onclick = () => { flagged.has(o.id) ? flagged.delete(o.id) : flagged.add(o.id); render(); };
    td.appendChild(b); tr.appendChild(td); t.appendChild(tr); });
  pg.textContent = `Page ${pageNo + 1} of ${pages}`; }
prev.onclick = () => { if (pageNo > 0) { pageNo--; render(); } };
next.onclick = () => { if (pageNo < pages - 1) { pageNo++; render(); } };
sub.onclick = () => submitTask({flagged: Array.from(flagged).sort()});
render();
"""
        return page("Orders", body, {"orders": p["orders"]}, js)

    def check(self, p, pl):
        return pl.get("flagged") == [p["target"]]

    def reference(self, p):
        idx = next(i for i, o in enumerate(p["orders"]) if o["id"] == p["target"])
        return ([Step("click", "button", "Next page")] * (idx // 6)
                + [Step("click", "button", f"Flag order {p['target']}"), Step("click", "button", "Submit flags")])


# --------------------------------------------------------------------------- todo
TODOS = ["Buy milk", "Call plumber", "Renew passport", "Book dentist", "Pay rent", "Water plants", "Email Sam",
         "Fix bike", "Read chapter 4", "File taxes", "Clean garage", "Order printer ink"]


class Todo(Task):
    def __init__(self):
        super().__init__("todo", 40, "Edit a todo list: add two items, complete one, delete one, save.")

    def sample_params(self, rng):
        pool = rng.sample(TODOS, 6)
        initial, new = pool[:4], pool[4:]
        done, delete = rng.sample(initial, 2)
        return {"initial": initial, "new": new, "done": done, "delete": delete}

    def goal(self, p):
        return (f"Add the todos '{p['new'][0]}' and '{p['new'][1]}', mark '{p['done']}' as done, "
                f"delete '{p['delete']}', then click Save.")

    def html(self, p):
        body = """<h2>My todos</h2><ul id=l></ul><label>New todo <input id=nt></label><button id=add>Add</button>
<br><button id=sv>Save</button>"""
        js = """
let items = DATA.initial.map(t => ({text: t, done: false}));
function render() { l.innerHTML = ''; items.forEach((it, i) => { const li = document.createElement('li');
  const s = document.createElement('span'); s.textContent = it.text + ' '; if (it.done) s.className = 'done'; li.appendChild(s);
  const d = document.createElement('button'); d.textContent = it.done ? 'Undo' : 'Done';
  d.setAttribute('aria-label', (it.done ? 'Undo ' : 'Mark done ') + it.text); d.onclick = () => { it.done = !it.done; render(); };
  const x = document.createElement('button'); x.textContent = 'Delete'; x.setAttribute('aria-label', 'Delete ' + it.text);
  x.onclick = () => { items.splice(i, 1); render(); }; li.appendChild(d); li.appendChild(x); l.appendChild(li); }); }
add.onclick = () => { const v = nt.value.trim(); if (v) { items.push({text: v, done: false}); nt.value = ''; render(); } };
sv.onclick = () => submitTask({items: items});
render();
"""
        return page("Todos", body, {"initial": p["initial"]}, js)

    def expected(self, p):
        out = [{"text": t, "done": t == p["done"]} for t in p["initial"] if t != p["delete"]]
        return out + [{"text": t, "done": False} for t in p["new"]]

    def check(self, p, pl):
        norm = lambda xs: sorted((x.get("text", "").strip(), bool(x.get("done"))) for x in xs)  # noqa: E731
        return norm(pl.get("items", [])) == norm(self.expected(p))

    def reference(self, p):
        s = []
        for t in p["new"]:
            s += [Step("type", "textbox", "New todo", t), Step("click", "button", "Add")]
        return s + [Step("click", "button", f"Mark done {p['done']}"), Step("click", "button", f"Delete {p['delete']}"),
                    Step("click", "button", "Save")]


# --------------------------------------------------------------------------- scroll
class ScrollFind(Task):
    def __init__(self):
        super().__init__("scroll_find", 50, "Scroll a long catalog to find one item, select it, confirm at the bottom.")

    def sample_params(self, rng):
        skus = rng.sample(range(10000, 99999), 60)
        colors = ["red", "green", "blue", "black", "white", "orange"]
        items = [{"sku": s, "label": f"Widget {s}", "color": rng.choice(colors)} for s in skus]
        target = rng.choice(items[15:])  # never on the first screen
        return {"items": items, "target": target["sku"]}

    def goal(self, p):
        return f"Select the catalog item with SKU {p['target']}, then click 'Confirm selection' at the bottom of the page."

    def html(self, p):
        body = """<h2>Widget catalog</h2><p id=sel class=muted>Nothing selected</p><div id=c></div>
<button id=cf>Confirm selection</button>"""
        js = """
let chosen = null;
DATA.items.forEach(it => { const d = document.createElement('div'); d.className = 'card';
  d.innerHTML = `<b>${it.label}</b> <span class=muted>SKU ${it.sku}, ${it.color}</span> `;
  const b = document.createElement('button'); b.textContent = 'Select'; b.setAttribute('aria-label', 'Select SKU ' + it.sku);
  b.onclick = () => { chosen = it.sku; sel.textContent = 'Selected SKU ' + it.sku; }; d.appendChild(b); c.appendChild(d); });
cf.onclick = () => submitTask({sku: chosen});
"""
        return page("Catalog", body, {"items": p["items"]}, js)

    def check(self, p, pl):
        return pl.get("sku") == p["target"]

    def reference(self, p):
        return [Step("click", "button", f"Select SKU {p['target']}"), Step("click", "button", "Confirm selection")]


TASKS: dict[str, Task] = {t.name: t for t in [Login(), Checkout(), Wizard(), Inbox(), OrdersTable(), Todo(), ScrollFind()]}
