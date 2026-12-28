import { useEffect, useMemo, useState } from "react";

type Rule = "buyers" | "S" | "T" | "X" | "DR";
type Pair = [value: number, error: number];
interface Est { value: number; se: number }
interface How { "chose a model": number; "chose a worse model": number; earned: number }
interface Summary {
  rounds: number;
  "best number": How;
  careful: How;
  "true value of the winner": number;
  "value reported": number;
  "value reported honestly": number;
  "simple rule": number;
  "best possible": number;
}
interface Size {
  customers: number;
  buyers: Summary;
  persuadable: Summary;
  alike: Summary;
  "false alarms": { "over random": number; "ordered over random": number };
}
interface Judged { "chose a model": number; "chose a worse model": number; "clearly worse": number; lead: number; se: number }
interface Real {
  rounds: number;
  "simple rule": number;
  "best number": Judged;
  careful: Judged;
  models: Record<string, Judged>;
  "true value of the winner": number;
  "value reported": number;
  "value reported honestly": number;
}
interface RealSize { customers: number; budgets: Record<string, Real> }
interface Game { customers: number; seen: Record<Rule, Pair>; true: Record<Rule, number> }
interface RuleRow { curve: Est[]; lead?: Est[]; "over random at 30%": Est; "lead at 30%"?: Est; "customers needed"?: number }
interface EffectRow { outcome: string; arm: string; none: number; value: number; se: number; "p corrected": number }
interface Data {
  names: Record<Rule, string>;
  sizes: Size[];
  games: Game[];
  real: RealSize[];
  groups: { people: number; "lowest and highest chance": [number, number]; effect: number; "effect, weighted": number };
  email: {
    customers: number;
    budgets: number[];
    effects: EffectRow[];
    rules: Record<string, Record<Rule, RuleRow>>;
    valid: { "group sizes p": number; arms: Record<string, { "largest gap": number; guess: { auc: number; p: number } }> };
  };
}
const RULES: Rule[] = ["buyers", "S", "T", "X", "DR"];
const MODELS = RULES.slice(1);
const num = (v: number) => v.toLocaleString("en-US");
const pct = (v: number) => `${Math.round(v * 100)}%`;
const signed = (v: number) => Math.abs(v) < 0.0005 ? "0%" : `${v < 0 ? "−" : "+"}${Math.abs(v * 100).toFixed(1)}%`;
const sales = (v: number) => (v * 1000).toFixed(1);
const about = (v: number) => (v >= 1e6 ? `${(v / 1e6).toFixed(0)} million` : num(Math.round(v / 1e4) * 1e4));

export function App() {
  const [data, setData] = useState<Data | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}data.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then(setData, () => setFailed(true));
  }, []);
  if (failed) return <p className="pad" role="alert">No results yet. Run: persuadable site</p>;
  if (!data) return <p className="pad">Loading…</p>;
  return (
    <>
      <Judge data={data} />
      <main>
        <People data={data} />
        <HowOften data={data} />
        <Alarms data={data} />
        <Money data={data} />
        <Email data={data} />
        <Groups data={data} />
      </main>
    </>
  );
}

/** A visitor sees what a team sees after a trial, picks a rule, and only then learns the truth. */
function Judge({ data }: { data: Data }) {
  const [customers, setCustomers] = useState(data.real[0]!.customers);
  const [turn, setTurn] = useState(0);
  const [picked, setPicked] = useState<Rule | null>(null);
  const [tally, setTally] = useState({ played: 0, best: 0 });
  const games = useMemo(() => data.games.filter((g) => g.customers === customers), [data, customers]);
  const game = games[turn % games.length]!;
  const top = Math.max(...games.flatMap((g) => RULES.map((r) => g.seen[r][0] + 2 * g.seen[r][1])));
  const at = (v: number) => `${(Math.max(0, v) / top) * 100}%`;
  const best = Math.max(...RULES.map((r) => game.true[r]));
  const looked = RULES.reduce((a, b) => (game.seen[b][0] > game.seen[a][0] ? b : a));
  // Closer than 3% is more than the truth itself, measured on 3 million people, can tell apart.
  const good = (r: Rule) => game.true[r] >= 0.97 * best;
  const pick = (r: Rule) => {
    if (picked) return;
    setPicked(r);
    setTally((t) => ({ played: t.played + 1, best: t.best + Number(good(r)) }));
  };
  const next = () => { setPicked(null); setTurn(turn + 1); };
  const resize = (n: number) => { setCustomers(n); setPicked(null); setTurn(0); };
  const lost = picked ? 1 - game.true[picked] / best : 0;
  return (
    <header>
      <div>
        <p className="brand">Persuadable</p>
        <h1>Your trial is in. Who sees the ads?</h1>
        <p className="lead">
          You can show them to 10% of people. {num(customers)} took part in the trial, and five ways of picking people were scored on it.
          Four are uplift models, which guess who the ads would change. Choose one, then see what it did for 3 million others.
        </p>
        <fieldset>
          <legend>People in the trial</legend>
          {data.real.map((s) => (
            <button key={s.customers} type="button" aria-pressed={s.customers === customers} onClick={() => resize(s.customers)}>{num(s.customers)}</button>
          ))}
        </fieldset>
      </div>
      <div className="board">
        <p className="key">Extra visits per 1,000 people{picked ? <span><i className="mark" /> true value</span> : <span>line: 95% range</span>}</p>
        {RULES.map((r) => {
          const [v, e] = game.seen[r];
          return (
            <button key={r} type="button" className={`rule ${picked === r ? "mine" : ""}`} aria-disabled={picked !== null} onClick={() => pick(r)}
              aria-label={`${data.names[r]}: trial says ${sales(v)} extra visits${picked ? `, truly ${sales(game.true[r])}` : ""}`}>
              <span className="name">{data.names[r]}{picked === r && <em>your pick</em>}</span>
              <span className="plot">
                <i className="bar" style={{ width: at(v) }} />
                <i className="range" style={{ left: at(v - 1.96 * e), right: `calc(100% - ${at(v + 1.96 * e)})` }} />
                {picked && <i className="mark" style={{ left: at(game.true[r]) }} />}
              </span>
              <b>{sales(v)}{picked && <small>{sales(game.true[r])}</small>}</b>
            </button>
          );
        })}
        <div className="verdict" aria-live="polite">
          {picked ? (
            <>
              <p>
                {good(picked) ? "Good pick: nothing here is clearly better." : `That brings ${pct(lost)} fewer visits than the best one.`}
                {" "}{good(looked) ? "The highest bar was right this time." : "The highest bar was wrong this time."}
                {" "}You have picked well {tally.best} of {tally.played}.
              </p>
              <button type="button" onClick={next}>Next trial</button>
            </>
          ) : <p>Press a row to choose it.</p>}
        </div>
      </div>
    </header>
  );
}

/** Real people: is a model truly better than the simple rule, and does choosing by the trial find that out? */
function People({ data }: { data: Data }) {
  const budgets = Object.keys(data.real[0]!.budgets);
  const [budget, setBudget] = useState(budgets[0]!);
  const narrow = useNarrow();
  const rows = data.real.map((s) => ({ customers: s.customers, ...s.budgets[budget]! }));
  const ends = data.real.flatMap((s) => Object.values(s.budgets).flatMap((b) => Object.values(b.models).flatMap((m) => [(m.lead - 1.96 * m.se) / b["simple rule"], (m.lead + 1.96 * m.se) / b["simple rule"]])));
  const step = 0.1, low = Math.floor(Math.min(...ends) / step) * step, high = Math.ceil(Math.max(...ends) / step) * step;
  const at = (v: number) => `${((v - low) / (high - low)) * 100}%`;
  const ticks = Array.from({ length: Math.round((high - low) / step) + 1 }, (_, k) => low + k * step).filter((t) => !narrow || Math.round(t / step) % 2 === 0);
  const rounds = data.real.reduce((n, s) => n + s.budgets[budget]!.rounds, 0);
  return (
    <section>
      <h2>
        On real people, the best number picked a worse rule in {pct(rows[0]!["best number"]["chose a worse model"])} of trials with {num(rows[0]!.customers)} people,
        and in {pct(rows.at(-1)!["best number"]["chose a worse model"])} with {num(rows.at(-1)!.customers)}
      </h2>
      <p>
        {budget === "0.1"
          ? <>When only 10% can see the ads, a model trained on a small trial is truly worse than picking likely buyers, and one trained on a large trial is truly better.
            Being careful never chose a worse rule. It also has a price: with {num(rows.at(-1)!.customers)} people it took the better model in only {pct(rows.at(-1)!.careful["chose a model"])} of trials.</>
          : <>When 30% can see the ads, no model is shown to beat likely buyers at any size. Switching is then a risk without a reward, and being careful never switched.</>}
      </p>
      <fieldset>
        <legend>Share of people who can see the ads</legend>
        {budgets.map((b) => <button key={b} type="button" aria-pressed={b === budget} onClick={() => setBudget(b)}>{pct(Number(b))}</button>)}
      </fieldset>
      <div className="pair">
        <figure>
          <h3>What the models are truly worth</h3>
          <figcaption>Extra visits compared with likely buyers, average trial. Line: 95% range</figcaption>
          <div className="leads">
            <div className="axis" aria-hidden="true">
              {ticks.map((t) => <span key={t} style={{ left: at(t) }}>{Math.abs(t) < 1e-9 ? "same" : signed(t).replace(".0", "")}</span>)}
            </div>
            {rows.map((r) => (
              <div key={r.customers} className="size">
                <h4>{num(r.customers)} people</h4>
                {MODELS.map((m) => {
                  const { lead, se } = r.models[m]!, base = r["simple rule"];
                  return (
                    <div className="dotrow" key={m} title={`${data.names[m]}, ${num(r.customers)} people: ${signed(lead / base)}`}>
                      <span>{data.names[m]}</span>
                      <div className="plot">
                        <i className="same" style={{ left: at(0) }} />
                        <i className="reach" style={{ left: at((lead - 1.96 * se) / base), right: `calc(100% - ${at((lead + 1.96 * se) / base)})` }} />
                        <i className="dot" style={{ left: at(lead / base) }} />
                      </div>
                      <b>{signed(lead / base)}</b>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        </figure>
        <figure>
          <h3>What each way of choosing brings</h3>
          <figcaption>Against always picking likely buyers</figcaption>
          <div className="scroll">
            <table>
              <thead><tr><th>People in the trial</th><th>Chose a model</th><th>Chose a worse one</th><th>Extra visits</th></tr></thead>
              {(["best number", "careful"] as const).map((how) => (
                <tbody key={how}>
                  <tr><th colSpan={4} scope="rowgroup">{how === "careful" ? "Careful: only a proven lead" : "Best number"}</th></tr>
                  {rows.map((r) => (
                    <tr key={r.customers}>
                      <td>{num(r.customers)}</td><td>{pct(r[how]["chose a model"])}</td><td>{pct(r[how]["chose a worse model"])}</td>
                      <td>{signed(r[how].lead / r["simple rule"])}</td>
                    </tr>
                  ))}
                </tbody>
              ))}
            </table>
          </div>
        </figure>
      </div>
      <p className="soft">
        {num(rounds)} trials drawn from Criteo's ad tests. The truth is measured on 3 million people who were in none of them, so it has a small error of its own.
      </p>
    </section>
  );
}

/** The treated share should be the same for everyone. */
function Groups({ data }: { data: Data }) {
  const g = data.groups, [low, high] = g["lowest and highest chance"];
  return (
    <section>
      <h2>The ad trial was not a fair lottery, so its numbers here are corrected</h2>
      <p>
        Criteo pooled several ad tests, {num(g.people)} people in all. Some groups saw the ads {pct(low)} of the time and others {pct(high)}. Comparing the two sides
        directly says ads add {(g.effect * 100).toFixed(2)} visits per 100 people. Weighing each person by their chance of seeing ads says {(g["effect, weighted"] * 100).toFixed(2)}.
      </p>
      <p>
        <a href="https://github.com/nastkalugi3/criteo-uplift-targeting">An earlier project</a> found this first, and found that uplift models win at 10% and tie at 30% on the full data.
        What is measured here is how large a trial must be before choosing one is safe.
      </p>
      <p className="soft">Source: Criteo Uplift Prediction Dataset, CC BY-NC-SA 4.0.</p>
    </section>
  );
}

function HowOften({ data }: { data: Data }) {
  const small = data.sizes[0]!, large = data.sizes.at(-1)!;
  const rounds = data.sizes.reduce((n, s) => n + s.buyers.rounds + s.persuadable.rounds + s.alike.rounds, 0);
  return (
    <section>
      <h2>In a shop where the simple rule is right, the best number picks a worse model in {pct(small.buyers["best number"]["chose a worse model"])} of trials</h2>
      <p>
        That is for a shop where likely buyers really are the right people to target, and a trial of {num(small.customers)}. With {num(large.customers)}{" "}
        it still happens in {pct(large.buyers["best number"]["chose a worse model"])}. The careful way keeps the simple rule unless a model's lead is clearly more than luck.
      </p>
      <div className="pair">
        <Bars title="Likely buyers are the right people" note="Trials that chose a model earning less than the simple rule" sizes={data.sizes}
          get={(s, how) => s.buyers[how]["chose a worse model"]} />
        <Bars title="Other people are easier to persuade" note="Share of the best rule's sales that the choice brought in" sizes={data.sizes}
          get={(s, how) => s.persuadable[how].earned / s.persuadable["best possible"]} />
      </div>
      <p>
        Being careful has a price. When a model truly is better, a small trial cannot prove it, so the careful way leaves sales behind until the trial grows.
        All {num(rounds)} trials are simulated on real customer records, because only there is the truth known.
      </p>
      <h3>The winning number is too good</h3>
      <div className="scroll">
        <table>
          <thead><tr><th>Customers</th><th>Reported</th><th>True</th><th>Too high by</th><th>Scored on new people</th></tr></thead>
          <tbody>
            {data.sizes.map((s) => {
              const b = s.buyers;
              return (
                <tr key={s.customers}>
                  <td>{num(s.customers)}</td><td>{sales(b["value reported"])}</td><td>{sales(b["true value of the winner"])}</td>
                  <td>{pct(b["value reported"] / b["true value of the winner"] - 1)}</td><td>{sales(b["value reported honestly"])}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="soft">Extra sales per 1,000 customers, first kind of shop. The last column lets early customers choose the rule and later ones score it.</p>
    </section>
  );
}

function Bars({ title, note, sizes, get }: { title: string; note: string; sizes: Size[]; get: (s: Size, how: "best number" | "careful") => number }) {
  return (
    <figure>
      <h3>{title}</h3>
      <figcaption>{note}</figcaption>
      {sizes.map((s) => (
        <div className="group" key={s.customers}>
          <span>{num(s.customers)}</span>
          <div>
            {(["best number", "careful"] as const).map((how) => {
              const v = get(s, how);
              return (
                <div className="line" key={how} title={`${how === "careful" ? "Careful" : "Best number"}, ${num(s.customers)} customers: ${pct(v)}`}>
                  <div className="track"><i className={how === "careful" ? "careful" : "best"} style={{ width: pct(v) }} /></div>
                  <b>{pct(v)}</b>
                </div>
              );
            })}
          </div>
        </div>
      ))}
      <p className="legend"><i className="best" /> Best number <i className="careful" /> Careful</p>
    </figure>
  );
}

function Money({ data }: { data: Data }) {
  const [rule, setRule] = useState<Rule>("DR");
  const [cost, setCost] = useState(0.15);
  const [margin, setMargin] = useState(40);
  const [hover, setHover] = useState<number | null>(null);
  const narrow = useNarrow();
  const { budgets, rules, customers } = data.email;
  const rows = rules.spend!;
  const profit = (r: Rule, i: number) => 1000 * ((margin / 100) * rows[r].curve[i]!.value - cost * budgets[i]!);
  const band = (r: Rule, i: number) => 1000 * (margin / 100) * 1.96 * rows[r].curve[i]!.se;
  const bestAt = (r: Rule) => budgets.reduce((b, _, i) => (profit(r, i) > profit(r, b) ? i : b), 0);
  const i = hover ?? bestAt(rule);
  const lead = rows[rule].lead![i]!;
  const gap = 1000 * (margin / 100) * lead.value, room = 1000 * (margin / 100) * 1.96 * lead.se;
  const clear = Math.abs(gap) > room;

  const W = narrow ? 350 : 640, H = narrow ? 290 : 330, L = 58, B = 34, T = 14;
  const all = [rule, "buyers" as Rule].flatMap((r) => budgets.flatMap((_, k) => [profit(r, k) - band(r, k), profit(r, k) + band(r, k)]));
  const step = 200, low = Math.floor(Math.min(0, ...all) / step) * step, high = Math.ceil(Math.max(0, ...all) / step) * step;
  const x = (b: number) => L + b * (W - L - 10);
  const y = (v: number) => T + ((high - v) / (high - low)) * (H - B - T);
  const line = (r: Rule) => [`${x(0)},${y(0)}`, ...budgets.map((b, k) => `${x(b)},${y(profit(r, k))}`)].join(" ");
  const ticks = Array.from({ length: (high - low) / step + 1 }, (_, k) => low + k * step).filter((v) => (high - low) / step <= 6 || v % (2 * step) === 0);
  const usd = (v: number) => `${v < 0 ? "−" : ""}$${num(Math.round(Math.abs(v)))}`;
  return (
    <section>
      <h2>A real trial with {num(customers)} customers cannot say who to email</h2>
      <p>
        In 2008 a shop sent a men's email, a women's email or nothing, by lot. Set what an email costs, counting the goodwill it uses up, and the profit
        the shop keeps from each dollar spent.
      </p>
      <div className="controls">
        <label>Cost per email <b>${cost.toFixed(2)}</b><input type="range" min={0} max={1} step={0.05} value={cost} onChange={(e) => setCost(Number(e.target.value))} /></label>
        <label>Profit on each dollar <b>{margin}%</b><input type="range" min={10} max={80} step={5} value={margin} onChange={(e) => setMargin(Number(e.target.value))} /></label>
        <label>Compare likely buyers with
          <select value={rule} onChange={(e) => setRule(e.target.value as Rule)}>{MODELS.map((m) => <option key={m} value={m}>{data.names[m]}</option>)}</select>
        </label>
      </div>
      <div className="money">
        <figure>
          <figcaption>Profit per 1,000 customers, by share emailed. Shaded: 95% range</figcaption>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Profit by share emailed, likely buyers and ${data.names[rule]}`}
            onPointerLeave={() => setHover(null)}
            onPointerMove={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const b = (((e.clientX - r.left) / r.width) * W - L) / (W - L - 10);
              setHover(Math.min(budgets.length - 1, Math.max(0, Math.round(b * budgets.length) - 1)));
            }}>
            {ticks.map((v) => (
              <g key={v}>
                <line x1={L} x2={W - 10} y1={y(v)} y2={y(v)} className={v ? "grid" : "zero"} />
                <text x={L - 8} y={y(v) + 5} textAnchor="end">{usd(v)}</text>
              </g>
            ))}
            {(["buyers", rule] as Rule[]).map((r, k) => (
              <polygon key={r} className={k ? "band model" : "band simple"}
                points={[...budgets.map((b, j) => `${x(b)},${y(profit(r, j) + band(r, j))}`), ...budgets.map((b, j) => `${x(b)},${y(profit(r, j) - band(r, j))}`).reverse(), `${x(0)},${y(0)}`].join(" ")} />
            ))}
            <line x1={x(budgets[i]!)} x2={x(budgets[i]!)} y1={T} y2={H - B} className="zero" />
            <polyline points={line("buyers")} className="path simple" />
            <polyline points={line(rule)} className="path model" />
            {[0, 0.25, 0.5, 0.75, 1].map((b) => <text key={b} x={x(b)} y={H - 8} textAnchor={b === 1 ? "end" : "middle"}>{pct(b)}</text>)}
          </svg>
          <p className="legend"><i className="simple" /> {data.names.buyers} <i className="model" /> {data.names[rule]}</p>
        </figure>
        <div className="answer" aria-live="polite">
          <h3>{clear ? (gap > 0 ? "The model earns more" : "The simple rule earns more") : "The trial cannot tell them apart"}</h3>
          <p>
            Emailing {pct(budgets[i]!)}, the model's lead is <b>{usd(gap)}</b> per 1,000 customers, give or take {usd(room)}.
          </p>
          <p>
            Seeing a lead worth a tenth of a random mailing would take about <b>{about(rows[rule]["customers needed"]!)}</b> customers.
          </p>
          {clear && <p className="soft">One clear point among {MODELS.length * budgets.length} comparisons is expected by luck.</p>}
        </div>
      </div>
      <p className="soft">Source: MineThatData email challenge. Spending was counted for two weeks. Costs and profit are yours, not the shop's.</p>
    </section>
  );
}

/** The chart is redrawn, not shrunk, on a phone, so its labels stay readable. */
function useNarrow() {
  const query = useMemo(() => window.matchMedia("(max-width: 600px)"), []);
  const [narrow, setNarrow] = useState(query.matches);
  useEffect(() => {
    const update = () => setNarrow(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, [query]);
  return narrow;
}

function Alarms({ data }: { data: Data }) {
  return (
    <section className="split">
      <div>
        <h2>The usual test cries wolf twice as often as it says</h2>
        <p>
          In a shop where everyone reacts alike, no model can beat picking by lot. Reusing the trial in five parts, as most teams do, still found a
          "clear" difference far more than 5% of the time. Marking each part only with models trained on earlier parts brings it back.
        </p>
      </div>
      <div className="scroll">
        <table>
          <thead><tr><th>False alarms, should be 5%</th><th>Usual way</th><th>In order</th></tr></thead>
          <tbody>
            {data.sizes.map((z) => (
              <tr key={z.customers}>
                <td>{num(z.customers)} customers</td>
                <td className="off">{(z["false alarms"]["over random"] * 100).toFixed(1)}%</td>
                <td>{(z["false alarms"]["ordered over random"] * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="soft">Four models in each simulated trial.</p>
      </div>
    </section>
  );
}

function Email({ data }: { data: Data }) {
  const { effects, valid } = data.email;
  const show = (r: EffectRow, v: number) => (r.outcome === "spend" ? `$${v.toFixed(2)}` : `${(v * 100).toFixed(2)}%`);
  const what: Record<string, string> = { visit: "Visited", conversion: "Bought", spend: "Spent" };
  return (
    <section>
      <h2>The same trial easily shows that the emails work</h2>
      <p>
        Group sizes fit the plan (p = {valid["group sizes p"].toFixed(2)}), and a model could not guess who got which email from their history
        ({Object.values(valid.arms).map((a) => a.guess.auc.toFixed(3)).join(" and ")}, where 0.5 is a coin toss).
      </p>
      <div className="scroll">
        <table>
          <thead><tr><th>Within two weeks</th><th>No email</th><th>Added by men's email</th><th>Added by women's email</th></tr></thead>
          <tbody>
            {Object.keys(what).map((o) => {
              const [men, women] = effects.filter((e) => e.outcome === o) as [EffectRow, EffectRow];
              return (
                <tr key={o}>
                  <td>{what[o]}</td><td>{show(men, men.none)}</td>
                  {[men, women].map((r) => <td key={r.arm}>+{show(r, r.value)} <span className="soft">± {show(r, 1.96 * r.se)}</span></td>)}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>All six hold after correcting for six questions. An average is one question about everyone; targeting asks many small ones about a few.</p>
    </section>
  );
}
