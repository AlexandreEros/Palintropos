// Display conversions only. Scientific values and requests always stay in base units.
const PREFIXES = new Map([[-24,"y"],[-21,"z"],[-18,"a"],[-15,"f"],[-12,"p"],[-9,"n"],[-6,"μ"],[-3,"m"],
  [0,""],[3,"k"],[6,"M"],[9,"G"],[12,"T"],[15,"P"],[18,"E"],[21,"Z"],[24,"Y"]]);

export function magnitude(range) {
  const logs = (range || []).filter(v => Number.isFinite(v) && v !== 0).map(v => Math.log10(Math.abs(v)));
  return logs.length ? Math.floor(logs.reduce((a,b) => a+b,0) / logs.length) : 0;
}

export function extent(values) {
  let lo = Infinity, hi = -Infinity;
  const visit = v => {
    if (Array.isArray(v) || ArrayBuffer.isView(v)) { for (const x of v) visit(x); }
    else if (Number.isFinite(v)) { lo = Math.min(lo,v); hi = Math.max(hi,v); }
  };
  visit(values);
  return Number.isFinite(lo) ? [lo,hi] : null;
}

export function displayUnit(units, range, mode = "auto") {
  if (mode === "base" || !units) return {units: units || "", factor: 1};
  const canonical = units;
  if (/^[a-zA-Z]+(?:⁻|\^-)/.test(units)) {
    // Do not relabel angular rates as Hz or prefix an inverse unit (μs⁻¹ would mean 1/(μs)).
    const exponent = Math.max(-24,Math.min(24,3*Math.floor(magnitude(range)/3)));
    const digits = {"-":"⁻","0":"⁰","1":"¹","2":"²","3":"³","4":"⁴","5":"⁵","6":"⁶","7":"⁷","8":"⁸","9":"⁹"};
    return {units: exponent ? "10" + String(exponent).split("").map(c=>digits[c]).join("") + " " + units : units,
      factor: 10**exponent};
  }
  // Prefix one positive-power numerator unit, including its exponent. Never prefix a denominator.
  const m = /^(kg|Pa|Hz|K|W|J|N|m|s)([²³]|\^[23])?(?=\s|$)/.exec(canonical);
  if (!m) return {units, factor: 1};
  const power = m[2] ? Number(m[2].replace("²","2").replace("³","3").replace("^","")) : 1;
  const mass = m[1] === "kg", base = mass ? "g" : m[1], offset = mass ? -3 : 0;
  const order = magnitude(range) - offset;
  const exponent = Math.max(-24,Math.min(24,3*Math.floor(order/(3*power))));
  const factor = 10 ** (exponent*power+offset);
  return {units: PREFIXES.get(exponent) + base + (m[2] || "") + canonical.slice(m[0].length), factor};
}

export function displayNumber(value, unit = {factor:1}) {
  if (!Number.isFinite(value)) return "unavailable";
  const scaled = value/unit.factor;
  return scaled && (Math.abs(scaled)>=1e5 || Math.abs(scaled)<1e-3) ?
    scaled.toExponential(4).replace(/\.?0+(?=e)/,"").replace("e+","e") : String(Number(scaled.toPrecision(5)));
}
