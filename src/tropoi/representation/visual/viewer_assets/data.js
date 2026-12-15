// One saved state on one surface, in the globe's binary format. Arrays borrow
// the received buffer. The same selection without the format option is an
// ordinary JSON result of the selection model.
export async function loadFrame(selection, signal) {
  const q = JSON.stringify({...selection, options: {...(selection.options || {}), format: "frame"}});
  const response = await fetch("select?" + new URLSearchParams({q}), {signal});
  if (!response.ok) throw new Error((await response.json()).error || response.statusText);
  const bytes = await response.arrayBuffer();
  const length = new DataView(bytes).getUint32(0, true);
  const directory = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, length)));
  const frame = {};
  for (const [name, [offset, size]] of Object.entries(directory)) {
    const Type = name === "mask" || name === "cells" ? Uint8Array : Float32Array;
    frame[name] = new Type(bytes, 4 + length + offset, size);
  }
  // Native cells (columnar archives): draw and read each cell's archived value.
  frame.cells = Boolean(frame.cells?.[0]);
  return frame;
}

export async function loadSelection(selection, signal) {
  const response = await fetch("select?" + new URLSearchParams({q: JSON.stringify(selection)}), {signal});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

/** Reorder an evaluated geographic field for the globe without evaluating any new values.
 * Both axis orders and latitude directions are supported; remove the periodic closing meridian. */
export function projectResult(data, cells = false) {
  const latOnY = data.axes.y === "latitude";
  const la = data[latOnY ? "y" : "x"], lo = data[latOnY ? "x" : "y"];
  if (la?.coordinate !== "latitude" || lo?.coordinate !== "longitude") throw new Error("Not a spherical field");
  const latOrder = la.values.map((v,i) => i).sort((a,b) => la.values[a]-la.values[b]);
  let lonOrder = lo.values.map((v,i) => i);
  const solar = lo.representation === "solar";
  const longitude = solar ? lo.values.map(h => lo.substellar_longitude + 15 * (h - 12)) : lo.values;
  if (Math.abs(longitude.at(-1)-longitude[0]-360) < 1e-6) lonOrder.pop();
  lonOrder.sort((a,b) => longitude[a]-longitude[b]);
  const plane = values => Float32Array.from(latOrder.flatMap(j => lonOrder.map(i =>
    (latOnY ? values[j][i] : values[i][j]) ?? NaN)));
  const values = plane(data.values);
  const frame = {lat: Float64Array.from(latOrder.map(j => la.values[j])),
    lon: Float64Array.from(lonOrder.map(i => longitude[i])), values, cells,
    mask: Uint8Array.from(values,v => Number.isFinite(v) ? 0 : 1)};
  if (data.companions?.wind_u && data.companions?.wind_v) {
    frame.u = plane(data.companions.wind_u.values); frame.v = plane(data.companions.wind_v.values);
  }
  return frame;
}
