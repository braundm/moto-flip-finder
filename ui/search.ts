export type Market = "OLX" | "OTOMOTO"
export type Vehicle = "car" | "motorcycle"
type Filters = {market: Market, vehicle: Vehicle, city: string, model?: string, min?: string, max?: string}

export const fold = (s: string) => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replaceAll("ł", "l")
const slug = (s: string) => fold(s.trim()).replace(/[’']/g, "").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")
export function marketSearch({market, vehicle, city, model = "", min = "", max = ""}: Filters) {
  const town = slug(city)
  if (city.trim() && !town) throw Error("Wpisz poprawną nazwę miejscowości.")
  const keyword = slug(model)
  if (model.trim() && !keyword) throw Error("Wpisz poprawny model.")
  for (const n of [min, max]) {
    if (n && (!/^\d+$/.test(n) || !Number.isSafeInteger(Number(n)))) throw Error("Podaj cenę w pełnych złotych.")
  }
  if (min && max && Number(min) > Number(max)) throw Error("Cena od nie może przekraczać ceny do.")
  const olx = market === "OLX"
  const root = olx
    ? ["motoryzacja", vehicle === "car" ? "samochody" : "motocykle-skutery"]
    : [vehicle === "car" ? "osobowe" : "motocykle-i-quady"]
  if (town) root.push(town)
  if (olx && keyword) root.push("q-" + keyword)
  const url = new URL("/" + root.join("/") + (olx ? "/" : ""), olx ? "https://www.olx.pl" : "https://www.otomoto.pl")
  if (min) url.searchParams.set("search[filter_float_price:from]", min)
  if (max) url.searchParams.set("search[filter_float_price:to]", max)
  const source = vehicle === "car" ? market : olx ? "Moto" : "OTOMOTO_MOTO"
  return {source, url: url.href}
}
