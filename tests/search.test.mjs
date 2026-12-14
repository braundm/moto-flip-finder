import {test} from "node:test";
import assert from "node:assert/strict";
import {marketSearch} from "../ui/search.ts";

test("quick search only needs a portal, category and city", () => {
  assert.deepEqual(marketSearch({market:"OLX",vehicle:"car",city:"Kraków"}), {
    source:"OLX", url:"https://www.olx.pl/motoryzacja/samochody/krakow/"
  })
  assert.equal(marketSearch({market:"OLX",vehicle:"motorcycle",city:"Łódź"}).url,
    "https://www.olx.pl/motoryzacja/motocykle-skutery/lodz/")
  assert.equal(marketSearch({market:"OTOMOTO",vehicle:"motorcycle",city:""}).url,
    "https://www.otomoto.pl/motocykle-i-quady")
})

test("optional refinements and input validation", () => {
  const {url} = marketSearch({market:"OLX",vehicle:"car",city:"Piotrków Trybunalski",model:"Honda Civic",max:"15000"})
  assert.equal(new URL(url).pathname,"/motoryzacja/samochody/piotrkow-trybunalski/q-honda-civic/")
  assert.equal(new URL(url).searchParams.get("search[filter_float_price:to]"),"15000")
  assert.throws(()=>marketSearch({market:"OLX",vehicle:"car",city:"",min:"200",max:"100"}))
})
