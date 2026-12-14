import React, {useEffect, useState} from "react"
import {createRoot} from "react-dom/client"
import {invoke} from "@tauri-apps/api/core"
import {openUrl} from "@tauri-apps/plugin-opener"
import {fold, marketSearch, type Market, type Vehicle} from "./search"
import "./style.css"

type Plan = {buy?:number, sale?:number, parts?:number, fees?:number, hours?:number, star?:boolean, notes?:string}
type Offer = {url:string, source:string, title:string, price:number, location:string, detail:string,
  damaged:boolean, seen:string, kind?:string, start?:string, end?:string, description?:string,
  plan:Plan, history:[number,string][], estimate?:number, image?:string, publisher?:string}
type Result = {rows:Offer[], sources:Record<string,string>, error?:string, message:string, scanned?:string[], next_page?:number}
const money=(n:number)=>n.toLocaleString("pl-PL",{maximumFractionDigits:2})+" zł"
const labels:Record<string,string>={OLX:"OLX · auta",OTOMOTO:"OTOMOTO · auta",OTOMOTO_MOTO:"OTOMOTO · moto",KRK:"Komornik",KAS:"KAS",Moto:"OLX · moto"}
function expired(s?:string){
  const m=s?.match(/(\d\d)\.(\d\d)\.(\d{4}),?\s+(\d\d):(\d\d)/)
  return m && new Date(+m[3],+m[2]-1,+m[1],+m[4],+m[5]).getTime()<Date.now()
}
function Details({item,save,read,busy}:{item:Offer,save:(p:Plan)=>void,read:()=>void,busy:boolean}){
  const [p,set]=useState(item.plan)
  const total=(p.buy??item.price)+(p.parts||0)+(p.fees||0)
  const gain=(p.sale||0)-total
  const fields={buy:"Zakup / oferta",sale:"Odsprzedaż",parts:"Części i serwis",fees:"OC, transport, inne",hours:"Praca (h)"}
  return <aside>
    <div className="line"><small>{labels[item.source]} · {item.kind||"Ogłoszenie"}</small>
      <button onClick={()=>openUrl(item.url)}>Otwórz ↗</button></div>
    <h2>{item.title}</h2><p>{item.location} · {money(item.price)}</p>
    {item.start && <p>Start {item.start} {item.end && " • do "+item.end}</p>}
    {item.estimate && <p>Wycena modelu moto {money(item.estimate)}</p>}
    <details open={!!item.kind}><summary>Dane i opis</summary><p>{item.detail}</p><p>{item.description}</p></details>
    {!item.kind && <button disabled={busy} onClick={read}>Pobierz opis sprzedawcy</button>}
    <h3>Kalkulator odsprzedaży</h3>
    <div className="fields">{Object.entries(fields).map(([k,label])=><label key={k}>{label}
      <input type="number" min="0" placeholder={k==="buy"?String(item.price):"0"}
       value={String(p[k as keyof Plan]??"")} onChange={e=>set({...p,[k]:e.target.value===""?undefined:Math.max(0,+e.target.value)})}/></label>)}</div>
    <div className="profit"><small>Wynik przed podatkiem · bez kosztu pracy</small>
      <strong className={p.sale && gain<0?"loss":""}>{p.sale?money(gain):"—"}</strong>
      <div>Koszt {money(total)} {p.sale && total>0?" · ROI "+(100*gain/total).toFixed(1)+"%":""}
      {p.sale && p.hours?" · "+money(gain/p.hours)+"/h":""}</div></div>
    <textarea placeholder="Usterki, części, notatki z oględzin…" value={p.notes||""} onChange={e=>set({...p,notes:e.target.value})}/>
    <div className="line"><label><input type="checkbox" checked={!!p.star} onChange={e=>set({...p,star:e.target.checked})}/> Obserwuj</label>
    <button className="primary" disabled={busy} onClick={()=>save(p)}>Zapisz plan</button></div>
    <h3>Historia cen</h3>{item.history.map(([n,d],i)=><p key={i}>{d.replace("T"," ")} · {money(n)}</p>)}
  </aside>
}

function App(){
 const [rows,setRows]=useState<Offer[]>([]),[urls,setUrls]=useState<Record<string,string>>({})
 const [selected,select]=useState(""),[source,choose]=useState("OLX"),[custom,url]=useState("")
 const [q,query]=useState(""),[city,loc]=useState(""),[max,cap]=useState(""),[min,setMin]=useState("")
 const [damage,flag]=useState(false),[star,fav]=useState(false),[filter,show]=useState("")
 const [busy,wait]=useState(false),[message,status]=useState(""),[content,paste]=useState("")
 const [pages,count]=useState("all"),[sort,order]=useState("seen")
 const [vehicle,setVehicle]=useState<Vehicle>("car"),[town,setTown]=useState("Kraków")
 const [model,setModel]=useState(""),[from,setFrom]=useState(""),[to,setTo]=useState("")
 const [scanned,setScanned]=useState<Set<string>|null>(null)
 const [next,setNext]=useState<{page:number,request:Record<string,unknown>}|null>(null)
 const isMarket=source==="OLX"||source==="OTOMOTO"
 let search:ReturnType<typeof marketSearch>|undefined, inputError=""
 if(isMarket){
   try {search=marketSearch({market:source as Market,vehicle,city:town,model,min:from,max:to})}
   catch(e){inputError=e instanceof Error?e.message:String(e)}
 }
 async function run(req:Record<string,unknown>){
   wait(true); status("Przetwarzanie…")
   try{
    const res=await invoke<Result>("engine",{request:req})
    if(res.error)throw Error(res.error)
    if(req.action==="save"){
      setRows(old=>old.map(r=>r.url===req.url?{...r,plan:req.plan as Plan}:r))
      status("Zapisano lokalnie")
    }else{
      setRows(res.rows);setUrls(res.sources);status(res.message)
      if(["scan","kas","predictions"].includes(String(req.action))){
        show(req.action==="predictions"?"Moto":req.action==="kas"?"KAS":String(req.source));select("")
        setScanned(old=>req.action==="scan"&&res.scanned?new Set([...(req.start_page&&old?old:[]),...res.scanned]):null)
        setNext(req.action==="scan"&&res.next_page?{page:res.next_page,request:{...req}}:null)
        if(req.action==="scan"){query(String(req.model||""));loc("");cap(String(req.max||""));setMin(String(req.min||""));flag(false);fav(false)}
        if(req.action==="kas"){paste("");url("")}
      }
    }
   }catch(e){status(String(e))}
   finally{wait(false)}
 }
 useEffect(()=>{void run({action:"list"})},[])
 const list=rows.filter(r=>(scanned?scanned.has(r.url):!filter||r.source===filter)&&(!max||r.price<=+max)&&(!min||r.price>=+min)&&(!damage||r.damaged)&&(!star||r.plan.star)
   &&fold(r.location).includes(fold(city))&&fold(q).trim().split(/\s+/).every(word=>fold([r.title,r.detail,r.description,r.plan.notes].join(" ")).includes(word)))
 if(sort==="price")list.sort((a,b)=>a.price-b.price)
 const active=list.find(r=>r.url===selected)||list[0]
 const kas=source==="KAS"
 return <>
 <header><div className="brand"><img src={new URL("../mark.svg", import.meta.url).href}/>Motor<span>Edge</span></div>
 <small>WARSZTAT  /  RYNEK POJAZDÓW</small><span className="db">● &nbsp; SQLite · {rows.length} ofert</span></header>
 <main><div className="left">
 <div className="line"><h1>Przegląd ofert</h1><label className="upload">Wczytaj wyceny moto
 <input type="file" accept=".json" hidden onChange={async e=>{const f=e.target.files?.[0];if(f)void run({action:"predictions",text:await f.text()});e.target.value=""}}/></label></div>
 <section>
 <form onSubmit={e=>{e.preventDefault();if(!busy&&!inputError)void run({action:kas?"kas":"scan",
  source:search?.source||source,url:search?.url||custom,text:content,pages,model:isMarket?model.trim():"",
  max:isMarket?to:"",min:isMarket?from:""})}}>
 <div className="search-fields">
 <label>Portal<select value={source} onChange={e=>{choose(e.target.value);url("")}}>
   <option value="OLX">OLX</option><option value="OTOMOTO">OTOMOTO</option>
   <option value="KRK">Komornik</option><option value="KAS">KAS</option></select></label>
 {isMarket&&<>
   <label>Pojazd<select value={vehicle} onChange={e=>setVehicle(e.target.value as Vehicle)}>
     <option value="car">Samochody</option><option value="motorcycle">Motocykle</option></select></label>
   <label>Miejscowość<input value={town} onChange={e=>setTown(e.target.value)} placeholder="Cała Polska"/></label>
   <label>Model (opcjonalnie)<input value={model} onChange={e=>setModel(e.target.value)} placeholder="np. Honda Civic"/></label>
   <label>Cena od (zł)<input type="number" min="0" step="1" value={from} onChange={e=>setFrom(e.target.value)} placeholder="Bez minimum"/></label>
   <label>Cena do (zł)<input type="number" min="0" step="1" value={to} onChange={e=>setTo(e.target.value)} placeholder="Bez limitu"/></label>
   <label>Zakres pobierania<select value={pages} onChange={e=>count(e.target.value)}>
     <option value="all">Do końca (do 50 stron na raz)</option>
     {[1,2,3,4,5].map(n=><option value={n} key={n}>{n} str.</option>)}</select></label>
 </>}
 {kas&&<label>Adres ogłoszenia KAS<input required value={custom} onChange={e=>url(e.target.value)} placeholder="https://elicytacje.mf.gov.pl/…"/></label>}
 <button type="submit" className="primary" disabled={busy||!!inputError||(kas&&(!custom.trim()||!content.trim()))}>{kas?"Importuj":"↓ Pobierz"}</button>
 </div>
 {kas&&<textarea placeholder="W ogłoszeniu KAS użyj Ctrl+A i Ctrl+C. Wklej tekst tutaj." value={content} onChange={e=>paste(e.target.value)}/>}
 <div className="line"><button type="button" className="link" disabled={isMarket?!search:!urls[source]} onClick={()=>openUrl(search?.url||urls[source])}>Otwórz {isMarket?"wyniki":"portal"} ↗</button>
 {source==="OTOMOTO"&&model.trim()&&<small>Model filtruję w MotorEdge.</small>}
 <small role="status">{inputError||message||"Zapisane oferty mogą wygasnąć. Sprawdź źródło."}</small></div>
 </form></section>
 <nav>{Object.entries({"":"Zapisane",...labels}).map(([k,v])=><button key={k} className={filter===k&&(!scanned||k)?"active":""}
 onClick={()=>{show(k);setScanned(null);setNext(null);query("");loc("");cap("");setMin("");flag(false);fav(false)}}>{v}</button>)}</nav>
 <div className="line"><input placeholder="Model, usterka…" value={q} onChange={e=>query(e.target.value)}/>
 <input placeholder="Miejscowość" value={city} onChange={e=>loc(e.target.value)}/>
 <input type="number" placeholder="Limit zł" value={max} onChange={e=>cap(e.target.value)}/></div>
 <div className="line sort"><label><input type="checkbox" checked={damage} onChange={e=>flag(e.target.checked)}/> Wzmianka o usterce</label>
 <label><input type="checkbox" checked={star} onChange={e=>fav(e.target.checked)}/> Obserwowane</label>
 <select value={sort} onChange={e=>order(e.target.value)}><option value="seen">Ostatnio pobrane</option><option value="price">Najtańsze</option></select></div>
 <div className="line"><small>WIDOCZNE OFERTY · {list.length}</small>
 {next&&<button disabled={busy} onClick={()=>run({...next.request,start_page:next.page})}>Pobierz kolejne strony</button>}</div>
 {!list.length&&<div className="empty"><h2>{rows.length||scanned?"Brak pasujących ofert":"Zacznij od pobrania ofert"}</h2>
 {rows.length?<button onClick={()=>{query("");loc("");cap("");setMin("");flag(false);fav(false);show("")}}>Wyczyść filtry</button>:<p>Wybierz portal, pojazd i miejscowość. Model i cena nie są wymagane.</p>}</div>}
 {list.map(r=><button key={r.url} onClick={()=>select(r.url)} className={"card "+(active===r?"picked":"")}>
 {r.image?<img src={r.image} loading="lazy" alt=""/>:<b>{r.source.slice(0,3)}</b>}
 <div><small>{r.plan.star?"★ ":""}{labels[r.source]}{r.publisher==="OTOMOTO"&&(r.source==="OLX"||r.source==="Moto")?" → OTOMOTO":""} · {r.location}</small><h4>{r.title}</h4>
 <small>{expired(r.end)?"Po terminie":r.start||"Pobrano "+r.seen.slice(0,10)} {r.damaged?" · wzmianka o usterce":""}</small></div>
 <strong>{money(r.price)}</strong></button>)}</div>
 {active?<Details key={active.url} item={active} busy={busy} read={()=>run({action:"description",url:active.url})} save={plan=>run({action:"save",plan,url:active.url})}/>:<aside><h2>Kalkulator odsprzedaży</h2><p>Wybierz ofertę, aby sprawdzić koszty, ROI i wynik na godzinę.</p></aside>}</main></>
}
createRoot(document.getElementById("root")!).render(<App/>)

